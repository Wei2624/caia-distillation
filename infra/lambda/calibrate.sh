#!/usr/bin/env bash
# Measure this GPU so the plan's GPU-hour estimates use real rates (session 0, or part of
# session 1). infra/lambda/remote.sh runs it after setup.sh. By hand, on the A100:
#   bash ~/caia/infra/lambda/calibrate.sh          # 6 essential measurements, about 15 min
#   FULL=1 bash ~/caia/infra/lambda/calibrate.sh   # adds 4 more, about 25 min
# Every check runs even if an earlier one fails.
# Writes calib/*.json and calib/summary.txt; full logs are in logs/calib-*.log.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENVS="${VENVS:-$HOME/venvs}"
S="$VENVS/serve/bin/python"   # vLLM environment
T="$VENVS/train/bin/python"   # PyTorch / Transformers environment
cd "$REPO"
mkdir -p calib logs
export PYTHONUNBUFFERED=1
FAILS=0

gpu_free() {  # wait up to 90 s for earlier GPU processes to exit
  for _ in $(seq 1 45); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && return 0
    sleep 2
  done
  echo "  GPU is still in use by another process:"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
  return 1
}

run() {  # run <name> <command...>
  local name=$1; shift
  gpu_free || { FAILS=$((FAILS + 1)); return 0; }
  local t0; t0=$(date +%s)
  printf '  %-18s' "$name"
  if "$@" > "logs/calib-$name.log" 2>&1; then
    echo "ok    $(( $(date +%s) - t0 )) s"
  else
    echo "FAIL  $(( $(date +%s) - t0 )) s   last lines of logs/calib-$name.log:"
    tail -n 12 "logs/calib-$name.log" | sed 's/^/      | /'
    FAILS=$((FAILS + 1))
  fi
}

pair() {  # two 0.5B training runs at once, timed from a shared start
  rm -f calib/.pair.*
  "$T" infra/lambda/calib_train.py --task small --mb 4 --steps 40 --barrier calib/.pair --out calib/train_pair_a.json &
  local a=$!
  "$T" infra/lambda/calib_train.py --task small --mb 4 --steps 40 --barrier calib/.pair --out calib/train_pair_b.json &
  local b=$!
  wait "$a"; local ra=$?
  wait "$b"; local rb=$?
  rm -f calib/.pair.*
  return $(( ra != 0 || rb != 0 ))
}

echo "Calibration on $(nvidia-smi --query-gpu=name --format=csv,noheader), $(date '+%a %d %b %H:%M')"
FULL="${FULL:-0}"
echo "1) Generation with vLLM"
run gen_teacher       "$S" infra/lambda/calib_gen.py --model Qwen/Qwen2.5-7B-Instruct --n 512 --logprobs 20 --prefix spec --save-samples 8 --out calib/gen_teacher.json
if [ "$FULL" = 1 ]; then
  run gen_t4            "$S" infra/lambda/calib_gen.py --model Qwen/Qwen2.5-7B-Instruct-AWQ --n 256 --prefix spec --out calib/gen_t4.json
  run gen_student       "$S" infra/lambda/calib_gen.py --model Qwen/Qwen2.5-0.5B-Instruct --n 1150 --prefix short --out calib/gen_student.json
  run gen_student_eager "$S" infra/lambda/calib_gen.py --model Qwen/Qwen2.5-0.5B-Instruct --n 1150 --prefix short --eager --out calib/gen_student_eager.json
fi
echo "2) Teacher log-probs: vLLM against Transformers"
run logprob_check     "$T" infra/lambda/calib_logprob_check.py --samples calib/gen_teacher.samples.json --out calib/logprob_check.json
echo "3) Training with PyTorch"
run train_small_mb8   "$T" infra/lambda/calib_train.py --task small --mb 8 --out calib/train_small_mb8.json
[ "$FULL" = 1 ] && run train_small_mb4 "$T" infra/lambda/calib_train.py --task small --mb 4 --out calib/train_small_mb4.json
run train_pair        pair
run train_large       "$T" infra/lambda/calib_train.py --task large --mb 4 --out calib/train_large.json
run s4_step           "$T" infra/lambda/calib_train.py --task s4 --out calib/s4.json

echo
"$S" infra/lambda/calib_report.py calib | tee calib/summary.txt
echo
if [ "$FAILS" -gt 0 ]; then
  echo "$FAILS check(s) failed; the logs come back to the Mac with the results."
  exit 1
fi
echo "CALIBRATION DONE"
