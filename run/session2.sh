#!/usr/bin/env bash
# Session 2 queue (plan §7, §9, §11). infra/lambda/remote.sh runs it on the A100 after setup.sh.
#   0. frozen       test sets unchanged since freezing (data/FROZEN.json); stops the queue if not
#   1. teacher      spec A (v2, chosen 8 Dec): transfer set and dev set with top-20 log-probs; T's test outputs
#   2. baselines    T4 (AWQ teacher) and B0 (prompted Qwen 0.5B and SmolLM2 360M), full spec, test outputs
#   3. lr pick      S3 recipe at three learning rates, lowest dev CE wins; every arm then uses it
#   4. core         S3, S2, S1, B1 on Qwen 0.5B for seeds 0, 1, 2 (seed 0 of every arm first), then S2 on
#                   SmolLM2; same steps and schedule for all; each run's test outputs right after it trains
#   5. gptq         4-bit S3 and S2 (seed 0) and their test outputs
#   6. load tests   T with and without prefix caching, T4, S3 bf16 and 4-bit, SmolLM2 S2
#   7. stretch      S5: Qwen 1.5B with the S3 recipe. S4 is out: this session started after the 00:30 cut-line.
# A step that fails is logged and the queue moves on. Exit code = number of failed steps.
# Rehearsal on the Mac (no GPU): DRY=1 DRY_PY=... DRY_QWEN=... DRY_SMOL=... CAIA_REPO=<copy> bash run/session2.sh
set -uo pipefail
REPO="${CAIA_REPO:-$HOME/caia}"
cd "$REPO"
DRY="${DRY:-0}"
if [ "$DRY" = 1 ]; then
  S="$DRY_PY"; T="$DRY_PY"; QWEN="$DRY_QWEN"; SMOL="$DRY_SMOL"; QWEN15="$DRY_QWEN"; T4="$DRY_QWEN"; TEACHER="$DRY_QWEN"
  FAKE="--dry-run"; STEPS=4; LRS="3e-5 1e-4"; SEEDS="0 1"; TRAIN_SIZE="--batch 4 --micro-batch 2"
else
  S="$HOME/venvs/serve/bin/python"; T="$HOME/venvs/train/bin/python"
  QWEN="Qwen/Qwen2.5-0.5B-Instruct"; SMOL="HuggingFaceTB/SmolLM2-360M-Instruct"; QWEN15="Qwen/Qwen2.5-1.5B-Instruct"
  T4="Qwen/Qwen2.5-7B-Instruct-AWQ"; TEACHER="Qwen/Qwen2.5-7B-Instruct"
  FAKE=""; STEPS=400; LRS="1e-5 3e-5 1e-4"; SEEDS="0 1 2"; TRAIN_SIZE="--batch 32 --micro-batch 8"
fi
export PYTHONPATH="$REPO/src" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0
TD=data/teacher
TESTS="data/test/bitext_test.jsonl data/test/banking77_test.jsonl data/test/behaviour_test.jsonl data/test/french_test.jsonl"
mkdir -p logs state runs
: > state/keep_ckpts.txt   # filled at the end with the checkpoints that exist (copied back to the Mac)
FAILS=0
T_START=$(date +%s)

gpu_free() {  # vLLM keeps the GPU until its process exits; wait up to 90 s
  [ "$DRY" = 1 ] && return 0
  for _ in $(seq 1 45); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && return 0
    sleep 2
  done
  return 1
}

step() {  # step <name> <command...>
  local name=$1; shift
  gpu_free || echo "   (the GPU is still busy; starting anyway)"
  local t0; t0=$(date +%s)
  printf '== %-14s %s  (%s min into the queue)\n' "$name" "$(date +%H:%M:%S)" "$(( (t0 - T_START) / 60 ))"
  if "$@" > "logs/s2-$name.log" 2>&1; then
    echo "   ok in $(( $(date +%s) - t0 )) s"
    grep -E "^(transfer|dev|test|generate|quantize|bench|kd alignment|learning rate|\{\"student)" "logs/s2-$name.log" \
      | cut -c1-240 | sed 's/^/   /'
    return 0
  fi
  echo "   FAIL after $(( $(date +%s) - t0 )) s; last lines of logs/s2-$name.log:"
  tail -n 12 "logs/s2-$name.log" | sed 's/^/   | /'
  FAILS=$((FAILS + 1))
  return 1
}

train() {  # train <run> <student> <extra args...>
  local run=$1 student=$2; shift 2
  step "train-$run" "$T" -m caia.train --student "$student" --steps "$STEPS" --lr "$LR" --seed "${run##*-s}" \
    $TRAIN_SIZE --out "runs/$run" "$@"
}

gen() {  # gen <run> [extra generate args]: test outputs of a trained student, one-line prompt
  local run=$1; shift
  if [ ! -d "runs/$run/final" ]; then
    echo "== gen-$run       skipped: runs/$run/final is missing"; FAILS=$((FAILS + 1)); return 1
  fi
  step "gen-$run" "$S" -m caia.generate --model "runs/$run/final" --items $TESTS --system student --eager \
    --label "$run" --out "runs/$run/test.jsonl" $FAKE "$@"
}

# ---------------------------------------------------------------- 0. frozen test sets
if ! step frozen "$S" -m caia.prep.curate --verify; then
  echo "Test sets differ from data/FROZEN.json: stopping before any generation or training."
  exit 90
fi

# ---------------------------------------------------------------- 1. teacher
step teacher "$S" -m caia.teacher_tasks --jobs transfer,dev,test --spec A --model "$TEACHER" $FAKE

# ---------------------------------------------------------------- 2. baselines
step gen-T4 "$S" -m caia.generate --model "$T4" --dtype auto --system A --max-model-len 4096 --items $TESTS \
  --label T4 --out runs/T4/test.jsonl $FAKE
step gen-B0-qwen "$S" -m caia.generate --model "$QWEN" --system A --max-model-len 4096 --eager --items $TESTS \
  --label B0-qwen --out runs/B0-qwen/test.jsonl $FAKE
step gen-B0-smol "$S" -m caia.generate --model "$SMOL" --system A --max-model-len 4096 --eager --items $TESTS \
  --label B0-smol --out runs/B0-smol/test.jsonl $FAKE

# ---------------------------------------------------------------- 3. learning-rate pick (S3 recipe, dev CE)
for lr in $LRS; do
  step "lr-$lr" "$T" -m caia.train --student "$QWEN" --replies "$TD/transfer" --dev "$TD/dev" --mode kd \
    --alpha 0.5 --lr "$lr" --steps "$STEPS" $TRAIN_SIZE --no-save --out "runs/lr/kd-$lr"
done
LR=$("$S" - <<'PY'
import glob, json
best = None
for f in glob.glob("runs/lr/*/metrics.json"):
    m = json.load(open(f))
    ce = (m.get("dev_after") or {}).get("dev_ce")
    if ce is not None and m.get("finite") and (best is None or ce < best[0]):
        best = (ce, m["lr"])
print(best[1] if best else 3e-5)
PY
)
echo "   learning rate for every arm: $LR" | tee runs/lr/chosen.txt

# ---------------------------------------------------------------- 4. core arms, seed 0 of each first
for seed in $SEEDS; do
  train "S3-s$seed" "$QWEN" --replies "$TD/transfer" --mode kd --alpha 0.5 && gen "S3-s$seed"
  train "S2-s$seed" "$QWEN" --replies "$TD/transfer" --mode ce && gen "S2-s$seed"
  train "S1-s$seed" "$QWEN" --replies "$TD/transfer" --only-source bitext --mode ce && gen "S1-s$seed"
  train "B1-s$seed" "$QWEN" --replies data/transfer/b1_gold.jsonl --mode ce && gen "B1-s$seed"
  if [ "$seed" = 0 ]; then
    train "S2smol-s0" "$SMOL" --replies "$TD/transfer" --mode ce && gen "S2smol-s0"
  fi
done

# ---------------------------------------------------------------- 5. 4-bit students
if [ "$DRY" != 1 ]; then
  for run in S3-s0 S2-s0; do
    if [ -d "runs/$run/final" ]; then
      step "gptq-$run" "$T" -m caia.quantize --model "runs/$run/final" --calib "$TD/transfer" --out "runs/$run-gptq/final" \
        && gen "$run-gptq" --dtype auto
    fi
  done
fi

# ---------------------------------------------------------------- 6. load tests
if [ "$DRY" != 1 ]; then
  B="-m caia.bench"
  step bench-T-cache   "$S" $B --model "$TEACHER" --system A --label T-cache --levels 1,4,16,64,128 --out runs/bench/T-cache.json
  step bench-T-nocache "$S" $B --model "$TEACHER" --system A --label T-nocache --no-prefix-cache --levels 1,4,16,64,128 --out runs/bench/T-nocache.json
  step bench-T4        "$S" $B --model "$T4" --dtype auto --system A --label T4 --levels 1,4,16,64,128 --out runs/bench/T4.json
  [ -d runs/S3-s0/final ] && step bench-S3-bf16 "$S" $B --model runs/S3-s0/final --label S3-bf16 --levels 1,4,16,64,128,256 --out runs/bench/S3-bf16.json
  [ -d runs/S3-s0-gptq/final ] && step bench-S3-4bit "$S" $B --model runs/S3-s0-gptq/final --dtype auto --label S3-4bit --levels 1,4,16,64,128,256 --out runs/bench/S3-4bit.json
  [ -d runs/S2smol-s0/final ] && step bench-smol "$S" $B --model runs/S2smol-s0/final --label S2smol --levels 1,4,16,64,128,256 --out runs/bench/S2smol.json
fi

# ---------------------------------------------------------------- 7. stretch: S5, the 1.5B student
if [ "$DRY" != 1 ]; then
  T_S5="--batch 32 --micro-batch 4 --grad-ckpt"
  step "train-S5-s0" "$T" -m caia.train --student "$QWEN15" --replies "$TD/transfer" --mode kd --alpha 0.5 \
    --steps "$STEPS" --lr "$LR" --seed 0 $T_S5 --out runs/S5-s0 && gen S5-s0
fi

for run in S3-s0 S2-s0 S3-s0-gptq S2-s0-gptq; do
  [ -d "runs/$run/final" ] && echo "$run" >> state/keep_ckpts.txt
done
echo "checkpoints to copy back: $(tr '\n' ' ' < state/keep_ckpts.txt)"
echo "session 2 queue done after $(( ($(date +%s) - T_START) / 60 )) min: $FAILS failed step(s)"
exit "$FAILS"
