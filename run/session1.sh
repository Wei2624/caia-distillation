#!/usr/bin/env bash
# Session 1 queue. infra/lambda/remote.sh runs it on the A100 after setup.sh (plan §11; scope decided 7 Dec):
#   1. teacher      one vLLM engine: behaviour paraphrases, French translations, spec A and spec B on the
#                   150 validation prompts, and 50 smoke-test replies with top-20 log-probs
#   2. train_qwen   smoke training: Qwen 0.5B, token-level KD (CE + KL to the teacher's top-20)
#   3. train_smol   smoke training: SmolLM2 360M, sequence-level KD (text, its own tokenizer)
#   4. student_gen  the Qwen smoke student answers 40 dev prompts under the one-line prompt
#   5. checks       rule-based checks on those replies
#   6. calibrate    speeds and memory for session 2's estimates (session 0 was skipped)
# Every step runs even if an earlier one failed. The exit code is the number of failed steps.
set -uo pipefail
REPO="$HOME/caia"
cd "$REPO"
S="$HOME/venvs/serve/bin/python"   # vLLM
T="$HOME/venvs/train/bin/python"   # PyTorch + Transformers
export PYTHONPATH="$REPO/src" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
mkdir -p logs state data/teacher runs
: > state/keep_ckpts.txt   # smoke checkpoints are not worth copying back
FAILS=0

gpu_free() {  # vLLM keeps the GPU until its process exits; wait up to 90 s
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
  printf '== %-12s %s\n' "$name" "$(date +%H:%M:%S)"
  if "$@" > "logs/s1-$name.log" 2>&1; then
    echo "   ok in $(( $(date +%s) - t0 )) s"
    grep -E "^(paraphrase|translate|validate|smoke|generate|kd alignment|\{\"student)" "logs/s1-$name.log" \
      | cut -c1-220 | sed 's/^/   /'
  else
    echo "   FAIL after $(( $(date +%s) - t0 )) s; last lines of logs/s1-$name.log:"
    tail -n 15 "logs/s1-$name.log" | sed 's/^/   | /'
    FAILS=$((FAILS + 1))
  fi
}

step teacher     "$S" -m caia.teacher_tasks --jobs paraphrase,translate,validate,smoke
step train_qwen  "$T" -m caia.train --student Qwen/Qwen2.5-0.5B-Instruct --replies data/teacher/smoke \
                   --mode kd --alpha 0.5 --lr 3e-5 --epochs 3 --batch 16 --micro-batch 8 --out runs/smoke-qwen
step train_smol  "$T" -m caia.train --student HuggingFaceTB/SmolLM2-360M-Instruct --replies data/teacher/smoke \
                   --mode ce --lr 3e-5 --epochs 1 --batch 16 --micro-batch 8 --no-save --out runs/smoke-smol
step student_gen "$S" -m caia.generate --model runs/smoke-qwen/final --items data/dev/dev_en.jsonl \
                   --sample 40 --system student --eager --out runs/smoke-qwen/dev40.jsonl
step checks      "$S" -m caia.checks --replies runs/smoke-qwen/dev40.jsonl --out runs/smoke-qwen/dev40.checks.json
step calibrate   bash infra/lambda/calibrate.sh

echo "session 1 queue done: $FAILS failed step(s)"
exit "$FAILS"
