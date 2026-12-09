#!/usr/bin/env bash
# Runs on the A100 inside tmux; started by infra/lambda/session.sh on the Mac.
#   bash ~/caia/infra/lambda/remote.sh calibrate|1|2|3
# Builds the environment, runs the session's queue, and writes its exit code to
# ~/caia/state/<session>.exit, which tells the Mac to pull, verify and terminate.
set -uo pipefail
SESSION="${1:?usage: remote.sh calibrate|1|2|3}"
REPO="$HOME/caia"
# vLLM 0.32 warms up FlashInfer's top-k/top-p sampler, which JIT-compiles with ninja (absent on
# Lambda Stack) and kills engine start-up. My requests carry per-request seeds, which never use
# that sampler, so turning it off changes no output. Found in session 1, 8 Dec.
export VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p "$REPO/state" "$REPO/logs"
rm -f "$REPO/state/$SESSION.exit"
{
  echo "== session $SESSION started $(date '+%a %d %b %H:%M:%S')"
  bash "$REPO/infra/lambda/setup.sh" || exit 11
  case "$SESSION" in
    calibrate) bash "$REPO/infra/lambda/calibrate.sh" ;;
    *)         bash "$REPO/run/session$SESSION.sh" ;;
  esac
} 2>&1 | tee -a "$REPO/logs/session-$SESSION.log"
code=${PIPESTATUS[0]}
echo "== session $SESSION finished $(date '+%H:%M:%S') with exit code $code" | tee -a "$REPO/logs/session-$SESSION.log"
echo "$code" > "$REPO/state/$SESSION.exit"
