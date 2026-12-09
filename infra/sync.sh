#!/usr/bin/env bash
# Move files between this Mac and the Lambda A100. Run on the Mac from the project folder.
# infra/lambda/session.sh calls these for you; run them by hand only on the manual path.
#
#   bash infra/sync.sh push            code, configs, spec, built data   -> A100
#   bash infra/sync.sh pull            results, teacher data, calibration, logs, env, state -> Mac
#                                      (model weights excluded)
#   bash infra/sync.sh pull-keep       weights of the runs listed in state/keep_ckpts.txt -> Mac
#   bash infra/sync.sh pull-ckpt RUN   one run's final weights -> Mac (about 1 GB for a 0.5B)
#   bash infra/sync.sh push-ckpt RUN   one run's final weights -> A100 (for a rerun session)
#   bash infra/sync.sh restore [DIR..] push earlier results back to a fresh instance (default: all of them)
#   bash infra/sync.sh verify          checksum every pulled file against the A100 copy
#   bash infra/sync.sh status          GPU use, tmux sessions, newest log lines
#
# Ownership keeps the two copies from overwriting each other:
#   the Mac owns  infra/ src/ run/ configs/ spec/ tests/ and the built data (transfer, test, dev, behaviour, pending)
#   the A100 owns runs/ data/teacher/ calib/ logs/ env/ state/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
CONF="${CAIA_SSH_CONFIG:-$HOME/.ssh/caia_a100.conf}"
if [ -f "$CONF" ]; then
  SSH=(ssh -F "$CONF" caia-a100)
  RSH="ssh -F $CONF"            # the default path has no spaces
else
  SSH=(ssh caia-a100)           # manual setup: a caia-a100 entry in ~/.ssh/config
  RSH="ssh"
fi
R="caia-a100"
PUSH=(infra src run configs spec tests data/transfer data/test data/dev data/behaviour data/pending data/MANIFEST.json data/FROZEN.json)
PULL=(runs data/teacher calib logs env state)
NO_WEIGHTS=(--exclude '*.safetensors' --exclude '*.bin' --exclude '*.pt' --exclude '*.pth'
            --exclude 'optimizer*' --exclude '__pycache__' --exclude '.DS_Store')

remote_has() { "${SSH[@]}" "test -e ~/caia/$1"; }

case "${1:-}" in
  push)
    "${SSH[@]}" 'mkdir -p ~/caia/data'
    for d in "${PUSH[@]}"; do
      [ -e "$d" ] || continue
      rsync -az -e "$RSH" --exclude '__pycache__' --exclude '.DS_Store' --exclude '.state' \
        "$d" "$R:caia/$(dirname "$d")/"
      echo "pushed  $d"
    done
    for f in pyproject.toml uv.lock; do
      if [ -e "$f" ]; then rsync -az -e "$RSH" "$f" "$R:caia/"; echo "pushed  $f"; fi
    done
    ;;
  pull)
    for d in "${PULL[@]}"; do
      if remote_has "$d"; then
        mkdir -p "$(dirname "$d")"
        rsync -az -e "$RSH" "${NO_WEIGHTS[@]}" "$R:caia/$d" "$(dirname "$d")/"
        echo "pulled  $d"
      fi
    done
    ;;
  pull-keep)
    keep=$("${SSH[@]}" 'cat ~/caia/state/keep_ckpts.txt 2>/dev/null || true')
    for run in $keep; do
      if ! remote_has "runs/$run/final"; then   # a failed step must never block the final pull and terminate
        echo "skipped runs/$run/final (not on the A100)"
        continue
      fi
      mkdir -p "runs/$run"
      rsync -az -e "$RSH" --exclude 'optimizer*' "$R:caia/runs/$run/final" "runs/$run/"
      echo "pulled  runs/$run/final"
    done
    ;;
  pull-ckpt)
    run="${2:?usage: bash infra/sync.sh pull-ckpt <run_id>}"
    mkdir -p "runs/$run"
    rsync -az -e "$RSH" --exclude 'optimizer*' "$R:caia/runs/$run/final" "runs/$run/"
    echo "pulled  runs/$run/final"
    ;;
  push-ckpt)
    run="${2:?usage: bash infra/sync.sh push-ckpt <run_id>}"
    "${SSH[@]}" "mkdir -p ~/caia/runs/$run"
    rsync -az -e "$RSH" "runs/$run/final" "$R:caia/runs/$run/"
    echo "pushed  runs/$run/final"
    ;;
  restore)
    shift
    if [ $# -gt 0 ]; then targets=("$@"); else targets=("${PULL[@]}"); fi   # e.g. restore data/teacher
    for d in "${targets[@]}"; do
      [ -e "$d" ] || continue
      [ "$d" = "state" ] && continue      # each session starts with fresh state markers
      "${SSH[@]}" "mkdir -p ~/caia/$(dirname "$d")"
      rsync -az -e "$RSH" "${NO_WEIGHTS[@]}" "$d" "$R:caia/$(dirname "$d")/"
      echo "restored $d"
    done
    ;;
  verify)
    mkdir -p infra/.state
    manifest="infra/.state/remote-manifest.sha256"
    "${SSH[@]}" 'cd ~/caia && find runs data/teacher calib logs env state -type f \
        ! -name "*.safetensors" ! -name "*.bin" ! -name "*.pt" ! -name "*.pth" \
        ! -name "optimizer*" ! -path "*__pycache__*" -print0 2>/dev/null | xargs -0 -r sha256sum' \
        > "$manifest"
    n=$(wc -l < "$manifest" | tr -d ' ')
    if shasum -a 256 -c --quiet "$manifest"; then
      echo "VERIFIED: all $n files on the A100 match the Mac copy"
    else
      echo "MISMATCH: run 'bash infra/sync.sh pull' again, then verify. Do not terminate yet."
      exit 1
    fi
    ;;
  status)
    "${SSH[@]}" 'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader;
      tmux ls 2>/dev/null || echo "no tmux session";
      f=$(ls -t ~/caia/logs/*.log 2>/dev/null | head -1);
      [ -n "$f" ] && { echo "--- $f"; tail -n 8 "$f"; };
      [ -x ~/caia/run/status.sh ] && bash ~/caia/run/status.sh || true'
    ;;
  *)
    sed -n '2,19p' "$0"
    exit 1
    ;;
esac
