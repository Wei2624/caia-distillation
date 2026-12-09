#!/usr/bin/env bash
# One GPU session, start to finish, at the lowest cost. Run on the Mac from the project folder:
#
#   bash infra/lambda/session.sh calibrate      # session 0: environment + calibration (~35 min)
#   bash infra/lambda/session.sh 1              # session 1: smoke test + teacher validation
#   bash infra/lambda/session.sh 2              # session 2: the main queue (~5 h, overnight)
#   bash infra/lambda/session.sh 3              # session 3: reruns, only if needed
# Options, after the session name:
#   --attach   run on the instance you launched on the website instead of launching one
#   --keep     leave the instance running at the end (it keeps billing)
#
# What it does:
#   1. Launches the instance through the Lambda API (with --attach: takes over yours).
#   2. Pushes the code and runs setup plus the session's queue in tmux on the A100.
#   3. Pulls results every 10 minutes while the queue runs.
#   4. When the queue ends: final pull, checksum verify, then terminate.
#   It terminates only after a verified pull.
#
# Keep the Mac awake and online until it finishes: plugged in, lid open. The script blocks
# idle sleep itself. Hard cap: after CAIA_MAX_HOURS (default 8) it stops the queue, pulls,
# verifies and terminates.
set -uo pipefail

SESSION="${1:-}"
[ $# -gt 0 ] && shift
KEEP=0
ATTACH=0
for opt in "$@"; do
  case "$opt" in
    --keep)   KEEP=1 ;;
    --attach) ATTACH=1 ;;
    *) echo "unknown option: $opt"; SESSION="" ;;
  esac
done
case "$SESSION" in calibrate|1|2|3) ;; *) sed -n '2,21p' "$0"; exit 2 ;; esac
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
SSH="bash infra/lambda/ssh.sh"
POLL="${CAIA_POLL_SECONDS:-120}"
PULL_EVERY="${CAIA_PULL_SECONDS:-600}"
MAX_H="${CAIA_MAX_HOURS:-8}"
LOG="infra/.state/session-$SESSION-$(date +%Y%m%d-%H%M).log"
mkdir -p infra/.state
exec > >(tee -a "$LOG") 2>&1

log()    { echo "[$(date +%H:%M)] $*"; }
notify() { osascript -e "display notification \"$1\" with title \"Caia session $SESSION\"" >/dev/null 2>&1 || true; }
cost() {
  python3 - <<'PY' 2>/dev/null || echo "?"
import json, time
s = json.load(open("infra/.state/instance.json"))
h = (time.time() - s["launched_at"]) / 3600
print(f"{h:.2f} h, about ${h * s.get('price', 1.99):.2f}")
PY
}

if [ "$SESSION" != calibrate ] && [ ! -f "run/session$SESSION.sh" ]; then
  echo "run/session$SESSION.sh does not exist yet; Claude writes it before this session."
  exit 2
fi
caffeinate -i -w $$ >/dev/null 2>&1 &   # no idle sleep while this script runs

if [ "$ATTACH" -eq 1 ]; then
  log "attaching to the instance you launched on the website (session $SESSION)"
  if ! python3 infra/lambda/cloud.py adopt ${CAIA_ADOPT_ARGS:-}; then
    log "Could not attach, and this script launched nothing. 'python3 infra/lambda/cloud.py list' shows what is running."
    notify "Attach failed"
    exit 1
  fi
else
  log "launching (session $SESSION)"
  if ! python3 infra/lambda/cloud.py launch ${CAIA_LAUNCH_ARGS:-}; then
    if [ -f infra/.state/instance.json ]; then
      log "Launch did not finish cleanly, and an instance may be running."
      log "Check with: python3 infra/lambda/cloud.py status, then terminate if needed."
    fi
    notify "Launch failed"
    exit 1
  fi
fi
START=$(date +%s)

log "pushing code"
bash infra/sync.sh push || { log "push failed; the instance is still running"; notify "Push failed"; exit 1; }
if [ "$SESSION" = 3 ]; then
  # reruns need earlier results back on the instance; CAIA_RESTORE limits it (the decline fix needs data/teacher)
  # if it fails, the queue's own data check stops it, and the session still pulls, verifies and terminates
  bash infra/sync.sh restore ${CAIA_RESTORE:-} || log "restore failed; the queue will stop at its data check"
fi
$SSH "mkdir -p ~/caia/state && tmux new-session -d -s caia 'bash ~/caia/infra/lambda/remote.sh $SESSION'" \
  || { log "could not start the queue; the instance is still running"; notify "Start failed"; exit 1; }
log "queue started. Watch live: bash infra/lambda/ssh.sh -t tmux attach -t caia  (detach: Ctrl-b d)"

last_pull=$(date +%s)
down_since=0
timeout=0
code=""
while :; do
  sleep "$POLL"
  out=$($SSH "if [ -f ~/caia/state/$SESSION.exit ]; then echo EXIT=\$(cat ~/caia/state/$SESSION.exit); fi; tail -n 1 ~/caia/logs/session-$SESSION.log 2>/dev/null; true" 2>/dev/null)
  rc=$?
  now=$(date +%s)
  if [ "$rc" -eq 255 ]; then
    [ "$down_since" -eq 0 ] && down_since=$now
    log "A100 not reachable (from $(( (now - down_since) / 60 )) min ago); still waiting, not terminating"
    if [ $(( now - down_since )) -ge 1800 ] && [ $(( now - down_since )) -lt $(( 1800 + POLL )) ]; then
      notify "A100 unreachable for 30 min. Check the dashboard."
    fi
    continue
  fi
  down_since=0
  if printf '%s\n' "$out" | grep -q '^EXIT='; then
    code=$(printf '%s\n' "$out" | sed -n 's/^EXIT=//p' | head -n 1)
    break
  fi
  log "$(( (now - START) / 60 )) min, $(cost) | $(printf '%s\n' "$out" | grep -v '^EXIT=' | tail -n 1 | cut -c1-110)"
  if [ $(( now - last_pull )) -ge "$PULL_EVERY" ]; then
    bash infra/sync.sh pull >/dev/null 2>&1 && last_pull=$now
  fi
  if [ $(( now - START )) -ge $(( MAX_H * 3600 )) ]; then
    log "reached the ${MAX_H} h cap: stopping the queue"
    $SSH "tmux kill-session -t caia" >/dev/null 2>&1
    timeout=1
    break
  fi
done

if [ "$timeout" -eq 1 ]; then
  log "queue stopped at the cap"
else
  log "queue finished with exit code $code"
fi
verified=0
for attempt in 1 2 3; do
  bash infra/sync.sh pull && bash infra/sync.sh pull-keep && bash infra/sync.sh verify && { verified=1; break; }
  log "pull or verify failed (attempt $attempt); retrying in 30 s"
  sleep 30
done

if [ "$verified" -ne 1 ]; then
  log "NOT terminating: the Mac copy could not be verified. The instance is still billing."
  log "Fix the pull, run 'bash infra/sync.sh verify', then 'python3 infra/lambda/cloud.py terminate'."
  notify "Not terminated: verify failed"
  exit 1
fi
if [ "$KEEP" -eq 1 ]; then
  log "verified. --keep given, so the instance stays up and keeps billing ($(cost))."
  notify "Done, verified; instance kept"
  exit 0
fi
python3 infra/lambda/cloud.py terminate --yes
status="finished (exit code $code)"
[ "$timeout" -eq 1 ] && status="stopped at the ${MAX_H} h cap"
log "session $SESSION $status; results verified on the Mac; instance terminated"
notify "Session $SESSION $status. Verified and terminated."
[ "$timeout" -eq 0 ] && [ "$code" = "0" ]
