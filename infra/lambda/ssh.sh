#!/usr/bin/env bash
# Open a shell on the A100, or run a command there, with this project's SSH settings.
#   bash infra/lambda/ssh.sh                          # interactive shell
#   bash infra/lambda/ssh.sh -t tmux attach -t caia   # watch the running session
#   bash infra/lambda/ssh.sh nvidia-smi               # one command
CONF="${CAIA_SSH_CONFIG:-$HOME/.ssh/caia_a100.conf}"
if [ -f "$CONF" ]; then
  exec ssh -F "$CONF" caia-a100 "$@"
else
  exec ssh caia-a100 "$@"   # manual setup: a caia-a100 entry in ~/.ssh/config
fi
