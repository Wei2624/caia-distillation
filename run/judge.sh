#!/usr/bin/env bash
# Judging on the Mac (plan §8): Claude grades main, pairwise and retest; Codex grades the core-300 overlap in parallel.
# Resumable: every grade is cached by content hash, so rerunning skips finished work.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
mkdir -p logs
( $PY -m caia.judge run codex overlap --workers 3 > logs/judge-codex-overlap.log 2>&1 ) &
codex_pid=$!
$PY -m caia.judge run claude main --workers 4 > logs/judge-claude-main.log 2>&1
$PY -m caia.judge run claude pairwise --workers 4 > logs/judge-claude-pairwise.log 2>&1
$PY -m caia.judge run claude retest --workers 4 > logs/judge-claude-retest.log 2>&1
wait $codex_pid
$PY -m caia.judge collect
tail -n 2 logs/judge-*.log
