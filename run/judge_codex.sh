#!/usr/bin/env bash
# Second judging pass (8 Dec, 17:55): GPT (codex exec) finishes what Claude's usage limit cut short.
# Order by importance: pairwise retention (gate 1), then every ungraded reply (tier 1 first), then test-retest.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
$PY -m caia.judge run codex pairwise --workers 4 > logs/judge-codex-pairwise.log 2>&1
$PY -m caia.judge run codex main --repack --workers 4 > logs/judge-codex-main.log 2>&1
$PY -m caia.judge run codex retest --workers 4 > logs/judge-codex-retest.log 2>&1
$PY -m caia.judge collect
tail -n 1 logs/judge-codex-*.log
