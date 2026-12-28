#!/bin/sh
# Rank every issue with semble in 4 processes, each with its own working trees. Safe to stop and start again.
#   sh collect/semble_run_all.sh TASKS.json REPOS_DIR WORK_DIR OUT.jsonl
set -e; here=$(cd "$(dirname "$0")" && pwd); tasks=$1; repos=$(cd "$2" && pwd); mkdir -p "$3"; work=$(cd "$3" && pwd); out=$4; n=4
for s in 0 1 2 3; do mkdir -p "$work/$s"; for r in "$repos"/*__*; do d="$work/$s/$(basename "$r")"; [ -e "$d/.git" ] || git -C "$r" worktree add -q --detach --no-checkout "$d"; done; done
for s in 0 1 2 3; do python "$here/semble_rankings.py" "$tasks" "$work/$s" "$out.$s" - $s $n > "$work/$s.log" 2>&1 & done; wait
cat "$out".[0-3] > "$out"; wc -l "$out"
