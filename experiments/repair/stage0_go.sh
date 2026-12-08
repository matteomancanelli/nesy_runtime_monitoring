#!/usr/bin/env bash
# Stage 0 pipeline (WS-D). Single resume command, from the repo root:
#   setsid nohup bash experiments/repair/stage0_go.sh >> results/repair/stage0_v1/go.log 2>&1 < /dev/null &
# Every step skips finished work (pools per seed, tasks per file, units per JSONL
# record, Spot checks per record), so a restart loses at most the units in flight.
# A second copy exits immediately (flock). The current state is in
# results/repair/stage0_v1/STATUS.
set -u
cd "$(dirname "$0")/../.."
OUT=results/repair/stage0_v1
PY=/home/matteo/miniconda3/envs/nesy-monitoring/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p "$OUT"
exec 9>"$OUT/.go.lock"
flock -n 9 || { echo "$(date '+%F %T') go: another stage0_go.sh holds the lock; exiting"; exit 1; }

log() { echo "$(date '+%F %T') go: $*"; }
status() { echo "$(date '+%F %T') $*" > "$OUT/STATUS"; log "STATUS $*"; }
run() { "$PY" -m experiments.repair.stage0_run "$@"; }
stop() { status "STOPPED: $* (left for the author; see go.log)"; exit 1; }

search() {  # $1 = tasks per family, $2 = phase; two single-thread workers
  rm -rf "$OUT/claims"
  run search --n "$1" --worker 0 --phase "$2" >> "$OUT/worker0.log" 2>&1 &
  local p0=$!
  run search --n "$1" --worker 1 --phase "$2" >> "$OUT/worker1.log" 2>&1 &
  local p1=$!
  wait $p0; local r0=$?
  wait $p1; local r1=$?
  rm -rf "$OUT/claims"
  [ $r0 -eq 0 ] && [ $r1 -eq 0 ] || stop "$2 search worker exit codes $r0 $r1"
}

log "start pid $$"
run config || stop "config.json differs from the code (definitions are frozen)"
status "building pools"
run pools || stop "pool build failed"
status "correctness checks"
run check || stop "correctness check failed (checks.json)"
run spotcheck || stop "Spot vs brute-force check failed (spotcheck.json)"

if [ ! -f "$OUT/estimate.json" ]; then
  status "smoke run (10 tasks per family) started"
  search 10 smoke
  run equiv || stop "equivalence pass (smoke) failed"
  run estimate > "$OUT/estimate.out" || stop "estimate failed"
fi
N=$("$PY" -c "import json;print(json.load(open('$OUT/estimate.json'))['n_tasks_per_family'])")
status "full run started, $N tasks per family"
search "$N" full
status "equivalence pass"
run equiv || stop "equivalence pass failed"
run summarize > "$OUT/summarize.out" || stop "summarize failed"
V=$("$PY" -c "import json;print(json.load(open('$OUT/summary.json'))['decision']['verdict'])")
status "DONE, $N tasks per family; verdict $V (summary.txt)"
touch "$OUT/DONE"
