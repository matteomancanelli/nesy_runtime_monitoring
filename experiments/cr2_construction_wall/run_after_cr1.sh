#!/usr/bin/env bash
# CR2 queued after CR1 (author request 2026-12-09: start CR2 without waiting
# for approval once CR1 is done). Detached with setsid + nohup, so it survives
# closing the editor.
#
# 1. Waits until the CR1 driver process exits (polls every 60 s).
# 2. If CR1's log ends with ALL_DONE: runs CR1 derive.py (tables only), then
#    starts the CR2 driver (phases gate grid sens) in the foreground of this
#    script. If CR1 ended without ALL_DONE, CR2 is NOT started.
#
#   setsid nohup bash experiments/cr2_construction_wall/run_after_cr1.sh \
#       >> results/cr2_construction_wall/chain.log 2>&1 < /dev/null &
#
# Resume CR2 later (completed units are skipped):
#   bash experiments/cr2_construction_wall/run_overnight.sh
# Status:  data/venv-deepdfa/bin/python experiments/cr2_construction_wall/driver.py status
# Stop:    kill "$(cat results/cr2_construction_wall/driver.pid)"
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT=results/cr2_construction_wall
CR1=results/cr1_vectorized
PY=data/venv-deepdfa/bin/python
mkdir -p "$OUT"
echo $$ > "$OUT/chain.pid"
ts() { date '+%Y-%m-%d %H:%M:%S'; }
echo "$(ts) chain: waiting for the CR1 driver (pid $(cat $CR1/driver.pid))"
while kill -0 "$(cat $CR1/driver.pid)" 2>/dev/null; do sleep 60; done
if ! tail -n 3 "$CR1/driver.log" | grep -q ALL_DONE; then
  echo "$(ts) chain: CR1 driver exited without ALL_DONE; CR2 not started"
  exit 1
fi
echo "$(ts) chain: CR1 ALL_DONE; deriving CR1 tables"
"$PY" experiments/cr1_vectorized/derive.py >> "$OUT/chain.log" 2>&1 || echo "$(ts) chain: CR1 derive failed (CR2 starts anyway)"
sleep 30  # let the machine settle
echo "$(ts) chain: starting the CR2 driver"
"$PY" experiments/cr2_construction_wall/driver.py run --phases gate grid sens >> "$OUT/driver.log" 2>&1 &
echo $! > "$OUT/driver.pid"
wait "$(cat $OUT/driver.pid)"
rc=$?
echo "$(ts) chain: CR2 driver exited rc=$rc"
