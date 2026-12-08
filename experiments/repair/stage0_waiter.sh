#!/usr/bin/env bash
# Stage 0 waiter (WS-D). Starts experiments/repair/stage0_go.sh only when the
# crisp session's jobs are finished:
#   1. results/crisp/p3_multilog/driver.log contains ALL_DONE, and
#   2. no process matches the crisp experiments path for 10 consecutive minutes:
#      polls every 60 s, all empty, the first and last >= 600 s apart by the
#      wall clock (sleep 60 measured 55-58 s on this WSL host, so polls are not counted).
# The crisp path is assembled at run time, so it never appears on any command
# line (this script's own or its children's) and cannot match itself.
# Launch:  setsid nohup bash experiments/repair/stage0_waiter.sh >> results/repair/stage0_v1/waiter.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/../.."
OUT=results/repair/stage0_v1
mkdir -p "$OUT"
PAT="experiments/cri""sp/"
DRIVER_LOG="results/crisp/p3_multilog/driver.log"
log() { echo "$(date '+%F %T') waiter: $*"; }

log "start pid $$"
echo "$(date '+%F %T') waiting for the crisp session (waiter pid $$)" > "$OUT/STATUS"
until grep -q ALL_DONE "$DRIVER_LOG" 2>/dev/null; do sleep 60; done
log "ALL_DONE found in $DRIVER_LOG"
first_quiet=""
while :; do
  now=$(date +%s)
  if pgrep -f "$PAT" > /dev/null; then
    [ -n "$first_quiet" ] && log "crisp process seen again; quiet window reset"
    first_quiet=""
  else
    [ -z "$first_quiet" ] && first_quiet=$now
    log "quiet poll, $((now - first_quiet)) s since the first quiet poll"
    [ $((now - first_quiet)) -ge 600 ] && break
  fi
  sleep 60
done
log "crisp quiet for >= 600 s; starting stage0_go.sh"
exec bash experiments/repair/stage0_go.sh >> "$OUT/go.log" 2>&1 < /dev/null
