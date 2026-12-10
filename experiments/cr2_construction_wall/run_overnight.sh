#!/usr/bin/env bash
# CR2 launcher (start or resume; completed units are skipped). Detached with
# setsid + nohup.
#   bash experiments/cr2_construction_wall/run_overnight.sh [phases...]   # default: gate grid sens
#   data/venv-deepdfa/bin/python experiments/cr2_construction_wall/driver.py status
#   tail -f results/cr2_construction_wall/driver.log
#   kill "$(cat results/cr2_construction_wall/driver.pid)"                # stop (resume later)
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="${CR2_OUT:-results/cr2_construction_wall}"
mkdir -p "$OUT"
PHASES="${*:-gate grid sens}"
if [ -f "$OUT/driver.pid" ] && kill -0 "$(cat "$OUT/driver.pid")" 2>/dev/null; then
  echo "driver already running (pid $(cat "$OUT/driver.pid"))"; exit 1
fi
setsid nohup data/venv-deepdfa/bin/python experiments/cr2_construction_wall/driver.py run --phases $PHASES \
  >> "$OUT/driver.log" 2>&1 < /dev/null &
echo $! > "$OUT/driver.pid"
echo "started driver pid $(cat "$OUT/driver.pid"); log: $OUT/driver.log"
