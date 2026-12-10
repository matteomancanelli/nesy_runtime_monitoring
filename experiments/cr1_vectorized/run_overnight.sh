#!/usr/bin/env bash
# CR1 overnight launcher. Starts (or resumes) the driver detached from the
# terminal and from the Claude/VS Code session (setsid + nohup), so it survives
# closing the editor. Completed units are skipped on restart, so resuming after
# a crash or a Windows/WSL suspend is the same command.
#
#   bash experiments/cr1_vectorized/run_overnight.sh [phases...]     # default: gate bpic syn ablation
#   data/venv-deepdfa/bin/python experiments/cr1_vectorized/driver.py status
#   tail -f results/cr1_vectorized/driver.log
#   kill "$(cat results/cr1_vectorized/driver.pid)"                  # stop (resume later)
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="${CR1_OUT:-results/cr1_vectorized}"
mkdir -p "$OUT"
PHASES="${*:-gate bpic syn ablation}"
if [ -f "$OUT/driver.pid" ] && kill -0 "$(cat "$OUT/driver.pid")" 2>/dev/null; then
  echo "driver already running (pid $(cat "$OUT/driver.pid"))"; exit 1
fi
setsid nohup data/venv-deepdfa/bin/python experiments/cr1_vectorized/driver.py run --phases $PHASES \
  >> "$OUT/driver.log" 2>&1 < /dev/null &
echo $! > "$OUT/driver.pid"
echo "started driver pid $(cat "$OUT/driver.pid"); log: $OUT/driver.log"
