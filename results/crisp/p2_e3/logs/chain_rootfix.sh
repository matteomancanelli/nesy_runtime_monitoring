#!/bin/bash
# WS-A correction run (2026-11-24): waits for chain_p2.sh (PID given as $1) to
# exit, then reruns resp root at and past the Spot wall without the Spot
# cross-check (see g_rootfix in experiments/crisp/e3_families.py). Resumable.
cd /home/matteo/nesy_runtime_monitoring || exit 1
while kill -0 "$1" 2>/dev/null; do sleep 60; done
PY=data/venv-deepdfa/bin/python
LOG=results/crisp/p2_e3/logs
echo "=== rootfix start $(date -u +%FT%TZ)" >> $LOG/rootfix.log
$PY experiments/crisp/e3_families.py rootfix >> $LOG/rootfix.log 2>&1 && echo "ROOTFIX_DONE $(date -u +%FT%TZ)" >> $LOG/rootfix.log || echo "ROOTFIX_FAILED rc=$? $(date -u +%FT%TZ)" >> $LOG/rootfix.log
