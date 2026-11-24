#!/bin/bash
# Phase 1 chain, reordered 2026-11-23 so the long P block of combined_compact
# (k=12, ~7 h) runs last. Every stage skips configurations already recorded in
# raw/*.jsonl, so this script can be stopped and relaunched at any time; a
# stop loses only the configuration in flight. The one long single unit is
# reallog_full_root (stage 4, ~1-2 h, 6 h timeout).
# Usage:  nohup results/crisp/p1/logs/chain2.sh >/dev/null 2>&1 &
set -u
cd /home/matteo/nesy_runtime_monitoring
PY=data/venv-deepdfa/bin/python
LOG=results/crisp/p1/logs
echo "=== chain2 start $(date -u +%FT%TZ)" >> $LOG/phase1_synthetic.log
$PY experiments/crisp/run.py combined_compact --defer P >> $LOG/phase1_synthetic.log 2>&1 || exit 1
$PY experiments/crisp/run.py reallog_timing reallog_attempts reallog_combined >> $LOG/phase1_reallog.log 2>&1 || exit 1
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
  $PY experiments/crisp/reallog_constraints.py results/crisp/p1/reallog --sample 200 \
  >> $LOG/phase1_reallog_constraints.log 2>&1 || exit 1
$PY experiments/crisp/run.py reallog_full_root >> $LOG/phase1_reallog.log 2>&1 || exit 1
echo "=== chain2 P block $(date -u +%FT%TZ)" >> $LOG/phase1_synthetic.log
$PY experiments/crisp/run.py combined_compact >> $LOG/phase1_synthetic.log 2>&1 || exit 1
echo CHAIN_DONE >> $LOG/phase1_reallog.log
