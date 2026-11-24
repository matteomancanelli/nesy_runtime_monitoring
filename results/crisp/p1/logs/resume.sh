#!/bin/bash
# Resume Phase 1 of WS-A crisp from the last checkpoint (2026-11-23).
# The driver skips every configuration already present in raw/*.jsonl,
# so this re-runs only what is missing. Strictly sequential.
# Usage (from anywhere):  nohup results/crisp/p1/logs/resume.sh >/dev/null 2>&1 &
set -u
cd /home/matteo/nesy_runtime_monitoring
PY=data/venv-deepdfa/bin/python
LOG=results/crisp/p1/logs
$PY experiments/crisp/run.py compact combined_compact >> $LOG/phase1_synthetic.log 2>&1 || exit 1
$PY experiments/crisp/run.py reallog_timing reallog_attempts reallog_combined >> $LOG/phase1_reallog.log 2>&1 || exit 1
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
  $PY experiments/crisp/reallog_constraints.py results/crisp/p1/reallog --sample 200 \
  >> $LOG/phase1_reallog_constraints.log 2>&1 || exit 1
$PY experiments/crisp/run.py reallog_full_root >> $LOG/phase1_reallog.log 2>&1 || exit 1
echo CHAIN_DONE >> $LOG/phase1_reallog.log
