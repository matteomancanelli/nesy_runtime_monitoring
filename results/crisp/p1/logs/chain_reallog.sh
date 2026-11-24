#!/bin/bash
# Waits for the synthetic driver, then runs the real-log phase strictly sequentially.
cd /home/matteo/nesy_runtime_monitoring
PY=data/venv-deepdfa/bin/python
while kill -0 1041790 2>/dev/null; do sleep 30; done
$PY experiments/crisp/run.py reallog_timing reallog_attempts reallog_combined >> results/crisp/p1/logs/phase1_reallog.log 2>&1
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= $PY experiments/crisp/reallog_constraints.py results/crisp/p1/reallog --sample 200 >> results/crisp/p1/logs/phase1_reallog_constraints.log 2>&1
$PY experiments/crisp/run.py reallog_full_root >> results/crisp/p1/logs/phase1_reallog.log 2>&1
echo CHAIN_DONE >> results/crisp/p1/logs/phase1_reallog.log
