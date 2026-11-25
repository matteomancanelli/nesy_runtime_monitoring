#!/bin/bash
# WS-A crisp Phase 2 chain (author-approved 2026-11-24). Resumable: every stage
# skips rows already in results/crisp/p2_e3/raw/*.jsonl or p2_replay/raw/replay.jsonl.
# Families first, then the replay (queue item 2). One worker at a time.
cd /home/matteo/nesy_runtime_monitoring || exit 1
PY=data/venv-deepdfa/bin/python
LOG=results/crisp/p2_e3/logs
echo "=== chain_p2 start $(date -u +%FT%TZ)" >> $LOG/e3.log
{
  $PY experiments/crisp/e3_families.py spot &&
  $PY experiments/crisp/e3_families.py table &&
  $PY experiments/crisp/e3_families.py admission &&
  $PY experiments/crisp/e3_families.py timing &&
  $PY experiments/crisp/e3_families.py combined
} >> $LOG/e3.log 2>&1 || echo "E3_FAILED rc=$? $(date -u +%FT%TZ)" >> $LOG/e3.log
echo "=== replay start $(date -u +%FT%TZ)" >> $LOG/replay.log
$PY experiments/crisp/replay_root_bits.py >> $LOG/replay.log 2>&1 || echo "REPLAY_FAILED rc=$?" >> $LOG/replay.log
echo "CHAIN_DONE $(date -u +%FT%TZ)" >> $LOG/e3.log
