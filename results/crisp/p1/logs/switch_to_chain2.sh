#!/bin/bash
# One-off: let the running resume.sh driver finish the DeepDFA cells of
# combined_compact, stop it when it starts the first P cell (nothing of that
# cell is recorded), then launch chain2.sh.
cd /home/matteo/nesy_runtime_monitoring
L=results/crisp/p1/logs
RESUME=1169180; DRIVER=1169181
while kill -0 $DRIVER 2>/dev/null; do
  W=$(pgrep -P $DRIVER -f 'worker.py' | head -1)
  if [ -n "$W" ] && tr '\0' ' ' < /proc/$W/cmdline | grep -q '"task": "combined", "monitor": "P"'; then
    kill -9 $RESUME; kill -9 $DRIVER; kill -9 -- -$W 2>/dev/null; kill -9 $W 2>/dev/null
    echo "=== switch: stopped resume.sh driver at first P combined cell $(date -u +%FT%TZ)" >> $L/phase1_synthetic.log
    break
  fi
  sleep 5
done
sleep 3
nohup $L/chain2.sh >/dev/null 2>&1 &
echo "launched chain2 $(date)"
