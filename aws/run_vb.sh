#!/bin/bash
# Twenty-first AWS queue: learned per-view offsets in the matching head (--view_bias), raw-text protocol, E4_raw
# otherwise. Starts alongside E4_raw_hn (run_hn.sh) once the raw-text seeds finish; stops run_hn.sh before its
# shutdown and powers off when both are done.
# Usage (inside ~/sr): nohup bash aws/run_vb.sh > vb.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until grep -q "raw queue stopped" hn.log 2>/dev/null; do sleep 10; done
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local"
( python ours/train_ours.py $C --keep_names --view_bias --limit 300 --epochs 1 --out /tmp/sm_vb 2>&1 | grep -E "^epoch|Error|Traceback" | head -3
  if [ -f /tmp/sm_vb/seed0/DONE ]; then
    [ -f out/ours/E4_raw_vb/seed0/DONE ] || { echo "=== E4_raw_vb"; python ours/train_ours.py $C --keep_names --view_bias --out out/ours/E4_raw_vb || echo "=== E4_raw_vb FAILED"; }
  else echo "=== vb smoke FAILED"; fi
  echo "=== E4_raw_vb finished at $(date)" ) &
T=$!
until grep -q "HN QUEUE DONE" hn.log; do sleep 10; done
pkill -f "bash aws/run_hn.sh"; echo "hn queue stopped before its shutdown at $(date)"
wait $T
echo "=== VB QUEUE DONE at $(date)"; sleep 120; sudo shutdown -h now
