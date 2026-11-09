#!/bin/bash
# Eighteenth AWS queue: idea A, a trainable temperature. exp(float32 log 100) = 100.0000076 > 100, so the old
# clamp(max=100) zeroed the logit_scale gradient from step 0 and the scale never trained. E4 with --max_scale 1000.
# Starts now, alongside run_phrases.sh (B3_raw, E4_pool; GPU has room). Whichever queue ends last powers off:
# if run_phrases.sh finishes first, this stops it before its shutdown.
# Usage (inside ~/sr): nohup bash aws/run_temp.sh > temp.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local"; O=out/ours
( python ours/train_ours.py $C --max_scale 1000 --limit 300 --epochs 1 --out /tmp/sm_temp 2>&1 | grep -E "^epoch|Error|Traceback" | head -3
  if [ -f /tmp/sm_temp/seed0/DONE ]; then
    [ -f $O/E4_tfree/seed0/DONE ] || { echo "=== E4_tfree"; python ours/train_ours.py $C --max_scale 1000 --out $O/E4_tfree || echo "=== E4_tfree FAILED"; }
  else echo "=== temp smoke FAILED"; fi
  echo "=== E4_tfree finished at $(date)" ) &
T=$!
while kill -0 $T 2>/dev/null; do
  if grep -q "PHRASES QUEUE DONE" phrases.log && pgrep -f "bash aws/run_phrases.sh" >/dev/null; then
    pkill -f "bash aws/run_phrases.sh"; echo "phrases queue stopped before its shutdown at $(date)"; fi
  sleep 10; done
if pgrep -f "bash aws/run_phrases.sh" >/dev/null; then echo "=== TEMP QUEUE DONE at $(date); run_phrases.sh will power off"
else echo "=== TEMP QUEUE DONE at $(date)"; sleep 120; sudo shutdown -h now; fi
