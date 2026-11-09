#!/bin/bash
# Fourteenth AWS queue, chained after run_regions_viz.sh: the text side. E4 with the v2 sentence splitter, and E4
# with a 2-layer Transformer across sentences in the aggregator. Powers off when done.
# Usage (inside ~/sr): nohup bash aws/run_text.sh > text.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until grep -q "REGIONS VIZ DONE" regions_viz.log 2>/dev/null; do sleep 60; done
pkill -f "^bash aws/run_regions_viz.sh"; echo "viz queue stopped before its shutdown at $(date)"
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local"; O=out/ours
python ours/train_ours.py $C --split v2 --agg_layers 2 --limit 300 --epochs 1 --out /tmp/sm_text 2>&1 | grep -E "^epoch|trainable|Error" | head -3
[ -f /tmp/sm_text/seed0/DONE ] || { echo "=== smoke FAILED"; sleep 120; sudo shutdown -h now; }
run() { n=$1; shift; [ -f $O/$n/seed0/DONE ] && return; echo "=== $n $*"; python ours/train_ours.py $C --out $O/$n "$@" || echo "=== $n FAILED"; }
run E4_split2 --split v2
run E4_aggT --agg_layers 2
echo "=== TEXT DONE at $(date)"; sleep 120; sudo shutdown -h now
