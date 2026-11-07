#!/bin/bash
# Thirteenth AWS queue, chained after run_regions_train.sh: sentence-view statistics over the test set for E4-det
# (which view, grid or detected box, each sentence matches), for the error viewer. Powers off when done.
# Usage (inside ~/sr): nohup bash aws/run_regions_viz.sh > regions_viz.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until grep -q "REGIONS TRAIN DONE\|FAILED\|queue failed" regions_train.log 2>/dev/null; do sleep 60; done
pkill -f "^bash aws/run_regions_train.sh"; echo "train queue stopped before its shutdown at $(date)"
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local"
[ -f out/ours/E4_det/seed0/DONE ] && python ours/train_ours.py $C --regions out/regions --out out/viz_E4_det --viz out/ours/E4_det/seed0/best.pt --viz_q all || echo "=== viz E4_det FAILED"
echo "=== REGIONS VIZ DONE at $(date)"; sleep 120; sudo shutdown -h now
