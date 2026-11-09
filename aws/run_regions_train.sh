#!/bin/bash
# Twelfth AWS queue, chained after run_regions.sh: does replacing the 4x4 grid with detected regions help?
# E4-coarse (global + 2x2) separates the effect of dropping 4x4 from the effect of adding boxes (E4-det).
# Usage (inside ~/sr): nohup bash aws/run_regions_train.sh > regions_train.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until grep -q "REGIONS DONE\|FAILED" regions.log; do sleep 60; done
grep -q "REGIONS DONE" regions.log || { echo "=== regions queue failed"; sleep 120; sudo shutdown -h now; }
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local"; O=out/ours
python ours/train_ours.py $C --regions out/regions --limit 300 --epochs 1 --out /tmp/sm_det 2>&1 | grep -E "^epoch|trainable|Error" | head -3
[ -f /tmp/sm_det/seed0/DONE ] || { echo "=== smoke FAILED"; sleep 120; sudo shutdown -h now; }
run() { n=$1; shift; [ -f $O/$n/seed0/DONE ] && return; echo "=== $n $*"; python ours/train_ours.py $C --out $O/$n "$@" || echo "=== $n FAILED"; }
run E4_det --regions out/regions
run E4_coarse --coarse
echo "=== REGIONS TRAIN DONE at $(date)"; sleep 120; sudo shutdown -h now
