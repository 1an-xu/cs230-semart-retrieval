#!/bin/bash
# Ninth AWS queue: common-mode centering of the sentence-tile score (--local_center), alone and with the local
# auxiliary loss, then sentence-tile statistics over the whole test set for the new models and for E4 + local loss.
# Usage (inside ~/sr): nohup bash aws/run_center.sh > center.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
C="--data data/SemArt --feats out/feats --tok clip_tok"; O=out/ours; E4="--text sent --image tiles --local"
run() { n=$1; shift; [ -f $O/$n/seed0/DONE ] && return; echo "=== $n $*"; python ours/train_ours.py $C --out $O/$n $E4 "$@" || echo "=== $n FAILED"; }
viz() { n=$1; shift; [ -f out/viz_$n/seed0/viz.json ] || { echo "=== viz $n"; python ours/train_ours.py $C --out out/viz_$n $E4 "$@" --viz $O/$n/seed0/best.pt --viz_q all || echo "=== viz $n FAILED"; }; }
run E4_center --local_center
run E4_center_ll0.5 --local_center --local_loss 0.5
viz E4_center --local_center
viz E4_center_ll0.5 --local_center --local_loss 0.5
viz E4_ll0.5 --local_loss 0.5
echo "=== CENTER DONE at $(date)"; sleep 120; sudo shutdown -h now
