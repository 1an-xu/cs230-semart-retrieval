#!/bin/bash
# Third queue, starts when run_sweep.sh has finished. Author-only soft targets at eps 0.05 left 98.6% of the target on
# the true pair (same-artist pairs are rare in a batch of 128), so retry at eps 0.5; and E4 with 25 epochs, since Full
# was still improving at epoch 14 and its sentence-tile weight kept rising.
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until grep -q "SWEEP DONE" sweep.log; do sleep 60; done
C="--data data/SemArt --feats out/feats --tok clip_tok"; O=out/ours
run() { n=$1; shift; [ -f $O/$n/seed0/DONE ] && return; echo "=== $n $*"; python ours/train_ours.py $C --out $O/$n "$@" || echo "=== $n FAILED"; }
run E1_author0.5 --text sent --image global --eps 0.5 --alpha author=1
run E4_ep25 --text sent --image tiles --local --epochs 25 --patience 5
echo "=== SWEEP2 DONE"
