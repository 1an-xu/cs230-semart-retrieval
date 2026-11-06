#!/bin/bash
# Second AWS queue, run beside run_ours.sh on the same GPU (features already cached). E2 showed eps 0.1 leaves only 60%
# of the target on the true pair at batch 128, so: eps sweep on the E1 setup (sentence aggregator, global view), one
# author-only variant, and E4 without the sentence-tile head (is the gain from tiles or from local matching?).
# Usage (inside ~/sr): nohup bash code/run_sweep.sh > sweep.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
C="--data data/SemArt --feats out/feats --tok clip_tok"; O=out/ours
run() { n=$1; shift; [ -f $O/$n/seed0/DONE ] && return; echo "=== $n $*"; python code/train_ours.py $C --out $O/$n "$@" || echo "=== $n FAILED"; }
run E1_eps0.01 --text sent --image global --eps 0.01
run E1_eps0.02 --text sent --image global --eps 0.02
run E1_eps0.05 --text sent --image global --eps 0.05
run E1_author0.05 --text sent --image global --eps 0.05 --alpha author=1
run E4_nolocal --text sent --image tiles
echo "=== SWEEP DONE"
