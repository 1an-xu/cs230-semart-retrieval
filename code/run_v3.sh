#!/bin/bash
# Sixth AWS queue, chained after run_v2.sh on the same boot: make the sentence-tile head earn its place.
# Waits for "V2 DONE", stops run_v2.sh before its own shutdown, runs the three variants, then powers off.
# Usage (inside ~/sr): nohup bash code/run_v3.sh > v3.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until grep -q "V2 DONE" v2.log; do sleep 30; done; pkill -f "code/run_v2.sh"; echo "v2 stopped before its shutdown at $(date)"
C="--data data/SemArt --feats out/feats --tok clip_tok"; O=out/ours; E4="--text sent --image tiles --local"
run() { n=$1; shift; [ -f $O/$n/seed0/DONE ] && return; echo "=== $n $*"; python code/train_ours.py $C --out $O/$n $E4 "$@" || echo "=== $n FAILED"; }
run E4_ll0.5 --local_loss 0.5
run E4_lw --local_weighted
run E4_ll0.5_lw --local_loss 0.5 --local_weighted
echo "=== V3 DONE at $(date)"; sleep 120; sudo shutdown -h now
