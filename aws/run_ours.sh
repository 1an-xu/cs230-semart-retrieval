#!/bin/bash
# AWS queue for our model (proposal "Experiments and ablations"), one GPU, runs in order; a run with DONE is skipped.
# 1) tile cache  2) E0 (B3 recipe with the image tower frozen: the reference every E-row adds one part to)
# 3) E1-E4, Full  4) B3 seeds 1-2. Epsilon and alpha sweeps come after these results are read.
# Usage (on the instance, inside ~/sr): nohup bash aws/run_ours.sh > ours.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
D=data/SemArt; F=out/feats; O=out/ours; C="--data $D --feats $F --tok clip_tok"
[ -f $F/DONE ] || python ours/cache_tiles.py --data $D --out $F || exit 1
run() { n=$1; shift; [ -f $O/$n/seed0/DONE ] && return; echo "=== $n $*"; python ours/train_ours.py $C --out $O/$n "$@" || echo "=== $n FAILED"; }
run E0 --text trunc --image global
run E1 --text sent --image global
run E2 --text trunc --image global --eps 0.1
run E3 --text trunc --image tiles
run E4 --text sent --image tiles --local
run Full --text sent --image tiles --local --eps 0.1
for s in 1 2; do [ -f out/b3/seed$s/DONE ] || python baselines/ft_retrieval.py --data data/semart336 --out out/b3 --seed $s --tok clip_tok || echo "=== b3 seed$s FAILED"; done
echo "=== ALL DONE"
