#!/bin/bash
# Fourth AWS queue (progress report "remaining"): learning curve, E4 and B3 on the same 25% / 50% training subsets
# (seed 0), then seeds 1-2 for the ablation rows E1, E3 and E4 - matching (E4_nolocal). Powers off when done.
# Usage (inside ~/sr): nohup bash aws/run_lc.sh > lc.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
C="--data data/SemArt --feats out/feats --tok clip_tok"; O=out/ours
run() { n=$1; s=$2; shift 2; [ -f $O/$n/seed$s/DONE ] && return; echo "=== $n seed$s $*"; python ours/train_ours.py $C --out $O/$n --seed $s "$@" || echo "=== $n seed$s FAILED"; }
for f in 0.25 0.5; do
  run E4_f$f 0 --text sent --image tiles --local --frac $f
  [ -f out/b3_f$f/seed0/DONE ] || { echo "=== B3 frac $f"; python baselines/ft_retrieval.py --data data/semart336 --out out/b3_f$f --seed 0 --frac $f --tok clip_tok || echo "=== B3 frac $f FAILED"; }
done
for s in 1 2; do
  run E1 $s --text sent --image global
  run E3 $s --text trunc --image tiles
  run E4_nolocal $s --text sent --image tiles
done
echo "=== LC DONE at $(date)"; sleep 120; sudo shutdown -h now
