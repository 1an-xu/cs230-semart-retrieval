#!/bin/bash
# Twenty-sixth AWS queue: the module ablation on the description + title protocol (raw text, --add_title), seed 0:
# E0 (truncated, global view), E1 (aggregator, global), E3 (truncated, tiles), E4 without the matching head.
# A watcher stops run_finish.sh's shutdown as soon as that queue is done (checked every 5 s, inside its 120 s sleep).
# Never more than two runs on the GPU: worker 1 starts when B3_raw_title seed 2 is done, worker 2 once run_finish.sh is
# done. Powers off when both finish.
# Usage (inside ~/sr): nohup bash aws/run_ablt.sh > ablt.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
( until grep -q "FINISH QUEUE DONE" finish.log; do sleep 5; done
  pkill -f "^bash aws/run_finish.sh"; echo "finish queue stopped before its shutdown at $(date)" ) &
W=$!
B="--data data/SemArt --feats out/feats --tok clip_tok --keep_names --add_title"
JOBS="E1 E3 E0 E4_nolocal"; rm -rf /tmp/abq; mkdir -p /tmp/abq
job() { case $1 in
  E0) a="--text trunc --image global" ;; E1) a="--text sent --image global" ;;
  E3) a="--text trunc --image tiles" ;; E4_nolocal) a="--text sent --image tiles" ;; esac
  [ -f out/ours/${1}_raw_title/seed0/DONE ] || python ours/train_ours.py $B $a --out out/ours/${1}_raw_title; }
worker() { for j in $JOBS; do mkdir /tmp/abq/$j 2>/dev/null || continue
  echo "=== worker $1: $j start $(date)"; job $j > ablt_$j.log 2>&1 && echo "=== $j done $(date)" || echo "=== $j FAILED"; done; }
( until grep -qE "b3t:2 (done|FAILED)|FINISH QUEUE DONE" finish.log; do sleep 10; done; worker 1 ) & P1=$!
wait $W
worker 2 & P2=$!
wait $P1 $P2
echo "=== ABLT QUEUE DONE at $(date)"; sleep 120; sudo shutdown -h now
