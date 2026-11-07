#!/bin/bash
# Twenty-fifth AWS queue, self-contained (replaces the chain run_title.sh -> run_title2.sh -> run_hn2.sh, which powered
# off early: run_title2.sh was still waiting for a GPU slot when run_title.sh shut the machine down). Finishes the
# description + title seeds and the HN-NCE seeds; two workers share the GPU; powers off when both are done.
# Usage (inside ~/sr): nohup bash aws/run_finish.sh > finish.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local"
JOBS="b3t:1 e4t:2 b3t:2 hn:1 hn:2"; rm -rf /tmp/finq; mkdir -p /tmp/finq
job() { local m=${1%:*} s=${1#*:}
  case $m in
    b3t) [ -f out/b3_raw_title/seed$s/DONE ] || python baselines/ft_retrieval.py --data data/semart336 --out out/b3_raw_title --seed $s --tok clip_tok --keep_names --add_title ;;
    e4t) [ -f out/ours/E4_raw_title/seed$s/DONE ] || python ours/train_ours.py $C --keep_names --add_title --out out/ours/E4_raw_title --seed $s ;;
    hn)  [ -f out/ours/E4_raw_hn/seed$s/DONE ] || python ours/train_ours.py $C --keep_names --hn_beta 0.5 --out out/ours/E4_raw_hn --seed $s ;;
  esac; }
worker() { for j in $JOBS; do mkdir /tmp/finq/${j/:/_} 2>/dev/null || continue
  echo "=== worker $1: $j start $(date)"; job $j > fin_${j/:/_}.log 2>&1 && echo "=== $j done $(date)" || echo "=== $j FAILED"; done; }
worker 1 & sleep 5; worker 2 &
wait
echo "=== FINISH QUEUE DONE at $(date)"; sleep 120; sudo shutdown -h now
