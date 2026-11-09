#!/bin/bash
# Nineteenth AWS queue, plan A: the main table on the raw-text protocol (artist names kept), 3 seeds. Adds seeds 1-2
# of B3_raw and E4_raw (seed 0 done). Two workers share the GPU: worker 1 starts now (E4_pool is still training),
# worker 2 once E4_pool ends. Stops run_phrases.sh before its shutdown; powers off when both workers finish.
# Usage (inside ~/sr): nohup bash aws/run_raw.sh > raw.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local"
JOBS="b3:1 e4:1 e4:2 b3:2"; mkdir -p /tmp/rawq
job() { local m=${1%:*} s=${1#*:}
  if [ $m = b3 ]; then [ -f out/b3_raw/seed$s/DONE ] || python baselines/ft_retrieval.py --data data/semart336 --out out/b3_raw --seed $s --tok clip_tok --keep_names
  else [ -f out/ours/E4_raw/seed$s/DONE ] || python ours/train_ours.py $C --out out/ours/E4_raw --keep_names --seed $s; fi; }
worker() { for j in $JOBS; do mkdir /tmp/rawq/${j/:/_} 2>/dev/null || continue
  echo "=== worker $1: $j start $(date)"; job $j > raw_${j/:/_}.log 2>&1 && echo "=== $j done $(date)" || echo "=== $j FAILED"; done; }
worker 1 & W1=$!
until grep -q "PHRASES QUEUE DONE" phrases.log; do sleep 10; done
pkill -f "bash aws/run_phrases.sh"; echo "phrases queue stopped before its shutdown at $(date)"
worker 2 & W2=$!
wait $W1 $W2
echo "=== RAW QUEUE DONE at $(date)"; sleep 120; sudo shutdown -h now
