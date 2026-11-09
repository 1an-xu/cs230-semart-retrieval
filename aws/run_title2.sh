#!/bin/bash
# Twenty-third AWS queue: seeds 1-2 of E4_raw_title and B3_raw_title, so the description + title protocol has 3 seeds.
# Starts once run_title.sh's seed-0 runs are under way; a job starts whenever fewer than 2 runs are on the GPU.
# Stops run_title.sh before its shutdown; powers off when everything is done.
# Usage (inside ~/sr): nohup bash aws/run_title2.sh > title2.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until grep -q "vb queue stopped" title.log 2>/dev/null; do sleep 10; done
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local"
nrun() { pgrep -af "python (ours/train_ours.py|baselines/ft_retrieval.py)" | cut -d" " -f2- | sort -u | wc -l; }  # runs, not DataLoader workers
job() { local m=${1%:*} s=${1#*:}
  if [ $m = b3 ]; then [ -f out/b3_raw_title/seed$s/DONE ] || python baselines/ft_retrieval.py --data data/semart336 --out out/b3_raw_title --seed $s --tok clip_tok --keep_names --add_title
  else [ -f out/ours/E4_raw_title/seed$s/DONE ] || python ours/train_ours.py $C --keep_names --add_title --out out/ours/E4_raw_title --seed $s; fi; }
P=()
for j in e4:1 b3:1 e4:2 b3:2; do
  until [ "$(nrun)" -lt 2 ]; do sleep 20; done
  echo "=== $j start $(date)"; ( job $j > title2_${j/:/_}.log 2>&1 && echo "=== $j done $(date)" || echo "=== $j FAILED" ) & P+=($!)
  sleep 90  # let the new run appear before counting again
done
until grep -q "TITLE QUEUE DONE" title.log; do sleep 10; done
pkill -f "bash aws/run_title.sh"; echo "title queue stopped before its shutdown at $(date)"
wait "${P[@]}"
echo "=== TITLE2 QUEUE DONE at $(date)"; sleep 120; sudo shutdown -h now
