#!/bin/bash
# Twenty-fourth AWS queue: seeds 1-2 of E4_raw_hn (HN-NCE beta 0.5, raw text), since seed 0 beat E4_raw's 3-seed mean
# by more than one std (t2i R@1 49.1 vs 47.2 +- 0.4). Waits for run_title2.sh, stops it before its shutdown, runs both
# seeds side by side, powers off.
# Usage (inside ~/sr): nohup bash aws/run_hn2.sh > hn2.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until grep -q "TITLE2 QUEUE DONE" title2.log 2>/dev/null; do sleep 10; done
pkill -f "bash aws/run_title2.sh"; echo "title2 queue stopped before its shutdown at $(date)"
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local"
for s in 1 2; do
  ( [ -f out/ours/E4_raw_hn/seed$s/DONE ] || python ours/train_ours.py $C --keep_names --hn_beta 0.5 --out out/ours/E4_raw_hn --seed $s > hn2_$s.log 2>&1
    echo "=== E4_raw_hn seed $s finished $(date)" ) &
done
wait
echo "=== HN2 QUEUE DONE at $(date)"; sleep 120; sudo shutdown -h now
