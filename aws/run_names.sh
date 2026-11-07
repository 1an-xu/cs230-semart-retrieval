#!/bin/bash
# Sixteenth AWS queue, chained after run_tilepool.sh: the raw-text protocol of prior SemArt work. B3 and E4 trained
# and epoch-selected on raw text (artist names kept); test reports both masked and raw text. Powers off when done.
# Usage (inside ~/sr): nohup bash aws/run_names.sh > names.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until grep -q "TILEPOOL DONE" tilepool.log 2>/dev/null; do sleep 60; done
pkill -f "^bash aws/run_tilepool.sh"; echo "tilepool queue stopped before its shutdown at $(date)"
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local"
[ -f out/ours/E4_raw/seed0/DONE ] || { echo "=== E4_raw"; python ours/train_ours.py $C --out out/ours/E4_raw --keep_names || echo "=== E4_raw FAILED"; }
[ -f out/b3_raw/seed0/DONE ] || { echo "=== B3_raw"; python baselines/ft_retrieval.py --data data/semart336 --out out/b3_raw --seed 0 --tok clip_tok --keep_names || echo "=== B3_raw FAILED"; }
echo "=== NAMES DONE at $(date)"; sleep 120; sudo shutdown -h now
