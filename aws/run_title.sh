#!/bin/bash
# Twenty-second AWS queue: description + painting title as the text (--add_title), as the SemArt paper's text input,
# on the raw-text protocol: E4_raw_title and B3_raw_title, seed 0, side by side. Waits for run_vb.sh to finish, stops
# it before its shutdown, powers off when both runs are done.
# Usage (inside ~/sr): nohup bash aws/run_title.sh > title.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until grep -q "VB QUEUE DONE" vb.log 2>/dev/null; do sleep 10; done
pkill -f "bash aws/run_vb.sh"; echo "vb queue stopped before its shutdown at $(date)"
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local"
python ours/train_ours.py $C --keep_names --add_title --limit 300 --epochs 1 --out /tmp/sm_title 2>&1 | grep -E "^epoch|Error|Traceback" | head -3
python baselines/ft_retrieval.py --data data/semart336 --out /tmp/sm_b3title --tok clip_tok --keep_names --add_title --limit 300 --epochs 1 2>&1 | grep -E "^epoch|Error|Traceback" | head -3
( [ -f /tmp/sm_title/seed0/DONE ] && { [ -f out/ours/E4_raw_title/seed0/DONE ] || { echo "=== E4_raw_title"; python ours/train_ours.py $C --keep_names --add_title --out out/ours/E4_raw_title > raw_e4_title.log 2>&1 || echo "=== E4_raw_title FAILED"; }; } || echo "=== E4 title smoke FAILED" ) &
( [ -f /tmp/sm_b3title/seed0/DONE ] && { [ -f out/b3_raw_title/seed0/DONE ] || { echo "=== B3_raw_title"; python baselines/ft_retrieval.py --data data/semart336 --out out/b3_raw_title --seed 0 --tok clip_tok --keep_names --add_title > raw_b3_title.log 2>&1 || echo "=== B3_raw_title FAILED"; }; } || echo "=== B3 title smoke FAILED" ) &
wait
echo "=== TITLE QUEUE DONE at $(date)"; sleep 120; sudo shutdown -h now
