#!/bin/bash
# Detail lists (Qwen2.5-7B-Instruct, text only) for the SemArt test descriptions, for a frozen-CLIP late-fusion check.
# Waits for run_mine.sh, stops it before its shutdown, powers off when done.
# Usage (inside ~/sr): nohup bash aws/run_details.sh > details.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until grep -qE "MINE QUEUE DONE|MINE smoke FAILED" mine.log 2>/dev/null; do sleep 20; done
pkill -f "^bash aws/run_mine.sh"; echo "run_mine.sh stopped before its shutdown at $(date)"
python tools/details_gpu.py data/SemArt/semart_test.csv rewrites/details_test_7b.json 1069 Qwen/Qwen2.5-7B-Instruct 16 > details_gen.log 2>&1
echo "=== DETAILS DONE at $(date)"; sleep 120; sudo shutdown -h now
