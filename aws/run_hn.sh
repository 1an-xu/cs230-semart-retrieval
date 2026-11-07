#!/bin/bash
# Twentieth AWS queue: HN-NCE (hard-negative-weighted InfoNCE, beta 0.5) on the raw-text protocol, E4_raw otherwise.
# Waits for run_raw.sh to finish, stops it before its shutdown, runs E4_raw_hn seed 0, then powers off.
# Usage (inside ~/sr): nohup bash aws/run_hn.sh > hn.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until grep -q "RAW QUEUE DONE" raw.log; do sleep 10; done
pkill -f "bash aws/run_raw.sh"; echo "raw queue stopped before its shutdown at $(date)"
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local"
[ -f out/ours/E4_raw_hn/seed0/DONE ] || { echo "=== E4_raw_hn"; python ours/train_ours.py $C --keep_names --hn_beta 0.5 --out out/ours/E4_raw_hn || echo "=== E4_raw_hn FAILED"; }
echo "=== HN QUEUE DONE at $(date)"; sleep 120; sudo shutdown -h now
