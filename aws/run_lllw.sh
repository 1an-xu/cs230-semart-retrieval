#!/bin/bash
# Main-protocol check of the local-loss + weighted-matching result (names masked, seed 0: 43.9 / 41.3 vs 42.7 / 38.7):
# E4 + HN-NCE + --local_loss 0.5 --local_weighted, names kept, seeds 0-2 (control: out/ours/E4_raw_hn).
# Waits for run_rwb3.sh, stops it before its shutdown, resets the safety shutdown, powers off when done.
# Usage (inside ~/sr): nohup bash aws/run_lllw.sh > lllw.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until grep -q "=== RWB3" rwb3.log 2>/dev/null; do sleep 20; done
pkill -f "^bash aws/run_rwb3.sh"; echo "run_rwb3.sh stopped before its shutdown at $(date)"
sudo shutdown -c 2>/dev/null; sudo shutdown -h +300 >/dev/null 2>&1
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local --keep_names --hn_beta 0.5 --local_loss 0.5 --local_weighted"
run() { [ -f out/ours/E4_raw_hn_lllw/seed$1/DONE ] || python ours/train_ours.py $C --out out/ours/E4_raw_hn_lllw --seed $1 > lllw_$1.log 2>&1
  echo "=== E4_raw_hn_lllw seed $1 finished $(date)"; }
run 0 & run 1 & wait
run 2
echo "=== LLLW QUEUE DONE at $(date)"; sleep 120; sudo shutdown -h now
