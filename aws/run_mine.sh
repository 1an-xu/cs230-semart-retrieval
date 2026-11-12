#!/bin/bash
# Model-mined hard negatives (--mine 8, groups of 4): E4 + HN-NCE, names kept, seeds 0-1 side by side
# (control: out/ours/E4_raw_hn). Waits for run_lllw.sh, stops it before its shutdown, powers off when done.
# Usage (inside ~/sr): nohup bash aws/run_mine.sh > mine.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until grep -q "LLLW QUEUE DONE" lllw.log 2>/dev/null; do sleep 20; done
pkill -f "^bash aws/run_lllw.sh"; echo "run_lllw.sh stopped before its shutdown at $(date)"
sudo shutdown -c 2>/dev/null; sudo shutdown -h +180 >/dev/null 2>&1
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local --keep_names --hn_beta 0.5 --mine 8 --hard_chunk 4"
rm -rf /tmp/sm_mine; python ours/train_ours.py $C --limit 300 --epochs 1 --out /tmp/sm_mine > mine_smoke.log 2>&1
[ -f /tmp/sm_mine/seed0/DONE ] || { echo "=== MINE smoke FAILED $(date)"; sleep 120; sudo shutdown -h now; exit; }
for s in 0 1; do ( [ -f out/ours/E4_raw_hn_mine/seed$s/DONE ] || python ours/train_ours.py $C --out out/ours/E4_raw_hn_mine --seed $s > mine_$s.log 2>&1
  echo "=== E4_raw_hn_mine seed $s finished $(date)" ) & done; wait
echo "=== MINE QUEUE DONE at $(date)"; sleep 120; sudo shutdown -h now
