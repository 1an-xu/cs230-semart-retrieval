#!/bin/bash
# Replaces the chained text / tilepool / names queues with one queue in the requested order: after the running
# E4_split2 finishes, the raw-text runs first (E4_raw, B3_raw), then E4_aggT and E4_pool. Powers off when done.
# Usage (inside ~/sr): nohup bash aws/run_reorder.sh > reorder.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until ! pgrep -f "out/ours/E4_split2 " >/dev/null; do sleep 30; done; echo "E4_split2 finished at $(date)"
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local"; O=out/ours
run() { n=$1; shift; [ -f $O/$n/seed0/DONE ] && return; echo "=== $n $*"; python ours/train_ours.py $C --out $O/$n "$@" || echo "=== $n FAILED"; }
run E4_raw --keep_names
[ -f out/b3_raw/seed0/DONE ] || { echo "=== B3_raw"; python baselines/ft_retrieval.py --data data/semart336 --out out/b3_raw --seed 0 --tok clip_tok --keep_names || echo "=== B3_raw FAILED"; }
run E4_aggT --agg_layers 2
python ours/train_ours.py $C --tile_arch pool --limit 300 --epochs 1 --out /tmp/sm_pool 2>&1 | grep -E "^epoch|Error" | head -2
[ -f /tmp/sm_pool/seed0/DONE ] && run E4_pool --tile_arch pool || echo "=== pool smoke FAILED"
echo "=== REORDER DONE at $(date)"; sleep 120; sudo shutdown -h now
