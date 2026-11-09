#!/bin/bash
# Fifteenth AWS queue, chained after run_text.sh: the tile-side architecture ablation. E4 with attention pooling over
# the 21 views (TilePool, as the aggregator does over sentences) in place of the tile Transformer. Powers off.
# Usage (inside ~/sr): nohup bash aws/run_tilepool.sh > tilepool.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until grep -q "TEXT DONE" text.log 2>/dev/null; do sleep 60; done
pkill -f "^bash aws/run_text.sh"; echo "text queue stopped before its shutdown at $(date)"
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local"; O=out/ours
python ours/train_ours.py $C --tile_arch pool --limit 300 --epochs 1 --out /tmp/sm_pool 2>&1 | grep -E "^epoch|trainable|Error" | head -3
[ -f /tmp/sm_pool/seed0/DONE ] || { echo "=== smoke FAILED"; sleep 120; sudo shutdown -h now; }
[ -f $O/E4_pool/seed0/DONE ] || { echo "=== E4_pool"; python ours/train_ours.py $C --out $O/E4_pool --tile_arch pool || echo "=== E4_pool FAILED"; }
echo "=== TILEPOOL DONE at $(date)"; sleep 120; sudo shutdown -h now
