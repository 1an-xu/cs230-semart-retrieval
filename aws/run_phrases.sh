#!/bin/bash
# Seventeenth AWS queue, replacing run_reorder.sh: phrase-level sentence-tile matching with detected regions first
# (E4-det + --phrases), its phrase-view statistics, then the deferred runs (B3_raw, E4_pool). E4_raw, already
# training when this starts, is left running. Powers off when done.
# Usage (inside ~/sr): nohup bash aws/run_phrases.sh > phrases.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until ! pgrep -f "out/ours/E4_aggT " >/dev/null; do sleep 30; done; echo "E4_aggT finished at $(date)"
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local"; O=out/ours; R="--regions out/regions --phrases"
python ours/train_ours.py $C $R --limit 300 --epochs 1 --out /tmp/sm_phr 2>&1 | grep -E "^epoch|Error|Traceback" | head -3
if [ -f /tmp/sm_phr/seed0/DONE ]; then
  [ -f $O/E4_det_phr/seed0/DONE ] || { echo "=== E4_det_phr"; python ours/train_ours.py $C $R --out $O/E4_det_phr || echo "=== E4_det_phr FAILED"; }
  [ -f $O/E4_det_phr/seed0/DONE ] && { python ours/train_ours.py $C $R --out out/viz_E4_det_phr --viz $O/E4_det_phr/seed0/best.pt --viz_q all || echo "=== viz phr FAILED"; }
else echo "=== phrase smoke FAILED"; fi
until ! pgrep -f "out/ours/E4_raw " >/dev/null; do sleep 30; done; echo "E4_raw finished at $(date)"
[ -f out/b3_raw/seed0/DONE ] || { echo "=== B3_raw"; python baselines/ft_retrieval.py --data data/semart336 --out out/b3_raw --seed 0 --tok clip_tok --keep_names || echo "=== B3_raw FAILED"; }
python ours/train_ours.py $C --tile_arch pool --limit 300 --epochs 1 --out /tmp/sm_pool 2>&1 | grep -E "^epoch|Error" | head -2
[ -f /tmp/sm_pool/seed0/DONE ] && { [ -f $O/E4_pool/seed0/DONE ] || { echo "=== E4_pool"; python ours/train_ours.py $C --out $O/E4_pool --tile_arch pool || echo "=== E4_pool FAILED"; }; } || echo "=== pool smoke FAILED"
echo "=== PHRASES QUEUE DONE at $(date)"; sleep 120; sudo shutdown -h now
