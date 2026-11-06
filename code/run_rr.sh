#!/bin/bash
# Eighth AWS queue: two-stage re-ranking on top of E4 (seeds 0-2, so the gain is paired with each stage-1 seed).
# Per seed: dump stage-1 features and candidate lists (train_ours.py --dump), train the re-ranker (rerank.py). Powers off.
# Usage (inside ~/sr): nohup bash code/run_rr.sh > rr.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local"
for s in 0 1 2; do
  [ -f out/rr/E4_s$s/stage1.pt ] || { echo "=== dump E4 seed$s"; python code/train_ours.py $C --out out/rr/E4_s$s --dump out/ours/E4/seed$s/best.pt || echo "=== dump seed$s FAILED"; }
  [ -f out/rr/E4_s$s/rerank/seed0/DONE ] || { echo "=== rerank E4 seed$s"; python code/rerank.py --stage1 out/rr/E4_s$s/stage1.pt --out out/rr/E4_s$s/rerank || echo "=== rerank seed$s FAILED"; }
done
echo "=== RR DONE at $(date)"; sleep 120; sudo shutdown -h now
