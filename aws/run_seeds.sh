#!/bin/bash
# E4 (our best configuration) seeds 1-2, beside B3 seed 2: run-to-run spread of our model for the B3 comparison.
set -u; source /opt/pytorch/bin/activate; cd ~/sr
C="--data data/SemArt --feats out/feats --tok clip_tok"
for s in 1 2; do [ -f out/ours/E4/seed$s/DONE ] || { echo "=== E4 seed$s"; python ours/train_ours.py $C --out out/ours/E4 --text sent --image tiles --local --seed $s || echo "=== E4 seed$s FAILED"; }; done
echo "=== SEEDS DONE"
