#!/bin/bash
# Eleventh AWS queue: detected regions for the region-based tile branch. (1) Grounding DINO boxes for every SemArt
# painting (ours/detect_regions.py, the v2 prompt checked on 40 test paintings), (2) frozen CLIP features of the
# boxes (ours/cache_regions.py). Training runs are added once the model supports regions.
# Usage (inside ~/sr): nohup bash aws/run_regions.sh > regions.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
P="person . face . hand . animal . building . tree . landscape . fruit . flower . book . vessel . cloth . furniture . boat . weapon ."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python ours/detect_regions.py --data data/SemArt --out out/regions --bs 2 --box_thr 0.25 --text_thr 0.2 --prompt "$P" || { echo "=== detect FAILED"; exit 1; }
python ours/cache_regions.py --data data/SemArt --regions out/regions --out out/regions || { echo "=== cache FAILED"; exit 1; }
echo "=== REGIONS DONE at $(date)"
