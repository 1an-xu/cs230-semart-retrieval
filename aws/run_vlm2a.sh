#!/bin/bash
# Direction B, stage 2a: VLM descriptions of the 19,244 training paintings, then Qwen3-Embedding vectors of all
# descriptions and queries (out/cap_emb). Does not power off: stage 2b (training) is started next on the same instance.
# Usage (inside ~/sr): nohup bash aws/run_vlm2a.sh > vlm2a.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
python tools/vlm_caption.py data/SemArt/semart_train.csv data/SemArt/Images rewrites/vlm_train.json > vlm_train.log 2>&1
python -c "import json; assert len(json.load(open('rewrites/vlm_train.json'))) == 19244" || { echo "=== VLM train FAILED $(date)"; exit 1; }
echo "=== VLM train done $(date)"
python tools/qwen3_embed.py data/SemArt rewrites out/cap_emb > qwen3_embed.log 2>&1 && echo "=== EMBED done $(date)" || echo "=== EMBED FAILED $(date)"
echo "=== VLM2A DONE at $(date)"
