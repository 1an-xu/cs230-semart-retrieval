#!/bin/bash
# Qwen2.5-7B-Instruct rewrites of the SemArt train and test descriptions (text only, no image), then run_aux.sh.
set -u; source /opt/pytorch/bin/activate; cd ~/sr
python tools/rewrite_gpu.py data/SemArt/semart_train.csv rewrites/rewrite_train_7b.json 19244 Qwen/Qwen2.5-7B-Instruct 16 > rw7b_train.log 2>&1
python tools/rewrite_gpu.py data/SemArt/semart_test.csv rewrites/rewrite_test_7b.json 1069 Qwen/Qwen2.5-7B-Instruct 16 > rw7b_test.log 2>&1
python -c "import json; r=json.load(open(\"rewrites/rewrite_train_7b.json\")); assert len(r)==19244, len(r)" || { echo "=== RW7B FAILED $(date)"; sleep 120; sudo shutdown -h now; exit; }
echo "=== RW7B DONE $(date)"
bash aws/run_aux.sh > aux.log 2>&1
