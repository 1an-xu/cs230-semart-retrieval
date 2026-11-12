#!/bin/bash
# LLM rewrite as an extra first sentence (--add_rewrite), train + val + test: E4 + HN-NCE, names kept, seeds 0-1 side
# by side. Generates the missing val rewrites first (Qwen2.5-7B-Instruct, text only). Control: out/ours/E4_raw_hn.
# Powers off when done or after a failed step. Usage (inside ~/sr): nohup bash aws/run_rwinput.sh > rwinput.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
off() { echo "=== RWINPUT $1 at $(date)"; sleep 120; sudo shutdown -h now; exit; }
[ -f rewrites/rewrite_val_7b.json ] || python tools/rewrite_gpu.py data/SemArt/semart_val.csv rewrites/rewrite_val_7b.json 1069 Qwen/Qwen2.5-7B-Instruct 16 > rw7b_val.log 2>&1
python -c "import json; assert len(json.load(open('rewrites/rewrite_val_7b.json'))) == 1069" || off "FAILED (val rewrites)"
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local --keep_names --hn_beta 0.5"
R="--add_rewrite rewrites/rewrite_{split}_7b.json"
rm -rf /tmp/sm_rw; python ours/train_ours.py $C $R --limit 300 --epochs 1 --out /tmp/sm_rw > rwinput_smoke.log 2>&1
[ -f /tmp/sm_rw/seed0/DONE ] || off "FAILED (smoke)"
for s in 0 1; do ( [ -f out/ours/E4_raw_hn_rw/seed$s/DONE ] || python ours/train_ours.py $C $R --out out/ours/E4_raw_hn_rw --seed $s > rwinput_$s.log 2>&1
  echo "=== E4_raw_hn_rw seed $s finished $(date)" ) & done; wait
off DONE
