#!/bin/bash
# Confirmation runs for the rewrite-as-first-sentence result: E4 + HN-NCE seed 2 (seeds 0-1 in out/ours/E4_raw_hn_rw)
# and the fairness control B3 (CLIP + LoRA) given the same 7B rewrites, seed 0 (control: out/b3_raw, 3 seeds).
# The two run side by side. Powers off when done or after a failed check.
# Usage (inside ~/sr): nohup bash aws/run_rwb3.sh > rwb3.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
off() { echo "=== RWB3 $1 at $(date)"; sleep 120; sudo shutdown -h now; exit; }
python -c "
import pandas as pd
for s in ['train', 'val', 'test']:
    a = pd.read_csv(f'data/SemArt/semart_{s}.csv', sep='\t', encoding='latin1').IMAGE_FILE.tolist()
    b = pd.read_csv(f'data/semart336/semart_{s}.csv', sep='\t', encoding='latin1').IMAGE_FILE.tolist()
    assert a == b, s
print('row order matches')" || off "FAILED (row order)"
R="--add_rewrite rewrites/rewrite_{split}_7b.json"
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local --keep_names --hn_beta 0.5"
rm -rf /tmp/sm_b3rw; python baselines/ft_retrieval.py --data data/semart336 --out /tmp/sm_b3rw --seed 0 --tok clip_tok --keep_names $R --limit 200 --epochs 1 > rwb3_smoke.log 2>&1
[ -f /tmp/sm_b3rw/seed0/DONE ] || off "FAILED (B3 smoke)"
( [ -f out/ours/E4_raw_hn_rw/seed2/DONE ] || python ours/train_ours.py $C $R --out out/ours/E4_raw_hn_rw --seed 2 > rwinput_2.log 2>&1
  echo "=== E4_raw_hn_rw seed 2 finished $(date)" ) &
( [ -f out/b3_raw_rw/seed0/DONE ] || python baselines/ft_retrieval.py --data data/semart336 --out out/b3_raw_rw --seed 0 --tok clip_tok --keep_names $R > rwb3_0.log 2>&1
  echo "=== B3_raw_rw seed 0 finished $(date)" ) &
wait
off DONE
