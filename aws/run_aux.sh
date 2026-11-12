#!/bin/bash
# Feasibility run for LLM-rewrite distillation (--aux_text): E4 + HN-NCE, names kept, seeds 0-1 side by side, weight 1.
# Rewrites: Qwen2.5-7B-Instruct, text only (rewrites/rewrite_train_7b.json). Control: out/ours/E4_raw_hn (3 seeds).
# Powers off when done. Usage (inside ~/sr): nohup bash aws/run_aux.sh > aux.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local --keep_names --hn_beta 0.5"
A="--aux_text rewrites/rewrite_train_7b.json --aux_w 1"
rm -rf /tmp/sm_aux; python ours/train_ours.py $C $A --limit 300 --epochs 1 --out /tmp/sm_aux > aux_smoke.log 2>&1
[ -f /tmp/sm_aux/seed0/DONE ] || { echo "=== AUX smoke FAILED $(date)"; sleep 120; sudo shutdown -h now; exit; }
for s in 0 1; do ( [ -f out/ours/E4_raw_hn_aux/seed$s/DONE ] || python ours/train_ours.py $C $A --out out/ours/E4_raw_hn_aux --seed $s > aux_$s.log 2>&1
  echo "=== E4_raw_hn_aux seed $s finished $(date)" ) & done; wait
echo "=== AUX QUEUE DONE at $(date)"; sleep 120; sudo shutdown -h now
