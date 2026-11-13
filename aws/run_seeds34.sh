#!/bin/bash
# Seeds 3-4 for the final-model comparison (paired bootstrap needs both arms): first the final model with the
# matching-head loss (E4_imglora_hn_raw_lllw), then the model without it (E4_imglora_hn_raw), one at a time (image
# LoRA runs alone). After the last run, waits up to 20 min for results to be fetched (file FETCHED), then powers off.
# Usage (inside ~/sr): nohup bash aws/run_seeds34.sh > seeds34.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local --keep_names --hn_beta 0.5 --img_lora --images data/semart336/Images"
for s in 3 4; do [ -f out/ours/E4_imglora_hn_raw_lllw/seed$s/DONE ] || python ours/train_ours.py $C --local_loss 0.5 --local_weighted --out out/ours/E4_imglora_hn_raw_lllw --seed $s > s34_lllw_$s.log 2>&1
  echo "=== E4_imglora_hn_raw_lllw seed $s finished $(date)"; done
[ -f CANCEL_CONTROL ] && echo "=== control seeds cancelled $(date)" || for s in 3 4; do [ -f out/ours/E4_imglora_hn_raw/seed$s/DONE ] || python ours/train_ours.py $C --out out/ours/E4_imglora_hn_raw --seed $s > s34_ctrl_$s.log 2>&1
  echo "=== E4_imglora_hn_raw seed $s finished $(date)"; done
echo "=== SEEDS34 DONE at $(date)"
for k in $(seq 1 60); do [ -f FETCHED ] && break; sleep 20; done
sleep 30; sudo shutdown -h now
