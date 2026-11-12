#!/bin/bash
# Overnight queue: (1) mined hard negatives, revised: half of each epoch in mined groups, neighbours sampled from the
# top 8, stricter false-negative filter; E4 + HN-NCE, seeds 0-1 side by side. (2) The final model (E4 + image LoRA +
# HN-NCE) with --local_loss 0.5 --local_weighted, seeds 0-2 one at a time (image LoRA runs alone). Control for (2):
# out/ours/E4_imglora_hn_raw. After the last run, waits up to 20 min for results to be fetched (file FETCHED), then
# powers off. Usage (inside ~/sr): nohup bash aws/run_night.sh > night.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local --keep_names --hn_beta 0.5"
M="--mine 8 --hard_chunk 4 --mine_frac 0.5 --mine_sample --mine_strict"
L="--img_lora --images data/semart336/Images --local_loss 0.5 --local_weighted"
rm -rf /tmp/sm_m2; python ours/train_ours.py $C $M --limit 300 --epochs 1 --out /tmp/sm_m2 > night_smoke.log 2>&1
if [ -f /tmp/sm_m2/seed0/DONE ]; then
  for s in 0 1; do ( [ -f out/ours/E4_raw_hn_mine2/seed$s/DONE ] || python ours/train_ours.py $C $M --out out/ours/E4_raw_hn_mine2 --seed $s > mine2_$s.log 2>&1
    echo "=== E4_raw_hn_mine2 seed $s finished $(date)" ) & done; wait
else echo "=== mine2 smoke FAILED $(date)"; fi
for s in 0 1 2; do [ -f out/ours/E4_imglora_hn_raw_lllw/seed$s/DONE ] || python ours/train_ours.py $C $L --out out/ours/E4_imglora_hn_raw_lllw --seed $s > final_lllw_$s.log 2>&1
  echo "=== E4_imglora_hn_raw_lllw seed $s finished $(date)"; done
echo "=== NIGHT QUEUE DONE at $(date)"
for k in $(seq 1 60); do [ -f FETCHED ] && break; sleep 20; done
sleep 30; sudo shutdown -h now
