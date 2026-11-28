#!/bin/bash
# Direction B, stage 1: Qwen2.5-VL-7B descriptions of the val and test paintings, and val/test score matrices of the
# final model + matching-head loss (seeds 0-2) for a late-fusion check on validation. After the last step, waits up to
# 20 min for results to be fetched (file FETCHED), then powers off.
# Usage (inside ~/sr): nohup bash aws/run_vlm1.sh > vlm1.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local --keep_names --hn_beta 0.5 --img_lora --images data/semart336/Images --local_loss 0.5 --local_weighted"
python tools/vlm_caption.py data/SemArt/semart_val.csv data/SemArt/Images rewrites/vlm_smoke.json 16 > vlm_smoke.log 2>&1 || echo "=== VLM smoke FAILED $(date)"
echo "=== VLM smoke done $(date)"
for s in 0 1 2; do python ours/train_ours.py $C --eval_text empty.json --eval_ckpt out/ours/E4_imglora_hn_raw_lllw/seed$s/best.pt --out out/evaltext/final_lllw --seed $s > evs_$s.log 2>&1; echo "=== scores seed $s $(date)"; done
for sp in val test; do python tools/vlm_caption.py data/SemArt/semart_$sp.csv data/SemArt/Images rewrites/vlm_$sp.json > vlm_$sp.log 2>&1; echo "=== VLM $sp done $(date)"; done
echo "=== VLM1 DONE at $(date)"
for k in $(seq 1 60); do [ -f FETCHED ] && break; sleep 20; done
sleep 30; sudo shutdown -h now
