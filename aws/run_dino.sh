#!/bin/bash
# DINOv2 fusion (Experiment log section 4: CLIP confuses same-type paintings more than DINOv2 does).
#  1. cache frozen DINOv2 ViT-L/14 CLS features of the 21 views (cache_tiles.py --backbone dinov2 -> out/feats/dino_*.pt)
#  2. smoke: 1 epoch on 300 rows with --dino; the queue stops if it fails
#  3. E4 + HN-NCE + DINOv2, names kept, seeds 0-2 (control: out/ours/E4_raw_hn), two at a time
#  4. final model + DINOv2 (E4 + image LoRA + HN-NCE), seeds 0-2, one at a time (image LoRA runs alone: GPU memory)
# Powers off when done, or after a failed step 1 or 2.
# Usage (inside ~/sr): nohup bash aws/run_dino.sh > dino.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
off() { echo "=== DINO QUEUE $1 at $(date)"; sleep 120; sudo shutdown -h now; exit; }
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local --keep_names --hn_beta 0.5 --dino out/feats"
L="--img_lora --images data/semart336/Images"
echo "=== cache DINOv2 $(date)"
[ -f out/feats/DONE_dino ] || python ours/cache_tiles.py --data data/SemArt --out out/feats --backbone dinov2 > dino_cache.log 2>&1
[ -f out/feats/DONE_dino ] || off "FAILED (cache, see dino_cache.log)"
rm -rf /tmp/sm_dino; python ours/train_ours.py $C --limit 300 --epochs 1 --out /tmp/sm_dino > dino_smoke.log 2>&1
[ -f /tmp/sm_dino/seed0/DONE ] || off "FAILED (smoke, see dino_smoke.log)"
run() { [ -f out/ours/$1/seed$2/DONE ] || python ours/train_ours.py $C ${3:-} --out out/ours/$1 --seed $2 > dino_$1_$2.log 2>&1
  echo "=== $1 seed $2 finished $(date)"; }
run E4_raw_hn_dino 0 & run E4_raw_hn_dino 1 & wait
run E4_raw_hn_dino 2
for s in 0 1 2; do run E4_imglora_hn_raw_dino $s "$L"; done
off DONE
