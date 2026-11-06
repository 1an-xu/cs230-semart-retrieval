#!/bin/bash
# Seventh AWS queue, chained after run_v3.sh on the same boot: E4 + image LoRA + local auxiliary loss (the two changes
# that helped), then image-LoRA seeds 1-2 so its gain over E4 has a spread. Powers off when done.
# Usage (inside ~/sr): nohup bash code/run_v4.sh > v4.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until grep -q "V3 DONE" v3.log; do sleep 30; done; pkill -f "code/run_v3.sh"; echo "v3 stopped before its shutdown at $(date)"
C="--data data/SemArt --feats out/feats --tok clip_tok"; O=out/ours; E4="--text sent --image tiles --local"; IL="--img_lora --images data/semart336/Images"
run() { n=$1; s=$2; shift 2; [ -f $O/$n/seed$s/DONE ] && return; echo "=== $n seed$s $*"; python code/train_ours.py $C --out $O/$n --seed $s $E4 "$@" || echo "=== $n seed$s FAILED"; }
run E4_imglora_ll0.5 0 $IL --local_loss 0.5
run E4_imglora 1 $IL
run E4_imglora 2 $IL
echo "=== V4 DONE at $(date)"; sleep 120; sudo shutdown -h now
