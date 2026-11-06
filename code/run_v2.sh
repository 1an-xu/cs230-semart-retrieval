#!/bin/bash
# Fifth AWS queue: (1) sentence-tile statistics over the whole test set for E4 seed 0 (viz dump); (2) can CLIP itself get
# stronger: E4 + image LoRA on the global view; (3) metadata hard negatives (the soft-target result says same-artist /
# same-school-and-period paintings are true negatives, so put them in the same batch). Powers off when done.
# Usage (inside ~/sr): nohup bash code/run_v2.sh > v2.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
C="--data data/SemArt --feats out/feats --tok clip_tok"; O=out/ours; E4="--text sent --image tiles --local"
[ -f out/viz/seed0/viz.json ] || python code/train_ours.py $C --out out/viz $E4 --viz $O/E4/seed0/best.pt --viz_q all || echo "=== viz FAILED"
run() { n=$1; shift; [ -f $O/$n/seed0/DONE ] && return; echo "=== $n $*"; python code/train_ours.py $C --out $O/$n $E4 "$@" || echo "=== $n FAILED"; }
run E4_hard_author --hard_key author
run E4_hard_sch_tf --hard_key school+timeframe
run E4_imglora --img_lora --images data/semart336/Images
run E4_hard_author_c2 --hard_key author --hard_chunk 2
echo "=== V2 DONE at $(date)"; sleep 120; sudo shutdown -h now
