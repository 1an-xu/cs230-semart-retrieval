#!/bin/bash
# Tenth AWS queue, chained after run_center.sh on the same boot: sentence-level test evaluation. Every test sentence
# labelled by Bai et al. is its own text -> image query (tools/sentence_queries.py); no training. B1 (frozen CLIP),
# B3, E1, E4 and E4 + image LoRA over 3 seeds, plus the two centering runs. Powers off when done.
# Usage (inside ~/sr): nohup bash aws/run_sent.sh > sent.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
until grep -q "CENTER DONE" center.log; do sleep 30; done; pkill -f "^bash aws/run_center.sh"; echo "center queue stopped before its shutdown at $(date)"
Q="--sent_queries sent_queries_test.json"; O=out/sent_eval
C="--data data/SemArt --feats out/feats --tok clip_tok"; E4="--text sent --image tiles --local"; IL="--img_lora --images data/semart336/Images"
b3() { [ -f $O/$1/seed0/sent_eval.csv ] || { echo "=== $1"; python baselines/ft_retrieval.py --data data/semart336 --tok clip_tok --out $O/$1 --eval_sent $2 $Q || echo "=== $1 FAILED"; }; }
ours() { n=$1; ck=$2; shift 2; [ -f $O/$n/seed0/sent_eval.csv ] || { echo "=== $n"; python ours/train_ours.py $C --out $O/$n --eval_sent $ck $Q "$@" || echo "=== $n FAILED"; }; }
b3 B1 frozen
for s in 0 1 2; do
  b3 B3_s$s out/b3/seed$s/best.pt
  ours E1_s$s out/ours/E1/seed$s/best.pt --text sent --image global
  ours E4_s$s out/ours/E4/seed$s/best.pt $E4
  ours E4_imglora_s$s out/ours/E4_imglora/seed$s/best.pt $E4 $IL
done
ours E4_center_s0 out/ours/E4_center/seed0/best.pt $E4 --local_center
ours E4_center_ll0.5_s0 out/ours/E4_center_ll0.5/seed0/best.pt $E4 --local_center --local_loss 0.5
echo "=== SENT DONE at $(date)"; sleep 120; sudo shutdown -h now
