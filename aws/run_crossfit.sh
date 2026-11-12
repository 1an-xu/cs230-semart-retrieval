#!/bin/bash
# Cross-fitted re-ranker on the main protocol (artist names kept, no title); stage 1 = the final model,
# E4 + image LoRA + HN-NCE.
#  1. two fold models trained on half of the training set each (fixed folds, train_ours.py --fold k), one at a time
#  2. each fold model mines top-64 candidates for the half it did not train on (--fold k --dump)
#  3. the full final models (seeds 0-2, out/ours/E4_imglora_hn_raw) dump val/test and their own training candidates
#  4. merge_stage1.py: cross-fitted training part + full model's val/test, per seed
#  5. rerank.py on the cross-fitted file (seeds 0-2), and on the full model's own file as the control
# Dumps re-encode the whole view through the LoRA image tower, as evaluation does. Powers off when done.
# Usage (inside ~/sr): nohup bash aws/run_crossfit.sh > crossfit.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local --keep_names --hn_beta 0.5 --img_lora --images data/semart336/Images"
O=out/stage1_imghn; F=out/ours/E4_imglora_hn_raw_fold; mkdir -p $O
for k in 0 1; do
  [ -f ${F}$k/seed0/DONE ] || { echo "=== fold $k train $(date)"; python ours/train_ours.py $C --fold $k --out ${F}$k > cf_train_$k.log 2>&1 || echo "=== fold $k train FAILED"; }
done
for k in 0 1; do
  [ -f $O/fold$k/stage1.pt ] || { mkdir -p $O/fold$k; echo "=== fold $k dump $(date)"; python ours/train_ours.py $C --fold $k --dump ${F}$k/seed0/best.pt --out $O/fold$k > cf_dump_$k.log 2>&1 || echo "=== fold $k dump FAILED"; }
done
for s in 0 1 2; do
  [ -f $O/full_s$s/stage1.pt ] || { mkdir -p $O/full_s$s; echo "=== full seed $s dump $(date)"; python ours/train_ours.py $C --dump out/ours/E4_imglora_hn_raw/seed$s/best.pt --out $O/full_s$s > cf_dump_full_$s.log 2>&1 || echo "=== full seed $s dump FAILED"; }
  python ours/merge_stage1.py --full $O/full_s$s/stage1.pt --folds $O/fold0/stage1.pt $O/fold1/stage1.pt --out $O/cf_s$s.pt
done
for s in 0 1 2; do
  ( python ours/rerank.py --stage1 $O/cf_s$s.pt --out out/rerank_cf_imghn --seed $s > cf_rr_$s.log 2>&1; echo "=== rerank cross-fitted seed $s done $(date)" ) &
  ( python ours/rerank.py --stage1 $O/full_s$s/stage1.pt --out out/rerank_full_imghn --seed $s > cf_rrfull_$s.log 2>&1; echo "=== rerank control seed $s done $(date)" ) &
  wait
done
echo "=== CROSSFIT QUEUE DONE at $(date)"; sleep 120; sudo shutdown -h now
