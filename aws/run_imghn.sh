#!/bin/bash
# Thirtieth AWS queue: E4 + image LoRA (global view) + HN-NCE (beta 0.5) on the main protocol (names kept, no title),
# seeds 0-2, one at a time (image LoRA re-encodes images every step). Stops run_ablseeds.sh's shutdown as soon as it is
# done (watched every 5 s), then powers off after the three runs.
# Usage (inside ~/sr): nohup bash aws/run_imghn.sh > imghn.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "ABLSEEDS QUEUE DONE" ablseeds.log; do sleep 5; done
pkill -f "^bash aws/run_ablseeds.sh"; echo "ablseeds queue stopped before its shutdown at $(date)"
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local --keep_names"
for s in 0 1 2; do
  [ -f out/ours/E4_imglora_hn_raw/seed$s/DONE ] && continue
  echo "=== seed $s start $(date)"
  python ours/train_ours.py $C --img_lora --images data/semart336/Images --hn_beta 0.5 --out out/ours/E4_imglora_hn_raw --seed $s > imghn_$s.log 2>&1 && echo "=== seed $s done $(date)" || echo "=== seed $s FAILED"
done
echo "=== IMGHN QUEUE DONE at $(date)"; sleep 120; sudo shutdown -h now
