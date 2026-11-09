#!/bin/bash
# Twenty-eighth AWS queue: reruns the two main-protocol runs that hit CUDA OOM next to E1_raw_title (17.6 GB), one at a
# time: E1 (aggregator, global view) and E4 + image LoRA. Stops run_mainabl.sh's shutdown as soon as it is done
# (watched every 5 s), then powers off after both runs.
# Usage (inside ~/sr): nohup bash aws/run_retry.sh > retry.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "MAINABL QUEUE DONE" mainabl.log; do sleep 5; done
pkill -f "^bash aws/run_mainabl.sh"; echo "mainabl queue stopped before its shutdown at $(date)"
B="--data data/SemArt --feats out/feats --tok clip_tok --keep_names"
for j in E1 E4_imglora; do
  case $j in E1) a="--text sent --image global" ;;
    E4_imglora) a="--text sent --image tiles --local --img_lora --images data/semart336/Images" ;; esac
  rm -rf out/ours/${j}_raw/seed0
  echo "=== $j start $(date)"; python ours/train_ours.py $B $a --out out/ours/${j}_raw > retry_$j.log 2>&1 && echo "=== $j done $(date)" || echo "=== $j FAILED"
done
echo "=== RETRY QUEUE DONE at $(date)"; sleep 120; sudo shutdown -h now
