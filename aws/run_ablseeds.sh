#!/bin/bash
# Twenty-ninth AWS queue: seeds 1-2 of the main-protocol ablation (artist names kept, no title), so every ablation row
# has 3 seeds: E0, E3 and E4 without the matching head two at a time, E1 (17.6 GB) alone. Stops run_retry.sh's
# shutdown as soon as it is done (watched every 5 s), then powers off after all runs.
# Usage (inside ~/sr): nohup bash aws/run_ablseeds.sh > ablseeds.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "RETRY QUEUE DONE" retry.log; do sleep 5; done
pkill -f "^bash aws/run_retry.sh"; echo "retry queue stopped before its shutdown at $(date)"
B="--data data/SemArt --feats out/feats --tok clip_tok --keep_names"
run() { local j=$1 s=$2 a
  case $j in E0) a="--text trunc --image global" ;; E1) a="--text sent --image global" ;;
    E3) a="--text trunc --image tiles" ;; E4_nolocal) a="--text sent --image tiles" ;; esac
  [ -f out/ours/${j}_raw/seed$s/DONE ] && return 0
  echo "=== $j seed $s start $(date)"
  python ours/train_ours.py $B $a --out out/ours/${j}_raw --seed $s > ablseeds_${j}_$s.log 2>&1 && echo "=== $j seed $s done $(date)" || echo "=== $j seed $s FAILED"; }
run E0 1 & run E3 1 & wait
run E0 2 & run E3 2 & wait
run E4_nolocal 1 & run E4_nolocal 2 & wait
run E1 1; run E1 2
echo "=== ABLSEEDS QUEUE DONE at $(date)"; sleep 120; sudo shutdown -h now
