#!/bin/bash
# Twenty-seventh AWS queue: the module ablation on the main protocol (artist names kept, no title; --keep_names),
# seed 0 - E0 (truncated, global), E1 (aggregator, global), E3 (truncated, tiles), E4 without the matching head - and
# E4 + image LoRA on the global view, the like-for-like comparison with B3. The title-protocol ablation it replaces
# (run_ablt.sh) keeps only E1_raw_title, already training; its other jobs were locked out.
# At most two runs on the GPU (a slot is taken under a lock once fewer than two runs are up). A watcher stops
# run_ablt.sh's shutdown as soon as that queue is done. Powers off when everything has finished.
# Usage (inside ~/sr): nohup bash aws/run_mainabl.sh > mainabl.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
( until grep -q "ABLT QUEUE DONE" ablt.log; do sleep 5; done
  pkill -f "^bash aws/run_ablt.sh"; echo "ablt queue stopped before its shutdown at $(date)" ) &
W=$!
B="--data data/SemArt --feats out/feats --tok clip_tok --keep_names"
nrun() { pgrep -af "python (ours/train_ours.py|baselines/ft_retrieval.py)" | cut -d" " -f2- | sort -u | wc -l; }
JOBS="E4_imglora E1 E3 E0 E4_nolocal"; rm -rf /tmp/maq; mkdir -p /tmp/maq
job() { case $1 in
  E0) a="--text trunc --image global" ;; E1) a="--text sent --image global" ;;
  E3) a="--text trunc --image tiles" ;; E4_nolocal) a="--text sent --image tiles" ;;
  E4_imglora) a="--text sent --image tiles --local --img_lora --images data/semart336/Images" ;; esac
  [ -f out/ours/${1}_raw/seed0/DONE ] || python ours/train_ours.py $B $a --out out/ours/${1}_raw; }
worker() { exec 9>/tmp/maq.slot
  for j in $JOBS; do mkdir /tmp/maq/$j 2>/dev/null || continue
    flock 9  # hold the slot lock until the new run is visible, so two workers cannot both take the last slot
    until [ "$(nrun)" -lt 2 ]; do sleep 20; done
    echo "=== worker $1: $j start $(date)"; job $j > mainabl_$j.log 2>&1 &
    P=$!; sleep 90; flock -u 9
    wait $P && echo "=== $j done $(date)" || echo "=== $j FAILED"; done; }
worker 1 & P1=$!; sleep 30; worker 2 & P2=$!
wait $P1 $P2; wait $W
echo "=== MAINABL QUEUE DONE at $(date)"; sleep 120; sudo shutdown -h now
