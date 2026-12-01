#!/bin/bash
# Direction B, stage 2b: the final model (E4 + image LoRA + HN-NCE + matching-head loss) with the VLM description as a
# tile Transformer token (--cap_token), and with the token plus a learned text-text score (--cap_score); seeds 0-1,
# one run at a time (image LoRA). Control: out/ours/E4_imglora_hn_raw_lllw (5 seeds; val R@1 50.6 / 49.1 on seeds 0-2).
# Waits for run_vlm2a.sh. After the last run, waits up to 20 min for results to be fetched (file FETCHED), then powers off.
# Usage (inside ~/sr): nohup bash aws/run_vlm2b.sh > vlm2b.log 2>&1 &
set -u; source /opt/pytorch/bin/activate; cd ~/sr
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "VLM2A DONE" vlm2a.log 2>/dev/null; do sleep 30; done
sudo shutdown -c 2>/dev/null; sudo shutdown -h +540 >/dev/null 2>&1
off() { echo "=== VLM2B $1 at $(date)"; for k in $(seq 1 60); do [ -f FETCHED ] && break; sleep 20; done; sleep 30; sudo shutdown -h now; exit; }
[ -f out/cap_emb/DONE ] || off "FAILED (no embeddings)"
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local --keep_names --hn_beta 0.5 --local_loss 0.5 --local_weighted --cap_dir out/cap_emb"
L="--img_lora --images data/semart336/Images"
rm -rf /tmp/sm_cap; python ours/train_ours.py $C --cap_token --cap_score --limit 300 --epochs 1 --out /tmp/sm_cap > vlm2b_smoke.log 2>&1
[ -f /tmp/sm_cap/seed0/DONE ] || off "FAILED (smoke)"
run() { [ -f out/ours/$1/seed$2/DONE ] || python ours/train_ours.py $C $L $3 --out out/ours/$1 --seed $2 > vlm2b_$1_$2.log 2>&1
  echo "=== $1 seed $2 finished $(date)"; }
run E4_final_captok 0 "--cap_token"; run E4_final_capboth 0 "--cap_token --cap_score"
run E4_final_captok 1 "--cap_token"; run E4_final_capboth 1 "--cap_token --cap_score"
off DONE
