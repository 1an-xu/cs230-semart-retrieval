#!/bin/bash
# CPU smoke test of the cross-fitting pipeline on 300 rows per split (no GPU needed): fold models, fold dumps, a
# "full" dump, merge, one re-ranker epoch. Usage (inside ~/sr): CUDA_VISIBLE_DEVICES="" bash aws/smoke_crossfit.sh
set -eu; source /opt/pytorch/bin/activate; cd ~/sr
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local --keep_names --hn_beta 0.5 --limit 300 --workers 0"
T=/tmp/smoke_cf; rm -rf $T; mkdir -p $T
for k in 0 1; do python ours/train_ours.py $C --fold $k --epochs 1 --out $T/fold$k 2>&1 | grep -E "^epoch 1|Error|Traceback" || true; ls $T/fold$k/seed0/DONE; done
for k in 0 1; do mkdir -p $T/d$k; python ours/train_ours.py $C --fold $k --dump $T/fold$k/seed0/best.pt --out $T/d$k 2>&1 | grep -E "^train|wrote|Error|Traceback"; done
mkdir -p $T/full; python ours/train_ours.py $C --dump $T/fold0/seed0/best.pt --out $T/full 2>&1 | grep -E "^(train|val|test)|wrote|Error|Traceback"
python ours/merge_stage1.py --full $T/full/stage1.pt --folds $T/d0/stage1.pt $T/d1/stage1.pt --out $T/cf.pt
python ours/rerank.py --stage1 $T/cf.pt --out $T/rr --epochs 1 --K 8 --Ktest 10 2>&1 | grep -E "stage-1|^epoch|Error|Traceback|re-ranked" | head -8
echo SMOKE OK
