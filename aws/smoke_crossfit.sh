#!/bin/bash
# Smoke test of the cross-fitting pipeline on 300 rows per split with the final model's settings (image LoRA +
# HN-NCE): fold models, fold dumps, a "full" dump, merge, one re-ranker epoch. Checks that a dump reproduces the
# trained model's own test scores. Usage (inside ~/sr): bash aws/smoke_crossfit.sh
set -eu; source /opt/pytorch/bin/activate; cd ~/sr
C="--data data/SemArt --feats out/feats --tok clip_tok --text sent --image tiles --local --keep_names --hn_beta 0.5 --img_lora --images data/semart336/Images --limit 300 --workers 2"
T=/tmp/smoke_cf; rm -rf $T; mkdir -p $T
for k in 0 1; do python ours/train_ours.py $C --fold $k --epochs 1 --out $T/fold$k 2>&1 | grep -E "^epoch 1|Error|Traceback" || true; ls $T/fold$k/seed0/DONE; done
for k in 0 1; do mkdir -p $T/d$k; python ours/train_ours.py $C --fold $k --dump $T/fold$k/seed0/best.pt --out $T/d$k 2>&1 | grep -E "^train|wrote|Error|Traceback"; done
python ours/train_ours.py $C --epochs 1 --out $T/full 2>&1 | grep -E "^epoch 1|Error|Traceback" || true
mkdir -p $T/dfull; python ours/train_ours.py $C --dump $T/full/seed0/best.pt --out $T/dfull 2>&1 | grep -E "^(train|val|test)|wrote|Error|Traceback"
python - <<'PY'
import torch
d = torch.load("/tmp/smoke_cf/dfull/stage1.pt"); s = torch.load("/tmp/smoke_cf/full/seed0/test_scores_raw.pt")
diff = (d["test"]["S"].float() - s.float()).abs().max().item()
print(f"dump vs trained model's own test scores: max abs diff {diff:.2e}")
assert diff < 1e-2, "dump does not reproduce the model"
PY
python ours/merge_stage1.py --full $T/dfull/stage1.pt --folds $T/d0/stage1.pt $T/d1/stage1.pt --out $T/cf.pt
python ours/rerank.py --stage1 $T/cf.pt --out $T/rr --epochs 1 --K 8 --Ktest 10 2>&1 | grep -E "stage-1|^epoch|Error|Traceback|re-ranked" | head -8
echo SMOKE OK
