# Non-transductive modality centring for the zero-shot baselines: subtract the TRAIN-set mean image embedding and
# mean text embedding (per baseline and text version) before cosine, then re-run the zeroshot.py protocol on test.
# Encodes the 19,244 train images and descriptions with frozen CLIP ViT-L/14 exactly as zeroshot.py (masking, sentence
# split, truncation identical: the helpers are imported from it); test embeddings come from zeroshot.py's caches.
# Usage: centre_train.py <SemArt dir> <out dir>   (run zeroshot.py first)
import sys
import os
import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.argv = [sys.argv[0], *sys.argv[1:3], "--lib"]
root, out = sys.argv[1:3]
import importlib.util

spec = importlib.util.spec_from_file_location(
    "zs", os.path.join(os.path.dirname(os.path.abspath(__file__)), "zeroshot.py")
)
zs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zs)
tr, te, rare = zs.tr, zs.te, zs.rare
ck = f"{out}/train_image_emb.pt"
if os.path.exists(ck):
    Itr = torch.load(ck)
else:
    Itr = []
    with torch.no_grad():
        for i in range(0, len(tr), 32):
            ims = [Image.open(f"{root}/Images/{f}").convert("RGB") for f in tr.IMAGE_FILE[i : i + 32]]
            Itr.append(
                zs.nrm(
                    zs.model.visual_projection(
                        zs.model.vision_model(
                            **zs.proc(images=ims, return_tensors="pt").to(zs.dev)
                        ).pooler_output
                    )
                )
                .float()
                .cpu()
            )
            if i % 3200 == 0:
                print("train images", i, flush=True)
    Itr = torch.cat(Itr)
    torch.save(Itr, ck)
I = torch.load(f"{out}/test_image_emb.pt")
mi = Itr.mean(0)
traw = tr.DESCRIPTION.astype(str).tolist()
tmsk = [zs.mask(t, a) for t, a in zip(traw, tr.AUTHOR)]
rows = []
for nm, T in [("raw", traw), ("masked", tmsk)]:
    full = zs.enc_text(T)
    S_all = [s for t in T for s in zs.sents(t)]
    owner = torch.tensor(np.repeat(np.arange(len(T)), [len(zs.sents(t)) for t in T]))
    E = zs.enc_text(S_all)
    agg = zs.nrm(torch.zeros(len(T), E.shape[1]).index_add_(0, owner, E))
    test = torch.load(f"{out}/test_text_emb_{nm}.pt")
    for b, k, Ttr in [("B1 truncated", "full", full), ("B2 sentence mean", "agg", agg)]:
        for cen in ["none", "train means"]:
            Tx, Ix = (test[k], I) if cen == "none" else (zs.nrm(test[k] - Ttr.mean(0)), zs.nrm(I - mi))
            S = Tx @ Ix.T
            for d, M in [("text->image", S), ("image->text", S.T)]:
                r = zs.ranks(M)
                rows.append(
                    {
                        "baseline": b,
                        "centring": cen,
                        "text": nm,
                        "direction": d,
                        "subset": "all",
                        **zs.metrics(r),
                    }
                )
                rows.append(
                    {
                        "baseline": b,
                        "centring": cen,
                        "text": nm,
                        "direction": d,
                        "subset": f"rare ({rare.sum()})",
                        **zs.metrics(r[rare]),
                    }
                )
    print(nm, "done", flush=True)
R = pd.DataFrame(rows)
R.to_csv(f"{out}/zeroshot_centred.csv", index=False)
pd.set_option("display.width", 220)
print(R[R.subset == "all"].round(1).to_string(index=False))
print(R[R.subset != "all"].round(1).to_string(index=False))
