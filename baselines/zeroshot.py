# SemArt Text2Art zero-shot baselines with frozen CLIP ViT-L/14 (proposal B1 / B2).
# Protocol: each of the 1,069 test descriptions ranks all 1,069 test paintings (text -> image) and vice versa.
# B1: whole description, CLIP tokenizer truncates at 77 tokens. B2: description split into sentences, each encoded
# (truncated at 77 if a single sentence is longer), l2-normalised sentence embeddings averaged.
# Text versions: raw, and artist-name-masked (every name part of AUTHOR, >= 3 letters, not a particle, replaced by
# "the artist", case-insensitive, whole words). Image: CLIP processor (resize 224, centre crop).
# Reports R@1/5/10 and MedR in both directions, overall and for rare-artist queries (< 30 train paintings).
# Usage: zeroshot.py <SemArt dir> <out dir>
import sys
import os
import re
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

root, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
rd = lambda s: pd.read_csv(f"{root}/semart_{s}.csv", sep="\t", encoding="latin1")
tr, te = rd("train"), rd("test")
ntrain = tr.AUTHOR.value_counts()
rare = te.AUTHOR.map(ntrain).fillna(0).to_numpy() < 30
PART = {
    "van",
    "von",
    "der",
    "den",
    "del",
    "della",
    "des",
    "les",
    "the",
    "and",
    "called",
    "workshop",
    "master",
    "follower",
    "circle",
}


def mask(text, author):
    parts = {p for p in re.split(r"[\s,()'.-]+", str(author)) if len(p) >= 3 and p.lower() not in PART}
    for p in sorted(parts, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(p)}\b", "the artist", text, flags=re.I)
    return text


def surname(a):
    m = str(a).split(",")[0].strip().split()
    return m[-1] if m else ""


raw = te.DESCRIPTION.astype(str).tolist()
msk = [mask(t, a) for t, a in zip(raw, te.AUTHOR)]
for nm, T in [("raw", raw), ("masked", msk)]:
    print(
        f"{nm}: descriptions still containing the surname {np.mean([len(surname(a)) > 2 and surname(a).lower() in t.lower() for t, a in zip(T, te.AUTHOR)]):.3f}"
    )
sents = lambda t: [s for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"(])', t.strip()) if len(s) > 2] or [t]

dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(dev).eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
nrm = lambda x: x / x.norm(dim=-1, keepdim=True)


@torch.no_grad()
def enc_text(T):
    E = []
    for i in range(0, len(T), 64):
        b = proc.tokenizer(
            T[i : i + 64], padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(dev)
        E.append(nrm(model.text_projection(model.text_model(**b).pooler_output)).float().cpu())
    return torch.cat(E)


def ranks(S):  # S[q, c]: rank (1 = best) of the true candidate q for each query q
    return (S > S.diag()[:, None]).sum(1).numpy() + 1


def metrics(r):
    return {
        "R@1": (r <= 1).mean() * 100,
        "R@5": (r <= 5).mean() * 100,
        "R@10": (r <= 10).mean() * 100,
        "MedR": float(np.median(r)),
    }


if "--lib" not in sys.argv:  # centre_train.py imports the helpers above without running the baselines
    ck = f"{out}/test_image_emb.pt"
    if os.path.exists(ck):
        I = torch.load(ck)
    else:
        I = []
        with torch.no_grad():
            for i in range(0, len(te), 32):
                ims = [Image.open(f"{root}/Images/{f}").convert("RGB") for f in te.IMAGE_FILE[i : i + 32]]
                I.append(
                    nrm(
                        model.visual_projection(
                            model.vision_model(**proc(images=ims, return_tensors="pt").to(dev)).pooler_output
                        )
                    )
                    .float()
                    .cpu()
                )
                print("images", i + len(ims), flush=True)
        I = torch.cat(I)
        torch.save(I, ck)
    ntok = np.array([len(proc.tokenizer(t)["input_ids"]) for t in raw])
    print(f"test: tokens median {np.median(ntok):.0f}, over 77: {(ntok > 77).mean():.2f}")
    rows = []
    for nm, T in [("raw", raw), ("masked", msk)]:
        full = enc_text(T)
        S_all = [s for t in T for s in sents(t)]
        owner = np.repeat(np.arange(len(T)), [len(sents(t)) for t in T])
        E = enc_text(S_all)
        agg = nrm(torch.stack([E[owner == k].mean(0) for k in range(len(T))]))
        torch.save({"full": full, "agg": agg}, f"{out}/test_text_emb_{nm}.pt")
        for b, Tx in [("B1 truncated", full), ("B2 sentence mean", agg)]:
            S = Tx @ I.T
            top = S.T.argmax(1).bincount(minlength=len(T))
            print(
                f"{nm} {b}: image->text top-1 hubness: max texts-as-top-1 {top.max().item()}, texts never top-1 {(top == 0).float().mean():.2f}, "
                f"mean text-image cosine {S.mean():.3f}, std over texts of mean similarity {S.mean(1).std():.4f}"
            )
            # diagnostic only (uses the unlabelled test images): remove each text's mean similarity before image->text ranking
            Sc = S - S.mean(1, keepdim=True)
            for d, M in [
                ("text->image", S),
                ("image->text", S.T),
                ("image->text, text-centred (diag.)", Sc.T),
            ]:
                r = ranks(M)
                rows.append({"baseline": b, "text": nm, "direction": d, "subset": "all", **metrics(r)})
                rows.append(
                    {
                        "baseline": b,
                        "text": nm,
                        "direction": d,
                        "subset": f"rare ({rare.sum()})",
                        **metrics(r[rare]),
                    }
                )
    R = pd.DataFrame(rows)
    R.to_csv(f"{out}/zeroshot.csv", index=False)
    pd.set_option("display.width", 200)
    print(R.round(1).to_string(index=False))
    print("sentences per description: median", np.median([len(sents(t)) for t in raw]))
