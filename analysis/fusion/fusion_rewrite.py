# Usage: fusion_rewrite.py <test score matrix .npy> <cached test tiles .pt> <semart_test.csv> <semart_train.csv> <rewrites.json>
# Late fusion, no training: model score + lam * frozen-CLIP score (per-query z-scored), lam picked on one half of the
# test queries and evaluated on the other (2-fold, 20 random splits). Signals: CLIP(original description, image) as the
# ensemble control, CLIP(Qwen rewrite, image), and both.
import sys, json, torch, pandas as pd, torch.nn.functional as F
import numpy as np
from transformers import CLIPModel, CLIPTokenizer
scores, feats, csvp, trainp, rwp = sys.argv[1:6]
d = pd.read_csv(csvp, sep="\t", encoding="latin1"); tr = pd.read_csv(trainp, sep="\t", encoding="latin1")
rare = (d.AUTHOR.map(tr.AUTHOR.value_counts()).fillna(0) < 30).to_numpy()
M = torch.from_numpy(np.load(scores)).float()
X = F.normalize(torch.load(feats)[:, 0].float(), dim=-1)
m = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").eval(); tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
def enc(L):
    out = []
    with torch.no_grad():
        for i in range(0, len(L), 64):
            b = tok(L[i:i + 64], padding=True, truncation=True, max_length=77, return_tensors="pt")
            out.append(F.normalize(m.text_projection(m.text_model(**b).pooler_output), dim=-1))
    return torch.cat(out)
z = lambda S: (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True)
Co = z(enc(d.DESCRIPTION.astype(str).tolist()) @ X.T); Cq = z(enc(json.load(open(rwp))) @ X.T); Mz = z(M)
rk = lambda S: (S >= S.diag()[:, None]).sum(1).numpy()  # ties count against
r1 = lambda S, q: (rk(S)[q] <= 1).mean() * 100
L = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
variants = {"control: + CLIP(original)": lambda a, b: Mz + a * Co, "+ CLIP(Qwen rewrite)": lambda a, b: Mz + a * Cq,
            "+ CLIP(original) + CLIP(Qwen)": lambda a, b: Mz + a * Co + b * Cq}
cache = {}
def S_of(v, a, b):
    k = (v, a, b)
    if k not in cache: cache[k] = rk(variants[v](a, b))
    return cache[k]
N = len(d); rng = np.random.RandomState(0); out = {v: [] for v in variants}; out_rare = {v: [] for v in variants}; lams = {v: [] for v in variants}
for rep in range(20):
    perm = rng.permutation(N); halves = [perm[:N // 2], perm[N // 2:]]
    for f in range(2):
        tune, ev = halves[f], halves[1 - f]
        for v in variants:
            grid = [(a, b) for a in L for b in (L if "+ CLIP(original) +" in v else [0])]
            a, b = max(grid, key=lambda g: ((S_of(v, *g)[tune] <= 1).mean(), -sum(g)))
            r = S_of(v, a, b); out[v].append((r[ev] <= 1).mean() * 100); out_rare[v].append((r[ev][rare[ev]] <= 1).mean() * 100); lams[v].append((a, b))
base = rk(Mz); print(f"model alone: R@1 {(base <= 1).mean() * 100:.1f}, rare {(base[rare] <= 1).mean() * 100:.1f}  (n rare {rare.sum()})")
for v in variants:
    print(f"{v:32s} held-out R@1 {np.mean(out[v]):.1f} +- {np.std(out[v]):.1f} | rare {np.mean(out_rare[v]):.1f} | lam picked {pd.Series([str(x) for x in lams[v]]).value_counts().index[0]}")
for v in variants:  # full curve on all queries, for reference (not used for selection)
    print(v, " ".join(f"{a}:{(S_of(v, a, 0) <= 1).mean() * 100:.1f}" for a in L))
dq = np.array(out["+ CLIP(Qwen rewrite)"]) - np.array(out["control: + CLIP(original)"])
dm = np.array(out["+ CLIP(Qwen rewrite)"]) - (base <= 1).mean() * 100
print(f"paired over 40 held-out halves: Qwen - control {dq.mean():+.2f} (halves where Qwen wins {(dq > 0).mean():.0%}, ties {(dq == 0).mean():.0%}); Qwen - model alone {dm.mean():+.2f}")
a = 0.3; rq, rc = S_of("+ CLIP(Qwen rewrite)", a, 0), S_of("control: + CLIP(original)", 0.2, 0)
print(f"all queries at lam 0.3 / 0.2: fixed by Qwen {((base > 1) & (rq <= 1)).sum()}, broken {((base <= 1) & (rq > 1)).sum()} | control fixed {((base > 1) & (rc <= 1)).sum()}, broken {((base <= 1) & (rc > 1)).sum()}")
