# Usage: fusion_details.py <test score matrix .npy> <cached test tiles .pt> <semart_test.csv> <semart_train.csv> <rewrites.json> <detail lists.json>
# Late fusion, no training (as fusion_a.py): model score + lam * frozen-CLIP score, lam picked on one half of the test
# queries and evaluated on the other (2-fold x 20 splits). Signals: CLIP(original) control, CLIP(7B summary rewrite),
# CLIP(7B detail list joined into one text), and the mean over detail lines of CLIP(line, image).
import sys, json, re, torch, pandas as pd, torch.nn.functional as F
import numpy as np
from transformers import CLIPModel, CLIPTokenizer
scores, feats, csvp, trainp, rwp, dtp = sys.argv[1:7]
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
z = lambda S: torch.nan_to_num((S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True), nan=0.0)  # constant rows -> 0
lines = [[x.strip(" -*\t") for x in str(t).split("\n") if len(x.strip(" -*\t")) > 2] for t in json.load(open(dtp))]
empty = sum(not l for l in lines)
joined = ["; ".join(l) if l else "" for l in lines]
flat = [x for l in lines for x in l]; own = [i for i, l in enumerate(lines) for _ in l]
E = enc(flat) @ X.T
Dm = torch.zeros(len(d), X.shape[0]).index_add_(0, torch.tensor(own), E)
cnt = torch.bincount(torch.tensor(own), minlength=len(d)).clamp(min=1).float()[:, None]
Dm = Dm / cnt
Co = z(enc(d.DESCRIPTION.astype(str).tolist()) @ X.T); Mz = z(M)
sig = {"control: + CLIP(original)": Co, "+ CLIP(7B summary rewrite)": z(enc(json.load(open(rwp))) @ X.T),
       "+ CLIP(7B detail list, joined)": z(enc(joined) @ X.T) * torch.tensor([float(bool(l)) for l in lines])[:, None], "+ mean CLIP(detail line)": z(Dm)}
rk = lambda S: (S >= S.diag()[:, None]).sum(1).numpy()
assert all(not torch.isnan(C).any() for C in [Mz]), 'nan'
L = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
R = {(k, a): rk(Mz + a * C) for k, C in sig.items() for a in L}
base = rk(Mz); N = len(d); rng = np.random.RandomState(0); out = {k: [] for k in sig}; outr = {k: [] for k in sig}
for rep in range(20):
    perm = rng.permutation(N); H = [perm[:N // 2], perm[N // 2:]]
    for f in range(2):
        tune, ev = H[f], H[1 - f]
        for k in sig:
            a = max(L, key=lambda x: ((R[(k, x)][tune] <= 1).mean(), -x)); r = R[(k, a)]
            out[k].append((r[ev] <= 1).mean() * 100); outr[k].append((r[ev][rare[ev]] <= 1).mean() * 100)
print(f"empty detail lists: {empty}; model alone R@1 {(base <= 1).mean() * 100:.1f}, rare {(base[rare] <= 1).mean() * 100:.1f}")
c = np.array(out["control: + CLIP(original)"])
for k in sig:
    v = np.array(out[k]); dlt = v - c
    print(f"{k:32s} held-out R@1 {v.mean():.1f} | rare {np.mean(outr[k]):.1f} | vs control {dlt.mean():+.2f} (wins {(dlt > 0).mean():.0%})")
