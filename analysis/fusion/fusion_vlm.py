# Direction B, stage 1 check (no training): model score + lam * text similarity(query description, VLM description of
# each painting), on VALIDATION; lam picked on one half of the queries, evaluated on the other (2-fold x 20 splits).
# Control: + lam * frozen CLIP(original description, image). Encoders for the text-text signal: frozen CLIP text tower
# (query cut at 77 tokens) and Qwen3-Embedding-0.6B (long text). Usage: fusion_vlm.py <scores dir> <feats> <csv> <caps>
import sys, json, glob, torch, pandas as pd, torch.nn.functional as F
import numpy as np
from transformers import CLIPModel, CLIPTokenizer, AutoModel, AutoTokenizer
sdir, feats, csvp, capp = sys.argv[1:5]
d = pd.read_csv(csvp, sep="\t", encoding="latin1"); Q = d.DESCRIPTION.astype(str).tolist(); C = json.load(open(capp)); N = len(d)
X = F.normalize(torch.load(feats)[:, 0].float(), dim=-1)
clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").eval(); ctok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
def cenc(L):
    out = []
    with torch.no_grad():
        for i in range(0, len(L), 64):
            b = ctok(L[i:i + 64], padding=True, truncation=True, max_length=77, return_tensors="pt")
            out.append(F.normalize(clip.text_projection(clip.text_model(**b).pooler_output), dim=-1))
    return torch.cat(out)
qt = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left"); dev = "mps" if torch.backends.mps.is_available() else "cpu"
qm = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", dtype=torch.float16).to(dev).eval()
import os, time
def qenc(L, query):
    cache = f"{os.path.basename(capp)}.{'q' if query else 'c'}.qwen3.pt"
    if os.path.exists(cache): return torch.load(cache)
    pre = "Instruct: Given an art-historical description of a painting, retrieve a description of what the painting shows\nQuery: " if query else ""
    out = []
    with torch.no_grad():
        for i in range(0, len(L), 16):
            b = qt([pre + t for t in L[i:i + 16]], padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
            out.append(F.normalize(qm(**b).last_hidden_state[:, -1].float(), dim=-1).cpu())
            if i % 320 == 0: print(f"qwen3 {'queries' if query else 'captions'} {i}/{len(L)}", flush=True)
    E = torch.cat(out); torch.save(E, cache); return E
z = lambda S: torch.nan_to_num((S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True), nan=0.0)
sig = {"control: + CLIP(original description, image)": z(cenc(Q) @ X.T),
       "+ CLIP text(query, VLM description)": z(cenc(Q) @ cenc(C).T),
       "+ Qwen3-Embedding(query, VLM description)": z(qenc(Q, True) @ qenc(C, False).T)}
rk = lambda S: (S >= S.diag()[:, None]).sum(1).numpy()
L = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5]
seeds = sorted(glob.glob(f"{sdir}/seed*/val_scores.pt"))
print("seeds", len(seeds))
res = {k: {"t2i": [], "i2t": []} for k in sig}; base = {"t2i": [], "i2t": []}
for p in seeds:
    M = z(torch.load(p, map_location="cpu").float())
    for dirn in ["t2i", "i2t"]:
        T = (lambda S: S) if dirn == "t2i" else (lambda S: S.T)
        b = rk(T(M)); base[dirn].append((b <= 1).mean() * 100)
        R = {(k, a): rk(T(M + a * S)) for k, S in sig.items() for a in L}
        rng = np.random.RandomState(0)
        for rep in range(20):
            perm = rng.permutation(N); H = [perm[:N // 2], perm[N // 2:]]
            for f in range(2):
                tune, ev = H[f], H[1 - f]
                for k in sig:
                    a = max(L, key=lambda x: ((R[(k, x)][tune] <= 1).mean(), -x))
                    res[k][dirn].append(((R[(k, a)][ev] <= 1).mean() - (b[ev] <= 1).mean()) * 100)
for dirn in ["t2i", "i2t"]:
    print(f"\n{dirn}: model alone on val R@1 {np.mean(base[dirn]):.1f} (seeds {[round(x, 1) for x in base[dirn]]})")
    c = np.array(res["control: + CLIP(original description, image)"][dirn])
    for k in sig:
        v = np.array(res[k][dirn]); print(f"  {k:46s} gain over model {v.mean():+.2f} | vs control {(v - c).mean():+.2f} (better in {((v - c) > 0).mean():.0%} of halves)")
