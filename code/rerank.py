# Stage-2 re-ranker for SemArt retrieval (progress report "two-stage re-ranking"). Stage 1 (E4, frozen; train_ours.py
# --dump) gives every query its top candidates; a small cross-encoder then scores each (text, painting) pair with joint
# self-attention over the text's sentence tokens and the painting's 21 view tokens, which stage 1 never lets interact.
#   tokens  [CLS] + text vector + up to 16 sentences + painting vector + 21 views, each Linear 768->d plus a type embedding
#           (sentences: position, views: view index); r = Linear(d->1) of [CLS].
#   train   listwise on r alone: each train query (text->image and image->text) vs its true match + K-1 negatives sampled
#           from its stage-1 top 3K (hard negatives), softmax cross-entropy over the K candidates. Stage 1 was trained on
#           these same pairs and ranks them almost perfectly, so its score is neither added nor given as input in training
#           (with it, the loss starts near zero and nothing is learnt).
#   eval    re-rank each val/test query's stage-1 top Ktest by scale * s1 + alpha * r, alpha picked on val from a grid;
#           queries whose match is outside the top Ktest keep their stage-1 rank (pessimistic ties). Epoch and alpha chosen
#           on val rsum; test run once.
# Usage: rerank.py --stage1 <stage1.pt> --out <dir> [--K 16 --Ktest 20 --d 256 --layers 2 --epochs 10 --seed 0]
# (smoke test: dump stage 1 with train_ours.py --limit N)
import argparse
import os
import json
import time
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--stage1", required=True)
p.add_argument("--out", required=True)
p.add_argument("--data", default="data/SemArt")
p.add_argument("--K", type=int, default=16)
p.add_argument("--Ktest", type=int, default=20)
p.add_argument("--d", type=int, default=256)
p.add_argument("--layers", type=int, default=2)
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--patience", type=int, default=3)
p.add_argument("--bs", type=int, default=64, help="queries per step")
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--drop", type=float, default=0.1)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
od = f"{a.out}/seed{a.seed}"
os.makedirs(od, exist_ok=True)
json.dump(vars(a), open(f"{od}/args.json", "w"), indent=1)
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)
S1 = torch.load(a.stage1)
scale = S1["scale"]
G = {s: {k: S1[s][k].to(dev) for k in ["sent", "sent_mask", "v", "u", "V"]} for s in ["train", "val", "test"]}
rd = lambda s: pd.read_csv(f"{a.data}/semart_{s}.csv", sep="\t", encoding="latin1")
rare = (rd("test").AUTHOR.map(rd("train").AUTHOR.value_counts()).fillna(0) < 30).to_numpy()[
    : len(S1["test"]["v"])
]  # [:n] for --limit dumps


class Ranker(nn.Module):
    def __init__(s, d, L, e=768):
        super().__init__()
        s.ts, s.tv, s.iu, s.iv = nn.Linear(e, d), nn.Linear(e, d), nn.Linear(e, d), nn.Linear(e, d)
        s.cls, s.typ = nn.Parameter(torch.randn(1, 1, d) * 0.02), nn.Parameter(torch.randn(4, d) * 0.02)
        s.spos, s.vpos = nn.Parameter(torch.randn(16, d) * 0.02), nn.Parameter(torch.randn(21, d) * 0.02)
        s.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 8, 4 * d, a.drop, "gelu", batch_first=True, norm_first=True),
            L,
            enable_nested_tensor=False,
        )
        s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(
        s, tsplit, ti, isplit, ii
    ):  # pairs (text ti of tsplit, painting ii of isplit) -> re-ranker score r
        g, h = G[tsplit], G[isplit]
        B = len(ti)
        x = torch.cat(
            [
                s.cls.expand(B, -1, -1),
                (s.tv(g["v"][ti].float()) + s.typ[0])[:, None],
                s.ts(g["sent"][ti].float()) + s.spos + s.typ[1],
                (s.iu(h["u"][ii].float()) + s.typ[2])[:, None],
                s.iv(h["V"][ii].float()) + s.vpos + s.typ[3],
            ],
            1,
        )
        pad = torch.zeros(B, x.shape[1], dtype=torch.bool, device=dev)
        pad[:, 2:18] = ~g["sent_mask"][ti]
        return s.head(s.enc(x, src_key_padding_mask=pad)[:, 0]).squeeze(-1)


model = Ranker(a.d, a.layers).to(dev)
print("ranker parameters", sum(q.numel() for q in model.parameters()), flush=True)


def ranks(S):
    return (S >= S.diag()[:, None]).sum(1).numpy()


def metrics(r):
    return {
        "R@1": (r <= 1).mean() * 100,
        "R@5": (r <= 5).mean() * 100,
        "R@10": (r <= 10).mean() * 100,
        "MedR": float(np.median(r)),
    }


ALPHAS = [0.25, 0.5, 1, 2, 4, 8, 16]


@torch.no_grad()
def rerank_scores(
    split,
):  # per direction: stage-1 ranks, top-Ktest candidates, their stage-1 logits and re-ranker scores
    model.eval()
    S = S1[split]["S"].float()
    n = len(S)
    out = {}
    for d, M in [("text->image", S), ("image->text", S.T)]:
        top = M.topk(min(a.Ktest, n), dim=1).indices
        qq = torch.arange(n)[:, None].expand_as(top).reshape(-1)
        cc = top.reshape(-1)
        ti, ii = (qq, cc) if d == "text->image" else (cc, qq)
        r = torch.cat(
            [
                model(split, ti[i : i + 4096].to(dev), split, ii[i : i + 4096].to(dev)).cpu()
                for i in range(0, len(ti), 4096)
            ]
        )
        out[d] = (ranks(M.clone()), top, scale * S[ti, ii].view(n, -1), r.view(n, -1))
    return out


def apply(sc, alpha):  # -> per-query ranks after re-ranking with weight alpha (alpha None: stage 1 only)
    R = {}
    for d, (r0, top, s1, r) in sc.items():
        r0 = r0.copy()
        if alpha is not None:
            f = s1 + alpha * r
            hit = top == torch.arange(len(top))[:, None]
            for qi in hit.any(1).nonzero().flatten().tolist():
                r0[qi] = int((f[qi] >= f[qi][hit[qi]]).sum())
        R[d] = r0
    return R


def summary(R):
    return sum(metrics(R[d])[k] for d in R for k in ["R@1", "R@5", "R@10"])


opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
tr = S1["train"]
n = len(tr["v"])
steps = a.epochs * (2 * n // a.bs)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))
)


def candidates(d, q):  # true match + K-1 hard negatives from the stage-1 top 3K, with their stage-1 scores
    top, sc = tr["top_" + d][q, : 3 * a.K].numpy(), tr["top_" + d + "_s"][q, : 3 * a.K].numpy()
    C, V = [], []
    for j, qi in enumerate(q.tolist()):
        keep = np.flatnonzero(top[j] != qi)
        pick = rng.choice(keep, a.K - 1, replace=False)
        C.append(np.concatenate([[qi], top[j, pick]]))
        V.append(np.concatenate([[tr["diag"][qi].item()], sc[j, pick]]))
    return torch.from_numpy(np.stack(C)), torch.from_numpy(np.stack(V)).float()


base = summary(apply(rerank_scores("val"), None))
hist = [{"epoch": 0, "val_rsum": base, "alpha": None}]
print("stage-1 val rsum", round(base, 1), flush=True)
best, bad, t0 = base, 0, time.time()
torch.save(model.state_dict(), f"{od}/best.pt")
for ep in range(1, a.epochs + 1):
    model.train()
    tot, nb = 0, 0
    jobs = [(d, q) for d in ["t2i", "i2t"] for q in torch.randperm(n).split(a.bs)]
    rng.shuffle(jobs)
    for d, q in jobs:
        c, _ = candidates(d, q)
        qq = q[:, None].expand_as(c).reshape(-1)
        cc = c.reshape(-1)
        ti, ii = (qq, cc) if d == "t2i" else (cc, qq)
        lg = model("train", ti.to(dev), "train", ii.to(dev)).view(len(q), -1)
        loss = F.cross_entropy(lg, torch.zeros(len(q), dtype=torch.long, device=dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        tot += loss.item()
        nb += 1
    sc = rerank_scores("val")
    al = max(ALPHAS, key=lambda x: summary(apply(sc, x)))
    R = apply(sc, al)
    rs = summary(R)
    hist.append(
        {
            "epoch": ep,
            "loss": tot / nb,
            "alpha": al,
            "val_rsum": rs,
            "val": {d: metrics(R[d]) for d in R},
            "min": (time.time() - t0) / 60,
        }
    )
    json.dump(hist, open(f"{od}/history.json", "w"), indent=1)
    print(
        f"epoch {ep} loss {tot / nb:.3f} alpha {al} val rsum {rs:.1f} t2i R@1 {metrics(R['text->image'])['R@1']:.1f} i2t R@1 {metrics(R['image->text'])['R@1']:.1f} ({(time.time() - t0) / 60:.1f} min)",
        flush=True,
    )
    if rs > best + 0.1:
        best, bad = rs, 0
        torch.save(model.state_dict(), f"{od}/best.pt")
    else:
        bad += 1
        if bad >= a.patience:
            break
model.load_state_dict(torch.load(f"{od}/best.pt"))
bh = max(hist, key=lambda h: h["val_rsum"])
best_ep, best_al = bh["epoch"], bh["alpha"]
rows = []
sc = rerank_scores("test")
for name, al in [("stage 1", None), ("re-ranked", best_al)]:
    R = apply(sc, al)
    for d in R:
        rows += [
            {"model": name, "direction": d, "subset": "all", **metrics(R[d])},
            {"model": name, "direction": d, "subset": f"rare ({rare.sum()})", **metrics(R[d][rare])},
        ]
    np.save(
        f"{od}/test_ranks_{name.replace(' ', '').replace('-', '')}.npy",
        np.stack([R["text->image"], R["image->text"]]),
    )
T = pd.DataFrame(rows).assign(best_epoch=best_ep, alpha=best_al, Ktest=a.Ktest)
T.to_csv(f"{od}/test.csv", index=False)
print(T.round(1).to_string(index=False))
open(f"{od}/DONE", "w").write("ok")
