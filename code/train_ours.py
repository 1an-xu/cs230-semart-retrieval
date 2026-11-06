# Our SemArt text<->image retrieval model (proposal "Proposed model"); every ablation row is a flag combination.
# Image side: frozen CLIP ViT-L/14 features of 21 cached views (cache_tiles.py: global, 2x2, 4x4).
#   --image global  the cached global view only (no trained image parameters)
#   --image tiles   tile Transformer (Linear 768->d, position/scale/[CLS] embeddings, 2 pre-LN layers, Linear d->768);
#                   painting embedding = global view + output of [CLS], tile embedding = view + its output token. The output
#                   Linear starts at zero, so training starts from frozen CLIP.
# Text side: CLIP text tower with rank-16 LoRA on q/v of its 12 layers, description with artist names masked.
#   --text trunc    whole description, truncated at 77 tokens (as B3)
#   --text sent     each sentence encoded (<= 77 tokens, first 16 sentences), sentence aggregator: position embedding,
#                   attention scorer MLP 768->256->1, residual Linear 768->768. Scorer output and Linear start at zero, so
#                   training starts from the B2 sentence mean.
# --local           sentence-tile matching head (needs sent + tiles): Linear 768->256 for sentences and for tiles,
#                   local(text, image) = mean over sentences of max over the 21 views of cosine; score =
#                   (1 - w) cos(global) + w local, w = sigmoid(learned), starting at 0.12.
# --img_lora      rank-16 LoRA on q/v of the 24 CLIP image layers, applied to the global view only: the global view is
#                   encoded live from --images (train: RandomResizedCrop 224, scale 0.5-1, as B3), the 20 tiles stay cached.
# --hard_key f    metadata hard negatives: each batch is made of chunks of --hard_chunk paintings sharing field(s) f
#                   ('author', or 'school+timeframe'), so look-alike paintings meet in the same batch; 1 epoch = 1 pass.
# --local_loss l  auxiliary symmetric InfoNCE on the local (sentence-tile) score alone, weight l: the head otherwise only
#                   learns through its ~0.1 share of the mixed score.
# --local_weighted the local score averages sentences with the aggregator's weights instead of uniformly, so context
#                   sentences (biography, history) count less in sentence-tile matching.
# Loss: metadata soft-target contrastive loss (proposal Loss section); --eps 0 is symmetric InfoNCE.
#   m_ij = sum_f alpha_f [f_i = f_j] over author, school, timeframe, type; q_ij ~ [i = j] + eps m_ij [i != j].
# Eval as ft_retrieval.py: R@1/5/10 and MedR both directions over the split, pessimistic ties; epoch chosen on val rsum
# (masked text); test once with the best epoch, masked and raw text, overall and rare-artist queries (< 30 train works).
# Usage: train_ours.py --data <SemArt csv dir> --feats <cache_tiles out> --out <dir> [--text sent --image tiles --local
#        --eps 0.1 --frac 0.5 --seed 0 --limit N]
import argparse
import os
import re
import json
import time
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPTextModelWithProjection, CLIPVisionModelWithProjection, CLIPTokenizer
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--feats", required=True)
p.add_argument("--out", required=True)
p.add_argument("--text", choices=["trunc", "sent"], default="sent")
p.add_argument("--image", choices=["global", "tiles"], default="tiles")
p.add_argument("--local", action="store_true")
p.add_argument("--eps", type=float, default=0.0)
p.add_argument("--alpha", default="author=1,school=0.1,timeframe=0.1,type=0.1", help="field weights alpha_f")
p.add_argument("--d", type=int, default=256)
p.add_argument("--ffn", type=int, default=1024)
p.add_argument(
    "--tile_drop", type=float, default=0.1, help="train: drop each non-global view with this probability"
)
p.add_argument("--epochs", type=int, default=15)
p.add_argument("--patience", type=int, default=3)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-4, help="LoRA")
p.add_argument("--lr_new", type=float, default=2e-4, help="our modules")
p.add_argument("--clip", type=float, default=1.0, help="gradient norm clip")
p.add_argument("--rank", type=int, default=16)
p.add_argument("--frac", type=float, default=1.0, help="learning curve: fraction of training pairs")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tok", default="")
p.add_argument("--limit", type=int, default=0, help="smoke test: rows per split")
p.add_argument("--img_lora", action="store_true")
p.add_argument("--images", default="data/semart336/Images", help="image dir for --img_lora")
p.add_argument("--workers", type=int, default=4)
p.add_argument(
    "--hard_key", default="", help="hard-negative batches by this field, e.g. author or school+timeframe"
)
p.add_argument("--hard_chunk", type=int, default=4)
p.add_argument("--local_loss", type=float, default=0.0)
p.add_argument("--local_weighted", action="store_true")
p.add_argument(
    "--viz",
    default="",
    help="qualitative: best.pt of an E4 run; dump sentence weights and sentence-view cosines for --viz_q, no training",
)
p.add_argument("--viz_q", default="", help="comma-separated test indices")
p.add_argument(
    "--dump",
    default="",
    help="re-ranker: best.pt of a run; save its stage-1 features and candidate lists to <out>/stage1.pt, no training",
)
p.add_argument("--dump_k", type=int, default=64)
a = p.parse_args()
assert not a.local or (a.text == "sent" and a.image == "tiles"), "--local needs --text sent --image tiles"
od = f"{a.out}/seed{a.seed}"
os.makedirs(od, exist_ok=True)
if not (a.viz or a.dump):
    json.dump(vars(a), open(f"{od}/args.json", "w"), indent=1)
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda")
torch.manual_seed(a.seed)
np.random.seed(a.seed)
rd = lambda s: pd.read_csv(f"{a.data}/semart_{s}.csv", sep="\t", encoding="latin1")
D = {s: rd(s) for s in ["train", "val", "test"]}
X = {s: torch.load(f"{a.feats}/tiles_{s}.pt").float() for s in D}
if a.limit:
    D, X = {s: d.head(a.limit) for s, d in D.items()}, {s: x[: a.limit] for s, x in X.items()}
assert all(len(D[s]) == len(X[s]) for s in D), "feature cache does not match the CSVs"
if a.frac < 1:
    keep = np.sort(
        np.random.RandomState(a.seed).permutation(len(D["train"]))[: round(a.frac * len(D["train"]))]
    )
    D["train"], X["train"] = D["train"].iloc[keep].reset_index(drop=True), X["train"][keep]
rare = (D["test"].AUTHOR.map(rd("train").AUTHOR.value_counts()).fillna(0) < 30).to_numpy()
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


def mask(text, author):  # identical to zeroshot.py
    parts = {q for q in re.split(r"[\s,()'.-]+", str(author)) if len(q) >= 3 and q.lower() not in PART}
    for q in sorted(parts, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(q)}\b", "the artist", text, flags=re.I)
    return text


sents = lambda t: [s for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"(])', t.strip()) if len(s) > 2] or [
    t
]  # as zeroshot.py
MAXS = 16
tok = CLIPTokenizer.from_pretrained(a.tok or "openai/clip-vit-large-patch14")
_t = tok("a portrait of an old man")["input_ids"]
assert len(set(_t)) > 4 and tok.eos_token_id == 49407, f"broken tokenizer: {_t}"


def tokens(
    d, masked
):  # -> ids [n_seg, 77], attention [n_seg, 77], owner [n_seg] (text index), position [n_seg]
    T_ = [mask(t, au) if masked else t for t, au in zip(d.DESCRIPTION.astype(str), d.AUTHOR)]
    seg = [[t] for t in T_] if a.text == "trunc" else [sents(t)[:MAXS] for t in T_]
    b = tok(
        [s for g in seg for s in g], padding="max_length", truncation=True, max_length=77, return_tensors="pt"
    )
    return (
        b["input_ids"],
        b["attention_mask"],
        torch.tensor(np.repeat(np.arange(len(seg)), [len(g) for g in seg])),
        torch.tensor([k for g in seg for k in range(len(g))]),
    )


TOK = {s: tokens(d, True) for s, d in D.items()}
TOK["test_raw"] = tokens(D["test"], False)
start = {
    s: torch.cat(
        [
            torch.zeros(1, dtype=torch.long),
            torch.bincount(t[2], minlength=len(D[s.replace("_raw", "")])).cumsum(0),
        ]
    )
    for s, t in TOK.items()
}


def segs(key, idx):  # segments of texts idx (in that order), owner renumbered 0..len(idx)-1
    ids, am, own, pos = TOK[key]
    st = start[key]
    sel = torch.cat([torch.arange(st[i], st[i + 1]) for i in idx.tolist()])
    owner = torch.repeat_interleave(torch.arange(len(idx)), st[idx + 1] - st[idx])
    L = int(am[sel].sum(1).max())
    return (
        ids[sel, :L],
        am[sel, :L],
        owner,
        pos[sel],
    )  # pad = eos (49407) in CLIP, so cutting padding keeps pooling right


alpha = {k: float(v) for k, v in (kv.split("=") for kv in a.alpha.split(","))}
codes = {f: torch.tensor(pd.factorize(D["train"][f.upper()].astype(str))[0]) for f in alpha}


class LoRA(nn.Module):
    def __init__(s, base, r):
        super().__init__()
        s.base = base
        s.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        s.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(s, x):
        return s.base(x) + x @ s.A.t() @ s.B.t()


class Aggregator(nn.Module):  # 800,001 parameters
    def __init__(s, e=768):
        super().__init__()
        s.pos = nn.Parameter(torch.zeros(MAXS, e))
        s.score = nn.Sequential(nn.Linear(e, 256), nn.GELU(), nn.Linear(256, 1))
        s.lin = nn.Linear(e, e)
        for l in (s.score[2], s.lin):
            nn.init.zeros_(l.weight)
            nn.init.zeros_(l.bias)

    def forward(s, E, owner, pos, n):  # E [n_seg, 768] normalised sentence embeddings -> [n, 768]
        h = E + s.pos[pos]
        sc = s.score(h).squeeze(-1).float()
        w = torch.exp(
            sc
            - torch.zeros(n, device=sc.device).index_reduce_(0, owner, sc, "amax", include_self=False)[owner]
        )
        w = w / torch.zeros(n, device=w.device).index_add_(0, owner, w)[owner]
        s.last_w = w  # per-sentence weight, sums to 1 per text
        g = torch.zeros(n, h.shape[1], device=h.device).index_add_(0, owner, w[:, None] * h.float())
        return g + s.lin(g)


class TileTransformer(nn.Module):  # 1,980,160 parameters at d 256, FFN 1024
    def __init__(s, d, ffn, e=768):
        super().__init__()
        s.inp, s.out = nn.Linear(e, d), nn.Linear(d, e)
        nn.init.zeros_(s.out.weight)
        nn.init.zeros_(s.out.bias)
        s.pos, s.scale, s.cls = (
            nn.Parameter(torch.randn(21, d) * 0.02),
            nn.Parameter(torch.randn(3, d) * 0.02),
            nn.Parameter(torch.randn(1, 1, d) * 0.02),
        )
        s.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 8, ffn, 0.1, "gelu", batch_first=True, norm_first=True),
            2,
            enable_nested_tensor=False,
        )
        s.register_buffer("sid", torch.tensor([0] + [1] * 4 + [2] * 16), persistent=False)

    def forward(s, x, drop=0.0):  # x [B, 21, 768] normalised views -> painting [B, 768], views [B, 21, 768]
        z = torch.cat([s.cls.expand(len(x), -1, -1), s.inp(x) + s.pos + s.scale[s.sid]], 1)
        pad = torch.zeros(len(x), 22, dtype=torch.bool, device=x.device)
        if drop > 0:
            pad[:, 2:] = torch.rand(len(x), 20, device=x.device) < drop  # never the [CLS] or the global view
        o = s.out(s.enc(z, src_key_padding_mask=pad))
        return x[:, 0] + o[:, 0], x + o[:, 1:]


class Head(nn.Module):  # 393,730 parameters
    def __init__(s, e=768):
        super().__init__()
        s.ps, s.pt = nn.Linear(e, 256), nn.Linear(e, 256)
        s.mix = nn.Parameter(torch.tensor(-2.0))

    def local(
        s, Es, owner, n, V, w=None
    ):  # Es [n_seg, 768] sentences, V [m, 21, 768] views -> [n texts, m images]; w: sentence weights
        a_ = F.normalize(s.ps(Es).float(), dim=-1)
        b_ = F.normalize(s.pt(V).float(), dim=-1)
        best = torch.einsum("kd,mtd->kmt", a_, b_).amax(-1)  # [n_seg, m]
        if w is not None:
            return torch.zeros(n, best.shape[1], device=best.device).index_add_(0, owner, w[:, None] * best)
        cnt = torch.zeros(n, device=best.device).index_add_(
            0, owner, torch.ones_like(owner, dtype=torch.float)
        )
        return torch.zeros(n, best.shape[1], device=best.device).index_add_(0, owner, best) / cnt[:, None]


tm = CLIPTextModelWithProjection.from_pretrained("openai/clip-vit-large-patch14")
txt, tproj = tm.text_model, tm.text_projection
logit_scale = nn.Parameter(torch.tensor(math.log(100.0)))  # pretrained CLIP's learned value (scale 100)
for q in tm.parameters():
    q.requires_grad = False
for L in txt.encoder.layers:
    L.self_attn.q_proj = LoRA(L.self_attn.q_proj, a.rank)
    L.self_attn.v_proj = LoRA(L.self_attn.v_proj, a.rank)
tm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
mods = nn.ModuleDict({"txt": txt, "tproj": tproj})
if a.text == "sent":
    mods["agg"] = Aggregator()
if a.image == "tiles":
    mods["tiles"] = TileTransformer(a.d, a.ffn)
if a.local:
    mods["head"] = Head()
if a.img_lora:
    vm = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-large-patch14")
    for q in vm.parameters():
        q.requires_grad = False
    for L in vm.vision_model.encoder.layers:
        L.self_attn.q_proj = LoRA(L.self_attn.q_proj, a.rank)
        L.self_attn.v_proj = LoRA(L.self_attn.v_proj, a.rank)
    vm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    mods["vis"], mods["vproj"] = vm.vision_model, vm.visual_projection
mods = mods.to(dev)
logit_scale = nn.Parameter(logit_scale.data.to(dev))
lora_p = [q for k in ("txt", "vis") if k in mods for q in mods[k].parameters() if q.requires_grad]
mix_p = [mods["head"].mix] if a.local else []
new_p = [
    q
    for k, m_ in mods.items()
    if k not in ("txt", "tproj", "vis", "vproj")
    for q in m_.parameters()
    if all(q is not r for r in mix_p)
]
counts = {k: sum(q.numel() for q in m_.parameters() if q.requires_grad) for k, m_ in mods.items()}
print("trainable", counts, "total", sum(counts.values()) + 1, flush=True)
nrm = lambda x: F.normalize(x.float(), dim=-1)


def text_side(key, idx):  # -> text embedding [n, 768], sentence embeddings, owner (for the local head)
    ids, am, owner, pos = segs(key, idx)
    owner, pos = owner.to(dev), pos.to(dev)
    with torch.autocast(**amp):
        E = nrm(tproj(txt(input_ids=ids.to(dev), attention_mask=am.to(dev)).pooler_output))
    v = E if a.text == "trunc" else mods["agg"](E, owner, pos, len(idx))
    return nrm(v), E, owner


MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
BIC = T.InterpolationMode.BICUBIC
train_tf = T.Compose(
    [T.RandomResizedCrop(224, scale=(0.5, 1.0), interpolation=BIC), T.ToTensor(), T.Normalize(MEAN, STD)]
)
eval_tf = T.Compose(
    [T.Resize(224, interpolation=BIC), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)]
)


class Pix(Dataset):
    def __init__(s, split, tf):
        s.f, s.tf = D[split].IMAGE_FILE.tolist(), tf

    def __len__(s):
        return len(s.f)

    def __getitem__(s, i):
        return s.tf(Image.open(f"{a.images}/{s.f[i]}").convert("RGB")), i


def glob(px):  # pixels [B, 3, 224, 224] -> normalised global view through the LoRA image tower
    with torch.autocast(**amp):
        return nrm(mods["vproj"](mods["vis"](pixel_values=px.to(dev)).pooler_output))


def image_side(
    x, drop=0.0, g=None
):  # x [B, 21, 768] -> painting embedding [B, 768], views [B, 21, 768]; g replaces the cached global view
    x = nrm(x.to(dev))
    if g is not None:
        x = torch.cat([g[:, None], x[:, 1:]], 1)
    if a.image == "global":
        return x[:, 0], x
    with torch.autocast(**amp):
        u, V = mods["tiles"](x, drop)
    return nrm(u), V.float()


def score(v, E, owner, u, V):  # texts x images
    S = v @ u.T
    if not a.local:
        return S
    Lc = mods["head"].local(E, owner, len(v), V, mods["agg"].last_w if a.local_weighted else None)
    score.last_local = Lc
    w = torch.sigmoid(mods["head"].mix)
    return (1 - w) * S + w * Lc


if (
    a.viz
):  # per query: its masked sentences, aggregator weight of each, cosine of each sentence with its own painting's 21 views
    st = torch.load(a.viz, map_location="cpu")
    mods.load_state_dict(st["mods"], strict=False)
    mods.eval()
    out = []
    qs = range(len(D["test"])) if a.viz_q == "all" else [int(i) for i in a.viz_q.split(",")]
    for q in torch.tensor(list(qs)).split(64):
        with torch.no_grad():
            u, V = image_side(X["test"][q])
            v, E, owner = text_side("test", q)
            pos = segs("test", q)[3].to(dev)
            sc = mods["agg"].score(E + mods["agg"].pos[pos]).squeeze(-1).float().cpu()
            self_s = score(v, E, owner, u, V).diag().cpu()
            sim = torch.einsum(
                "kd,ktd->kt",
                F.normalize(mods["head"].ps(E).float(), dim=-1),
                F.normalize(mods["head"].pt(V).float(), dim=-1)[owner],
            ).cpu()
        for j, i in enumerate(q.tolist()):
            k = (owner == j).cpu()
            r = D["test"].iloc[i]
            out.append(
                {
                    "test_idx": i,
                    "file": r.IMAGE_FILE,
                    "author": r.AUTHOR,
                    "title": r.TITLE,
                    "sentences": sents(mask(str(r.DESCRIPTION), r.AUTHOR))[:MAXS],
                    "weight": torch.softmax(sc[k], 0).tolist(),
                    "view_cos": sim[k].tolist(),
                    "self_score": self_s[j].item(),
                }
            )
    json.dump(out, open(f"{od}/viz.json", "w"), indent=1)
    print("wrote", f"{od}/viz.json")
    raise SystemExit
if (
    a.dump
):  # stage 1 for rerank.py, masked text: per split sentence embeddings (padded to MAXS), text and painting vectors, views
    # after the tile Transformer, and the stage-1 scores (val/test: full matrix; train: top dump_k per text and per image,
    # with their scores, plus each true pair's score)
    st = torch.load(a.dump, map_location="cpu")
    mods.load_state_dict(st["mods"], strict=False)
    mods.eval()
    out = {"scale": st["logit_scale"].exp().clamp(max=100).item()}
    for split in ["train", "val", "test"]:
        n = len(D[split])
        K = min(a.dump_k, n)
        U, VV, T, M, Tv, rows, rv, dg = (
            [],
            [],
            torch.zeros(n, MAXS, 768, dtype=torch.half),
            torch.zeros(n, MAXS, dtype=torch.bool),
            [],
            [],
            [],
            [],
        )
        cv, ci = torch.full((n, K), -1e9, device=dev), torch.zeros(n, K, dtype=torch.long, device=dev)
        with torch.no_grad():
            for i in range(0, n, 256):
                u, V = image_side(X[split][i : i + 256])
                U.append(u)
                VV.append(V)
            U, VV = torch.cat(U), torch.cat(VV)
            for i in range(0, n, 32):
                idx = torch.arange(i, min(n, i + 32))
                v, E, owner = text_side(split, idx)
                pos = segs(split, idx)[3]
                S = score(v, E, owner, U, VV)
                T[idx[owner.cpu()], pos] = E.half().cpu()
                M[idx[owner.cpu()], pos] = True
                Tv.append(v.half().cpu())
                if split == "train":
                    tk = S.topk(K, dim=1)
                    rows.append(tk.indices.cpu())
                    rv.append(tk.values.cpu())
                    dg.append(S[torch.arange(len(idx)), idx.to(dev)].cpu())
                    v2, j2 = torch.cat([cv, S.T], 1).topk(K, dim=1)
                    ci = torch.gather(torch.cat([ci, idx.to(dev).expand(n, -1)], 1), 1, j2)
                    cv = v2
                else:
                    rows.append(S.cpu())
        r = {"sent": T, "sent_mask": M, "v": torch.cat(Tv), "u": U.half().cpu(), "V": VV.half().cpu()}
        if split == "train":
            r |= {
                "top_t2i": torch.cat(rows),
                "top_t2i_s": torch.cat(rv),
                "top_i2t": ci.cpu(),
                "top_i2t_s": cv.cpu(),
                "diag": torch.cat(dg),
            }
        else:
            r["S"] = torch.cat(rows)
        out[split] = r
        print(split, {k: tuple(x.shape) for k, x in r.items()}, flush=True)
    torch.save(out, f"{a.out}/stage1.pt")
    print("wrote", f"{a.out}/stage1.pt")
    raise SystemExit


@torch.no_grad()
def evaluate(split, tkey):
    mods.eval()
    n = len(D[split])
    U, VV = [], []
    G = (
        torch.cat(
            [glob(px) for px, _ in DataLoader(Pix(split, eval_tf), batch_size=128, num_workers=a.workers)]
        )
        if a.img_lora
        else None
    )
    for i in range(0, n, 256):
        u, V = image_side(X[split][i : i + 256], g=None if G is None else G[i : i + 256])
        U.append(u)
        VV.append(V)
    U, VV = torch.cat(U), torch.cat(VV)
    S = []
    for i in range(0, n, 128):
        idx = torch.arange(i, min(n, i + 128))
        v, E, owner = text_side(tkey, idx)
        S.append(score(v, E, owner, U, VV).cpu())
    return torch.cat(S)


def ranks(S):
    return (S >= S.diag()[:, None]).sum(1).numpy()  # ties count against the query (pessimistic)


def metrics(r):
    return {
        "R@1": (r <= 1).mean() * 100,
        "R@5": (r <= 5).mean() * 100,
        "R@10": (r <= 10).mean() * 100,
        "MedR": float(np.median(r)),
    }


def summary(S):
    ti, it = metrics(ranks(S)), metrics(ranks(S.T))
    return ti, it, sum(ti[k] + it[k] for k in ["R@1", "R@5", "R@10"])


def targets(idx):  # soft targets q [B, B] (rows sum to 1, symmetric before normalisation)
    Q = torch.eye(len(idx))
    if a.eps > 0:
        M = sum(w * (codes[f][idx][:, None] == codes[f][idx][None]).float() for f, w in alpha.items())
        Q = Q + a.eps * M * (1 - torch.eye(len(idx)))
    return (Q / Q.sum(1, keepdim=True)).to(dev)


opt = torch.optim.AdamW(
    [
        {"params": lora_p, "lr": a.lr, "weight_decay": 0.01},
        {"params": new_p, "lr": a.lr_new, "weight_decay": 0.01},
        {"params": [logit_scale], "lr": a.lr, "weight_decay": 0},
        {"params": mix_p, "lr": 1e-2, "weight_decay": 0},
    ]
)  # one scalar: needs a larger step
ntr = len(D["train"])
nb = ntr // a.bs if ntr >= a.bs else 1
steps, warm = a.epochs * nb, nb
sched = torch.optim.lr_scheduler.LambdaLR(
    opt,
    lambda s: (
        (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
    ),
)
hard = None
if a.hard_key:
    hard = pd.factorize(
        D["train"][[f.upper() for f in a.hard_key.split("+")]].astype(str).agg("|".join, axis=1)
    )[0]


def epoch_batches():  # list of nb index tensors; with --hard_key, chunks of hard_chunk same-key paintings, chunks shuffled
    if hard is None:
        perm = torch.randperm(ntr)
    else:
        r = np.random.permutation(ntr)
        o = r[
            np.argsort(np.random.permutation(hard.max() + 1)[hard[r]], kind="stable")
        ]  # grouped by key, random order
        ch = [o[i : i + a.hard_chunk] for i in range(0, ntr, a.hard_chunk)]
        perm = torch.from_numpy(np.concatenate([ch[k] for k in np.random.permutation(len(ch))]))
    return [perm[b * a.bs : (b + 1) * a.bs] for b in range(nb)] if ntr >= a.bs else [perm]


def same_key_share(idx):  # share of batch items with a same-author partner in the batch (diagnostic)
    c = codes["author"][idx]
    return ((c[:, None] == c[None]).sum(1) > 1).float().mean().item()


trainable_state = lambda: {
    "mods": {k: v.detach().cpu().clone() for k, v in mods.named_parameters() if v.requires_grad},
    "logit_scale": logit_scale.detach().cpu().clone(),
}
ti, it, rs = summary(evaluate("val", "val"))
hist = [{"epoch": 0, "val_rsum": rs, "val_t2i": ti, "val_i2t": it}]
print("epoch 0 (init) val", round(rs, 1), ti, it, flush=True)
best, bad, t0 = rs, 0, time.time()
torch.save(trainable_state(), f"{od}/best.pt")
for ep in range(1, a.epochs + 1):
    mods.train()
    tot, diag, same = 0, 0, 0
    B = epoch_batches()
    it_ = (
        DataLoader(Pix("train", train_tf), batch_sampler=B, num_workers=a.workers)
        if a.img_lora
        else ((None, b) for b in B)
    )
    for px, idx in it_:
        v, E, owner = text_side("train", idx)
        u, V = image_side(X["train"][idx], a.tile_drop, None if px is None else glob(px))
        same += same_key_share(idx)
        lg = logit_scale.exp().clamp(max=100) * score(v, E, owner, u, V).T  # images x texts
        Q = targets(idx)
        loss = (-(Q * F.log_softmax(lg, 1)).sum(1).mean() - (Q * F.log_softmax(lg.T, 1)).sum(1).mean()) / 2
        if a.local_loss > 0:
            ll = logit_scale.exp().clamp(max=100) * score.last_local
            y = torch.arange(len(idx), device=dev)
            loss = loss + a.local_loss * (F.cross_entropy(ll, y) + F.cross_entropy(ll.T, y)) / 2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_p + new_p + mix_p + [logit_scale], a.clip)
        opt.step()
        sched.step()
        tot += loss.item()
        diag += Q.diag().mean().item()
    ti, it, rs = summary(evaluate("val", "val"))
    h = {
        "epoch": ep,
        "loss": tot / nb,
        "target_diag": diag / nb,
        "same_author_share": same / nb,
        "val_rsum": rs,
        "val_t2i": ti,
        "val_i2t": it,
        "scale": logit_scale.exp().item(),
        "min": (time.time() - t0) / 60,
    }
    if a.local:
        h["mix"] = torch.sigmoid(mods["head"].mix).item()
    hist.append(h)
    json.dump(hist, open(f"{od}/history.json", "w"), indent=1)
    print(
        f'epoch {ep} loss {tot / nb:.3f} val rsum {rs:.1f} t2i R@1 {ti["R@1"]:.1f} R@10 {ti["R@10"]:.1f} i2t R@1 {it["R@1"]:.1f} R@10 {it["R@10"]:.1f} '
        f'diag target {diag / nb:.3f} same-author {same / nb:.2f}{" mix %.3f" % h["mix"] if a.local else ""} ({(time.time() - t0) / 60:.1f} min)',
        flush=True,
    )
    if rs > best + 0.1:
        best, bad = rs, 0
        torch.save(trainable_state(), f"{od}/best.pt")
    else:
        bad += 1
        if bad >= a.patience:
            break
st = torch.load(f"{od}/best.pt")
mods.load_state_dict(st["mods"], strict=False)
logit_scale.data = st["logit_scale"].to(dev)
best_ep = max(hist, key=lambda h: h["val_rsum"])["epoch"]
rows = []
for tkey, name in [("test", "masked"), ("test_raw", "raw")]:
    S = evaluate("test", tkey)
    torch.save(S, f"{od}/test_scores_{name}.pt")
    for d, M in [("text->image", S), ("image->text", S.T)]:
        r = ranks(M)
        rows += [
            {"text": name, "direction": d, "subset": "all", **metrics(r)},
            {"text": name, "direction": d, "subset": f"rare ({rare.sum()})", **metrics(r[rare])},
        ]
R = pd.DataFrame(rows).assign(best_epoch=best_ep)
R.to_csv(f"{od}/test.csv", index=False)
print(R.round(1).to_string(index=False))
open(f"{od}/DONE", "w").write("ok")
