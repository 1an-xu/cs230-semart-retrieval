# Proposal baseline B3: CLIP ViT-L/14 fine-tuned for SemArt text<->image retrieval with the standard recipe.
# LoRA (rank 16) on q/v of all 24 vision and 12 text layers, learnable temperature, symmetric InfoNCE over the batch;
# one global view (RandomResizedCrop 224, scale 0.5-1, no flip: descriptions say "on the left"); description with
# artist names masked (same masking as zeroshot.py), CLIP tokenizer truncation at 77 tokens. AdamW, 1-epoch linear
# warmup then cosine; epoch chosen on val rsum (R@1+R@5+R@10, both directions, masked text); test run once with the
# best epoch, on masked and raw text, without and with train-mean modality centring (as centre_train.py).
# --add_title prepends the painting's title to every description (comment + title, as the SemArt paper).
# --add_rewrite t prepends an LLM rewrite of each description (path template with {split}), as train_ours.py does.
# --keep_names trains and selects the epoch on raw text (artist names kept); test reports masked and raw.
# Usage: ft_retrieval.py --data <packed SemArt dir> --out <dir> [--epochs 12 --bs 128 --seed 0 --frac 0.5 --limit N]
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
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from transformers import CLIPModel, CLIPTokenizer

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--epochs", type=int, default=12)
p.add_argument("--patience", type=int, default=3)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--rank", type=int, default=16)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tok", default="", help="local CLIP tokenizer dir (vocab.json, merges.txt, ...)")
p.add_argument("--workers", type=int, default=4)
p.add_argument("--limit", type=int, default=0, help="smoke test: rows per split")
p.add_argument("--add_title", action="store_true", help="prepend the painting title to every description")
p.add_argument(
    "--add_rewrite", default="", help="path template with {split}: JSON list of rewrites per split"
)
p.add_argument("--keep_names", action="store_true", help="train/val on raw text (names kept)")
p.add_argument(
    "--eval_sent", default="", help="sentence-level test: best.pt of a run, or 'frozen' for B1; no training"
)
p.add_argument("--sent_queries", default="", help="queries from tools/sentence_queries.py")
p.add_argument(
    "--frac",
    type=float,
    default=1.0,
    help="learning curve: fraction of training pairs (same subset as train_ours.py)",
)
a = p.parse_args()
od = f"{a.out}/seed{a.seed}"
os.makedirs(od, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda")
torch.manual_seed(a.seed)
np.random.seed(a.seed)
rd = lambda s: pd.read_csv(f"{a.data}/semart_{s}.csv", sep="\t", encoding="latin1")
D = {s: rd(s) for s in ["train", "val", "test"]}
if a.add_rewrite:  # rewrite first; with --add_title the title then comes before it
    for s_, d in D.items():
        _rw = json.load(open(a.add_rewrite.format(split=s_)))
        assert len(_rw) == len(d), f"--add_rewrite {s_}: {len(_rw)} rewrites for {len(d)} rows"
        d["DESCRIPTION"] = [
            str(r).strip().rstrip(".") + ". " + str(o) for r, o in zip(_rw, d.DESCRIPTION.astype(str))
        ]
if a.add_title:  # the painting's title as the description's first sentence, as the SemArt paper's text input
    for d in D.values():
        d["DESCRIPTION"] = d.TITLE.astype(str).str.strip().str.rstrip(".") + ". " + d.DESCRIPTION.astype(str)
if a.limit:
    D = {s: d.head(a.limit) for s, d in D.items()}
if a.frac < 1:
    D["train"] = (
        D["train"]
        .iloc[
            np.sort(
                np.random.RandomState(a.seed).permutation(len(D["train"]))[: round(a.frac * len(D["train"]))]
            )
        ]
        .reset_index(drop=True)
    )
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


tok = CLIPTokenizer.from_pretrained(a.tok or "openai/clip-vit-large-patch14")
_t = tok("a portrait of an old man")["input_ids"]
assert len(set(_t)) > 4 and tok.eos_token_id == 49407, f"broken tokenizer: {_t}"


def tokens(d, masked):
    T_ = [mask(t, au) if masked else t for t, au in zip(d.DESCRIPTION.astype(str), d.AUTHOR)]
    b = tok(T_, padding="max_length", truncation=True, max_length=77, return_tensors="pt")
    return b["input_ids"], b["attention_mask"]


TOK = {s: tokens(d, s == "test" or not a.keep_names) for s, d in D.items()}  # test: always masked
TOK["test_raw"] = tokens(D["test"], False)
MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
BIC = T.InterpolationMode.BICUBIC
norm = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
train_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0), interpolation=BIC), norm])
eval_tf = T.Compose([T.Resize(224, interpolation=BIC), T.CenterCrop(224), norm])


class DS(Dataset):
    def __init__(s, d, tf):
        s.f, s.tf = d.IMAGE_FILE.tolist(), tf

    def __len__(s):
        return len(s.f)

    def __getitem__(s, i):
        return s.tf(Image.open(f"{a.data}/Images/{s.f[i]}").convert("RGB")), i


class LoRA(nn.Module):
    def __init__(s, base, r):
        super().__init__()
        s.base = base
        s.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        s.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(s, x):
        return s.base(x) + x @ s.A.t() @ s.B.t()


m = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
for q in m.parameters():
    q.requires_grad = False
for L in list(m.vision_model.encoder.layers) + list(m.text_model.encoder.layers):
    L.self_attn.q_proj = LoRA(L.self_attn.q_proj, a.rank)
    L.self_attn.v_proj = LoRA(L.self_attn.v_proj, a.rank)
m.logit_scale.requires_grad = True
m = m.to(dev)
m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
train_p = [q for q in m.parameters() if q.requires_grad]
print("trainable", sum(q.numel() for q in train_p), flush=True)
nrm = lambda x: F.normalize(x.float(), dim=-1)
img_emb = lambda x: nrm(m.visual_projection(m.vision_model(pixel_values=x).pooler_output))
txt_emb = lambda ids, am: nrm(m.text_projection(m.text_model(input_ids=ids, attention_mask=am).pooler_output))


@torch.no_grad()
def encode(split, tkey):
    m.eval()
    I = []
    for x, _ in DataLoader(DS(D[split], eval_tf), batch_size=128, num_workers=a.workers):
        with torch.autocast(**amp):
            I.append(img_emb(x.to(dev)).cpu())
    ids, am = TOK[tkey]
    Tx = []
    for i in range(0, len(ids), 256):
        with torch.autocast(**amp):
            Tx.append(txt_emb(ids[i : i + 256].to(dev), am[i : i + 256].to(dev)).cpu())
    return torch.cat(I), torch.cat(Tx)


def ranks(S):
    return (S >= S.diag()[:, None]).sum(1).numpy()  # ties count against the query (pessimistic)


def metrics(r):
    return {
        "R@1": (r <= 1).mean() * 100,
        "R@5": (r <= 5).mean() * 100,
        "R@10": (r <= 10).mean() * 100,
        "MedR": float(np.median(r)),
    }


def evaluate(I, Tx):
    S = Tx @ I.T
    ti, it = metrics(ranks(S)), metrics(ranks(S.T))
    return ti, it, sum(ti[k] + it[k] for k in ["R@1", "R@5", "R@10"])


if (
    a.eval_sent
):  # each labelled test sentence is its own text -> image query; rank of its painting among the test set
    if a.eval_sent != "frozen":
        m.load_state_dict(torch.load(a.eval_sent), strict=False)
    Q = json.load(open(a.sent_queries))
    truth = torch.tensor([q["test_idx"] for q in Q])
    # tokens from the start of the masked description to the end of the sentence: inside CLIP's first 77 or not
    desc = {
        i: mask(str(D["test"].DESCRIPTION.iloc[i]), D["test"].AUTHOR.iloc[i]) for i in set(truth.tolist())
    }
    end_tok = [len(tok(desc[q["test_idx"]][: q["char_start"]] + " " + q["text"])["input_ids"]) for q in Q]
    I, _ = encode("test", "test")
    b = tok([q["text"] for q in Q], padding="max_length", truncation=True, max_length=77, return_tensors="pt")
    Tq = []
    with torch.no_grad():
        for i in range(0, len(Q), 256):
            with torch.autocast(**amp):
                Tq.append(
                    txt_emb(
                        b["input_ids"][i : i + 256].to(dev), b["attention_mask"][i : i + 256].to(dev)
                    ).cpu()
                )
    S = torch.cat(Tq).float() @ I.float().T
    rank = (S >= S[torch.arange(len(Q)), truth][:, None]).sum(1).tolist()
    pd.DataFrame(
        {
            "test_idx": truth.tolist(),
            "type": [q["type"] for q in Q],
            "end_token": end_tok,
            "rank_first": rank,
            "rank_original": rank,
        }
    ).to_csv(f"{od}/sent_eval.csv", index=False)
    print("wrote", f"{od}/sent_eval.csv")
    raise SystemExit

opt = torch.optim.AdamW(
    [
        {"params": [q for q in train_p if q is not m.logit_scale], "weight_decay": 0.01},
        {"params": [m.logit_scale], "weight_decay": 0},
    ],
    lr=a.lr,
)
tl = DataLoader(
    DS(D["train"], train_tf), batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True
)
steps, warm = a.epochs * len(tl), len(tl)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt,
    lambda s: (
        (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
    ),
)
ti, it, rs = evaluate(*encode("val", "val"))
hist = [{"epoch": 0, "val_rsum": rs, "val_t2i": ti, "val_i2t": it}]
print("epoch 0 (frozen) val", round(rs, 1), ti, it, flush=True)
best, bad, t0 = rs, 0, time.time()
trainable_state = lambda: {k: v.detach().cpu().clone() for k, v in m.named_parameters() if v.requires_grad}
torch.save(trainable_state(), f"{od}/best.pt")
for ep in range(1, a.epochs + 1):
    m.train()
    tot = 0
    for x, idx in tl:
        ids, am = TOK["train"][0][idx].to(dev), TOK["train"][1][idx].to(dev)
        with torch.autocast(**amp):
            u, v = img_emb(x.to(dev)), txt_emb(ids, am)
            lg = m.logit_scale.exp().clamp(max=100) * u @ v.t()
            y = torch.arange(len(u), device=dev)
            loss = (F.cross_entropy(lg, y) + F.cross_entropy(lg.t(), y)) / 2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        tot += loss.item()
    ti, it, rs = evaluate(*encode("val", "val"))
    hist.append(
        {
            "epoch": ep,
            "loss": tot / len(tl),
            "val_rsum": rs,
            "val_t2i": ti,
            "val_i2t": it,
            "scale": m.logit_scale.exp().item(),
            "min": (time.time() - t0) / 60,
        }
    )
    print(
        f'epoch {ep} loss {tot / len(tl):.3f} val rsum {rs:.1f} t2i R@1 {ti["R@1"]:.1f} R@10 {ti["R@10"]:.1f} i2t R@1 {it["R@1"]:.1f} R@10 {it["R@10"]:.1f} ({(time.time() - t0) / 60:.0f} min)',
        flush=True,
    )
    json.dump(hist, open(f"{od}/history.json", "w"), indent=1)
    if rs > best + 0.1:
        best, bad = rs, 0
        torch.save(trainable_state(), f"{od}/best.pt")
    else:
        bad += 1
        if bad >= a.patience:
            break
m.load_state_dict(torch.load(f"{od}/best.pt"), strict=False)
best_ep = max(hist, key=lambda h: h["val_rsum"])["epoch"]
Itr, Ttr = encode("train", "train")
rows = []
for tkey, name in [("test", "masked"), ("test_raw", "raw")]:
    I, Tx = encode("test", tkey)
    for cen in ["none", "train means"]:
        Ix, Tc = (I, Tx) if cen == "none" else (nrm(I - Itr.mean(0)), nrm(Tx - Ttr.mean(0)))
        ti, it, _ = evaluate(Ix, Tc)
        rows += [
            {"text": name, "centring": cen, "direction": "text->image", **ti},
            {"text": name, "centring": cen, "direction": "image->text", **it},
        ]
    torch.save({"I": I, "T": Tx}, f"{od}/test_emb_{name}.pt")
R = pd.DataFrame(rows).assign(best_epoch=best_ep)
R.to_csv(f"{od}/test.csv", index=False)
print(R.round(1).to_string(index=False))
open(f"{od}/DONE", "w").write("ok")
