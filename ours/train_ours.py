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
# --mine k        model-mined hard negatives: at the start of every epoch the current model scores all training texts
#                   against all training paintings (global score), and each text's top k confusions become its
#                   neighbours; batches are built from groups of --hard_chunk paintings (an anchor plus its first unused
#                   neighbours), each painting once per epoch. Neighbours with the same author and title as the anchor
#                   (versions of one work) are skipped, as they are not true negatives.
#   --mine_frac f   share of the epoch's paintings placed in mined groups; the rest are filled in random order (1 = all)
#   --mine_sample   draw each group's neighbours at random from the anchor's k, instead of taking the closest first
#   --mine_strict   also skip neighbours by the same author of the same type, and neighbours whose title shares at
#                   least half of its words with the anchor's (copies and versions with reworded titles)
# --hard_key f    metadata hard negatives: each batch is made of chunks of --hard_chunk paintings sharing field(s) f
#                   ('author', or 'school+timeframe'), so look-alike paintings meet in the same batch; 1 epoch = 1 pass.
# --local_loss l  auxiliary symmetric InfoNCE on the local (sentence-tile) score alone, weight l: the head otherwise only
#                   learns through its ~0.1 share of the mixed score.
# --local_weighted the local score averages sentences with the aggregator's weights instead of uniformly, so context
#                   sentences (biography, history) count less in sentence-tile matching.
# --view_bias      matching head: a learned score offset per view slot (21 grid views), zero-initialised, added
#                   to every sentence-view cosine before the max over views.
# --local_center   subtract each text's mean sentence-view score before the max over views, so one view cannot
#                   be every sentence's best match (interference subtraction, as in token activation maps).
# --split v2       sentence splitter that restores missing spaces after full stops and keeps abbreviations whole
# --agg_layers k   k Transformer layers across the sentences of a description before the aggregator scores them
# --tile_arch pool attention pooling over the views (as the aggregator over sentences) instead of the Transformer;
#                   views are not contextualised, the pooled vector is added to the global view.
# --add_title      prepend the painting's title as the first sentence of every description (all splits), as the
#                   SemArt paper's text input (comment + title); masking, when on, also applies to it.
# --keep_names     train and select epochs on raw text (artist names kept, as in prior SemArt work); test still
#                   reports both masked and raw text.
# --phrases        the local head matches phrases (sentences cut at clause and attribute words, text.phrases)
#                   to views; the aggregator still pools whole sentences for the global score.
# --coarse         grid views limited to the global view + 2x2 (the 4x4 tiles are dropped)
# --regions dir    global + 2x2 + up to 10 detected boxes per painting (ours/detect_regions.py, cache_regions.py);
#                   boxes get a box-coordinate embedding instead of a grid position, missing boxes are masked.
# --dino dir       fuse frozen DINOv2 features of the same 21 views (cache_tiles.py --backbone dinov2: dino_<split>.pt)
#                   into the tile Transformer: each view token gets Linear(1024->d) of its DINOv2 CLS added to its input.
# --add_rewrite t prepend an LLM rewrite of each description (caption style, the LLM saw the text only) as its first
#                   sentence, in every split; t is a path template with {split}, e.g. rewrites/rewrite_{split}_7b.json.
# --cap_dir d     direction B: Qwen3-Embedding vectors (tools/qwen3_embed.py) of a VLM description of every painting
#                   (cap_<split>.pt) and of every query (q_<split>.pt, q_test_masked.pt). With --cap_token the painting's
#                   vector is one more token in the tile Transformer; with --cap_score the score gains g * cos(q, c'),
#                   c' = normalise(c + A c) with A zero-initialised and g learned (init 0.3), as extra embedding dims.
# --aux_text f    distillation from LLM rewrites (training only): f is a JSON list, one caption-style rewrite of what is
#                   visible per training row (no image seen). Each rewrite is encoded once by the frozen CLIP text tower;
#                   an extra symmetric InfoNCE (weight --aux_w, temperature --aux_tau) pulls the model's embedding of the
#                   original description towards its own rewrite and away from the batch's other rewrites. Test unchanged.
# Loss: metadata soft-target contrastive loss (proposal Loss section); --eps 0 is symmetric InfoNCE.
#   m_ij = sum_f alpha_f [f_i = f_j] over author, school, timeframe, type; q_ij ~ [i = j] + eps m_ij [i != j].
# Eval as ft_retrieval.py: R@1/5/10 and MedR both directions over the split, pessimistic ties; epoch chosen on val rsum
# (masked text); test once with the best epoch, masked and raw text, overall and rare-artist queries (< 30 train works).
# --fold k         cross-fitting for rerank.py: fixed folds of the training set (--nfolds, seed 12345); training drops
#                   fold k, and --dump with --fold k mines candidates for fold k only, among fold k's paintings, so
#                   the re-ranker trains on mistakes of a stage-1 model that never saw those pairs (merge_stage1.py).
# Usage: train_ours.py --data <SemArt csv dir> --feats <cache_tiles out> --out <dir> [--text sent --image tiles --local
#        --eps 0.1 --frac 0.5 --seed 0 --limit N]
import argparse
import os
import json
import re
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

from models import MAXS, LoRA, Aggregator, TileTransformer, TilePool, Head
from losses import soft_targets, soft_target_infonce, infonce, hn_infonce
from text import mask, sents, sents_v2, tokenize, phrases, MAXP
from metrics import ranks, metrics, summary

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
p.add_argument(
    "--max_scale",
    type=float,
    default=100.0,
    help="upper clamp on exp(logit_scale); at 100 the scale never trains (float32 exp(log 100) > 100)",
)
p.add_argument(
    "--hn_beta",
    type=float,
    default=0.0,
    help="HN-NCE hard-negative weighting of the main loss (0 = InfoNCE); needs --eps 0",
)
p.add_argument("--lr_new", type=float, default=2e-4, help="our modules")
p.add_argument("--clip", type=float, default=1.0, help="gradient norm clip")
p.add_argument("--rank", type=int, default=16)
p.add_argument("--frac", type=float, default=1.0, help="learning curve: fraction of training pairs")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tok", default="")
p.add_argument("--limit", type=int, default=0, help="smoke test: rows per split")
p.add_argument("--add_title", action="store_true", help="prepend the painting title to every description")
p.add_argument("--keep_names", action="store_true", help="train/val on raw text (names kept)")
p.add_argument(
    "--phrases", action="store_true", help="sentence-tile matching on phrases (text.phrases), not sentences"
)
p.add_argument("--img_lora", action="store_true")
p.add_argument("--images", default="data/semart336/Images", help="image dir for --img_lora")
p.add_argument("--workers", type=int, default=4)
p.add_argument(
    "--hard_key", default="", help="hard-negative batches by this field, e.g. author or school+timeframe"
)
p.add_argument("--hard_chunk", type=int, default=4)
p.add_argument(
    "--mine", type=int, default=0, help="model-mined hard negatives: neighbours per text (0 = off)"
)
p.add_argument("--mine_frac", type=float, default=1.0, help="--mine: share of paintings in mined groups")
p.add_argument("--mine_sample", action="store_true", help="--mine: neighbours drawn at random from the k")
p.add_argument("--mine_strict", action="store_true", help="--mine: stricter false-negative filter")
p.add_argument("--local_loss", type=float, default=0.0)
p.add_argument(
    "--view_bias", action="store_true", help="matching head: learned per-view offset before the max"
)
p.add_argument("--local_weighted", action="store_true")
p.add_argument("--local_center", action="store_true")
p.add_argument("--coarse", action="store_true", help="grid views: global + 2x2 only (no 4x4)")
p.add_argument("--split", choices=["v1", "v2"], default="v1", help="sentence splitter (ours/text.py)")
p.add_argument(
    "--agg_layers", type=int, default=0, help="Transformer layers across sentences in the aggregator"
)
p.add_argument(
    "--tile_arch", choices=["transformer", "pool"], default="transformer", help="--image tiles module"
)
p.add_argument("--dino", default="", help="dir with dino_<split>.pt (cache_tiles.py --backbone dinov2)")
p.add_argument(
    "--regions", default="", help="dir with regions_<split>.pt (ours/cache_regions.py): global + 2x2 + boxes"
)
p.add_argument(
    "--viz",
    default="",
    help="qualitative: best.pt of an E4 run; dump sentence weights and sentence-view cosines for --viz_q, no training",
)
p.add_argument("--viz_text", choices=["masked", "raw"], default="masked", help="--viz: test text to explain")
p.add_argument("--viz_q", default="", help="comma-separated test indices")
p.add_argument(
    "--dump",
    default="",
    help="re-ranker: best.pt of a run; save its stage-1 features and candidate lists to <out>/stage1.pt, no training",
)
p.add_argument(
    "--fold",
    type=int,
    default=-1,
    help="cross-fitting: train without fold k of the training set; with --dump, dump fold k only",
)
p.add_argument("--nfolds", type=int, default=2)
p.add_argument("--dump_k", type=int, default=64)
p.add_argument(
    "--eval_text",
    default="",
    help="query test: JSON {variant: [one text per test row, or null to keep it]}; needs --eval_ckpt; no training",
)
p.add_argument(
    "--add_rewrite", default="", help="path template with {split}: JSON list of rewrites per split"
)
p.add_argument("--cap_dir", default="", help="dir with Qwen3 vectors of VLM descriptions and queries (direction B)")
p.add_argument("--cap_token", action="store_true", help="--cap_dir: VLM description as a tile Transformer token")
p.add_argument("--cap_score", action="store_true", help="--cap_dir: learned query-description text score")
p.add_argument(
    "--aux_text", default="", help="JSON list of rewrites of the training descriptions (distillation)"
)
p.add_argument("--aux_w", type=float, default=1.0, help="--aux_text loss weight")
p.add_argument("--aux_tau", type=float, default=0.05, help="--aux_text loss temperature")
p.add_argument("--eval_ckpt", default="", help="best.pt of a run, for --eval_text")
p.add_argument("--eval_sent", default="", help="sentence-level test: best.pt of a run; no training")
p.add_argument("--sent_queries", default="", help="queries from tools/sentence_queries.py")
a = p.parse_args()
assert not (a.hn_beta > 0 and a.eps > 0), "--hn_beta replaces the soft-target loss; use --eps 0"
assert not a.phrases or (
    a.local and not (a.local_weighted or a.dump or a.eval_sent)
), "--phrases: with --local only"
assert not a.local or (a.text == "sent" and a.image == "tiles"), "--local needs --text sent --image tiles"
od = f"{a.out}/seed{a.seed}"
os.makedirs(od, exist_ok=True)
if not (a.viz or a.dump or a.eval_sent or a.eval_text):
    json.dump(vars(a), open(f"{od}/args.json", "w"), indent=1)
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda")
torch.manual_seed(a.seed)
np.random.seed(a.seed)
rd = lambda s: pd.read_csv(f"{a.data}/semart_{s}.csv", sep="\t", encoding="latin1")
D = {s: rd(s) for s in ["train", "val", "test"]}
for _d in D.values():  # original row of each painting, kept through --limit, --frac and --fold (for --cap_dir)
    _d["ROW"] = np.arange(len(_d))
if a.add_rewrite:  # rewrite first, as --add_title does with the title; rewrites carry no artist names
    for s_, d in D.items():
        _rw = json.load(open(a.add_rewrite.format(split=s_)))
        assert len(_rw) == len(d), f"--add_rewrite {s_}: {len(_rw)} rewrites for {len(d)} rows"
        d["DESCRIPTION"] = [
            str(r).strip().rstrip(".") + ". " + str(o) for r, o in zip(_rw, d.DESCRIPTION.astype(str))
        ]
if a.aux_text:  # carried as a column so that --limit, --frac and --fold subset it with the training rows
    _rw = json.load(open(a.aux_text))
    assert len(_rw) == len(D["train"]), f"--aux_text: {len(_rw)} rewrites for {len(D['train'])} training rows"
    D["train"]["REWRITE"] = [str(x) for x in _rw]
if a.add_title:  # the painting's title as the description's first sentence, as the SemArt paper's text input
    for d in D.values():
        d["DESCRIPTION"] = d.TITLE.astype(str).str.strip().str.rstrip(".") + ". " + d.DESCRIPTION.astype(str)
n_grid = 5 if (a.coarse or a.regions) else 21  # views kept from the grid cache: global + 2x2 (+ 4x4)
X = {s: torch.load(f"{a.feats}/tiles_{s}.pt")[:, :n_grid].float() for s in D}
CE = X["train"].shape[
    -1
]  # CLIP feature size; with --dino the DINOv2 features follow it on the last axis of X
if a.dino:  # carried inside X so that --limit, --frac and --fold subset both caches alike
    assert (
        not a.regions and a.image == "tiles" and a.tile_arch == "transformer"
    ), "--dino: grid tile Transformer only"
    # both caches are fp16 on disk: kept fp16 in memory (lossless; image_side upcasts), as two runs share 16 GB RAM
    X = {s: torch.cat([X[s].half(), torch.load(f"{a.dino}/dino_{s}.pt")[:, :n_grid].half()], -1) for s in D}
VM = BX = None  # with --regions: which views exist (boxes vary per painting) and the boxes
if a.regions:
    Rg = {s: torch.load(f"{a.regions}/regions_{s}.pt") for s in D}
    X = {s: torch.cat([X[s], Rg[s]["feats"].float()], 1) for s in D}
    VM = {s: torch.cat([torch.ones(len(X[s]), n_grid, dtype=torch.bool), Rg[s]["mask"]], 1) for s in D}
    BX = {s: Rg[s]["boxes"].float() for s in D}
if a.limit:
    D, X = {s: d.head(a.limit) for s, d in D.items()}, {s: x[: a.limit] for s, x in X.items()}
    if VM is not None:
        VM, BX = {s: m[: a.limit] for s, m in VM.items()}, {s: b[: a.limit] for s, b in BX.items()}
assert all(len(D[s]) == len(X[s]) for s in D), "feature cache does not match the CSVs"
if a.frac < 1:
    keep = np.sort(
        np.random.RandomState(a.seed).permutation(len(D["train"]))[: round(a.frac * len(D["train"]))]
    )
    D["train"], X["train"] = D["train"].iloc[keep].reset_index(drop=True), X["train"][keep]
    if VM is not None:
        VM["train"], BX["train"] = VM["train"][keep], BX["train"][keep]
FOLD_IDX = None
if (
    a.fold >= 0
):  # fixed folds (seed 12345, independent of --seed): training drops fold k, --dump keeps only fold k
    assert a.frac == 1 and 0 <= a.fold < a.nfolds
    fid = np.random.RandomState(12345).permutation(len(D["train"])) % a.nfolds
    keep = np.flatnonzero(fid == a.fold) if a.dump else np.flatnonzero(fid != a.fold)
    FOLD_IDX = torch.from_numpy(keep)
    D["train"], X["train"] = D["train"].iloc[keep].reset_index(drop=True), X["train"][keep]
    if VM is not None:
        VM["train"], BX["train"] = VM["train"][keep], BX["train"][keep]
CAPE = QE = None
if a.cap_dir:  # direction B vectors, aligned with the (possibly subset) rows
    assert a.keep_names and (a.cap_token or a.cap_score) and not a.aux_text, "--cap_dir: names kept, with a mode"
    _ld = lambda f, s: torch.load(f"{a.cap_dir}/{f}").float()[torch.from_numpy(D[s].ROW.values)]
    CAPE = {s: _ld(f"cap_{s}.pt", s) for s in D}
    QE = {
        "train": _ld("q_train.pt", "train"),
        "val": _ld("q_val.pt", "val"),
        "test": _ld("q_test_masked.pt", "test"),
        "test_raw": _ld("q_test.pt", "test"),
    }
rare = (D["test"].AUTHOR.map(rd("train").AUTHOR.value_counts()).fillna(0) < 30).to_numpy()
tok = CLIPTokenizer.from_pretrained(a.tok or "openai/clip-vit-large-patch14")
_t = tok("a portrait of an old man")["input_ids"]
assert len(set(_t)) > 4 and tok.eos_token_id == 49407, f"broken tokenizer: {_t}"


def tokens(d, masked):  # text.tokenize with this run's tokenizer and --text mode
    return tokenize(d, masked, tok, a.text == "trunc", sents_v2 if a.split == "v2" else sents)


TOK = {s: tokens(d, s == "test" or not a.keep_names) for s, d in D.items()}  # test: always masked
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
EVT = json.load(open(a.eval_text)) if a.eval_text else {}
for (
    name,
    L,
) in EVT.items():  # --eval_text: test queries with replaced texts (raw text, names kept), same pipeline
    assert len(L) == len(D["test"]), f"--eval_text {name}: {len(L)} texts for {len(D['test'])} test rows"
    dv = D["test"].copy()
    dv["DESCRIPTION"] = [o if t is None else t for t, o in zip(L, dv.DESCRIPTION.astype(str))]
    TOK[f"ev_{name}"] = tokens(dv, False)
    start[f"ev_{name}"] = torch.cat(
        [torch.zeros(1, dtype=torch.long), torch.bincount(TOK[f"ev_{name}"][2], minlength=len(dv)).cumsum(0)]
    )


split_fn = sents_v2 if a.split == "v2" else sents
phr_fn = lambda t: [
    x for sn in split_fn(t)[:MAXS] for x in phrases(sn)
]  # phrases of the sentences the model reads
if a.phrases:  # phrase segments for the local head, same texts and masking as TOK
    TOKP = {
        s: tokenize(D[s.replace("_raw", "")], m, tok, False, phr_fn, MAXP)
        for s, m in [(s, s == "test" or not a.keep_names) for s in D] + [("test_raw", False)]
    }
    startP = {
        s: torch.cat(
            [
                torch.zeros(1, dtype=torch.long),
                torch.bincount(t[2], minlength=len(D[s.replace("_raw", "")])).cumsum(0),
            ]
        )
        for s, t in TOKP.items()
    }


def segs(key, idx, T=None, S=None):  # segments of texts idx (in that order), owner renumbered 0..len(idx)-1
    ids, am, own, pos = (T or TOK)[key]
    st = (S or start)[key]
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
    mods["agg"] = Aggregator(layers=a.agg_layers)
if a.image == "tiles":
    mods["tiles"] = (
        TilePool(n_views=X["train"].shape[1])
        if a.tile_arch == "pool"
        else TileTransformer(
            a.d,
            a.ffn,
            n_grid=n_grid,
            n_reg=X["train"].shape[1] - n_grid,
            ed=X["train"].shape[-1] - CE,
            cap_dim=CAPE["train"].shape[1] if a.cap_token else 0,
        )
    )
if a.cap_score:  # text-text term: g (learned) and a zero-initialised adapter A on the description vectors
    mods["capsc"] = nn.Module()
    mods["capsc"].g = nn.Parameter(torch.tensor(0.3))
    mods["capsc"].A = nn.Linear(CAPE["train"].shape[1], CAPE["train"].shape[1], bias=False)
    nn.init.zeros_(mods["capsc"].A.weight)
if a.local:
    mods["head"] = Head(n_views=X["train"].shape[1] if a.view_bias else 0)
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
AUXT = None
if (
    a.aux_text
):  # targets from the frozen text tower (the LoRA B matrices are still zero here, so this is frozen CLIP)
    with torch.no_grad():
        _L = D["train"].REWRITE.tolist()
        _T = []
        for i in range(0, len(_L), 256):
            b = tok(_L[i : i + 256], padding=True, truncation=True, max_length=77, return_tensors="pt")
            with torch.autocast(**amp):
                e = tproj(
                    txt(
                        input_ids=b["input_ids"].to(dev), attention_mask=b["attention_mask"].to(dev)
                    ).pooler_output
                )
            _T.append(F.normalize(e.float(), dim=-1))
        AUXT = torch.cat(_T)
    print("aux targets", tuple(AUXT.shape), flush=True)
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
    if a.phrases:  # the local head gets phrase embeddings instead of sentence embeddings
        pids, pam, powner, _ = segs(key, idx, TOKP, startP)
        with torch.autocast(**amp):
            Ep = nrm(tproj(txt(input_ids=pids.to(dev), attention_mask=pam.to(dev)).pooler_output))
        return nrm(v), Ep, powner.to(dev)
    if a.cap_score:  # extra dims g * q: their dot product with the image side's c' adds g * cos(q, c') to the score
        q = QE.get(key, QE["test_raw"])[idx.cpu() if torch.is_tensor(idx) else idx].to(dev)
        return torch.cat([nrm(v), mods["capsc"].g * q], 1), E, owner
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


def views(
    split, ix
):  # image_side inputs for rows ix of a split: view features, and with --regions mask and boxes
    return dict(
        x=X[split][ix],
        vm=None if VM is None else VM[split][ix],
        bx=None if BX is None else BX[split][ix],
        ce=None if CAPE is None else CAPE[split][ix],
    )


def image_side(
    x, drop=0.0, g=None, vm=None, bx=None, ce=None
):  # x [B, n_views, 768] -> painting embedding [B, 768], views [B, n_views, 768]; g replaces the cached global view
    x, xd = x[..., :CE], (nrm(x[..., CE:].to(dev)) if a.dino else None)
    x = nrm(x.to(dev))
    if g is not None:
        x = torch.cat([g[:, None], x[:, 1:]], 1)
    if a.image == "global":
        return x[:, 0], x
    vm = None if vm is None else vm.to(dev)
    with torch.autocast(**amp):
        kw = {"xd": xd} if a.dino else {}  # TilePool takes no DINOv2 input
        if a.cap_token:
            kw["cap"] = nrm(ce.to(dev))
        u, V = mods["tiles"](x, drop, vm, None if bx is None else bx.to(dev), **kw)
    if vm is not None:  # missing boxes repeat the global view: a duplicate never changes a max over views
        V = torch.where(vm[..., None], V, V[:, :1])
    if a.cap_score:
        c = ce.to(dev).float()
        return torch.cat([nrm(u), nrm(c + mods["capsc"].A(c))], 1), V.float()
    return nrm(u), V.float()


def score(v, E, owner, u, V):  # texts x images
    S = v @ u.T
    if not a.local:
        return S
    Lc = mods["head"].local(
        E, owner, len(v), V, mods["agg"].last_w if a.local_weighted else None, center=a.local_center
    )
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
            u, V = image_side(**views("test", q))
            tk = "test_raw" if a.viz_text == "raw" else "test"
            v, E, owner = text_side(tk, q)
            pos = segs(tk, q)[3].to(dev)
            sc = (  # aggregator weights are per sentence; with --phrases the phrases are reported unweighted
                torch.zeros(len(E))
                if a.phrases
                else mods["agg"].score(E + mods["agg"].pos[pos]).squeeze(-1).float().cpu()
            )
            self_s = score(v, E, owner, u, V).diag().cpu()
            sim = torch.einsum(
                "kd,ktd->kt",
                F.normalize(mods["head"].ps(E).float(), dim=-1),
                F.normalize(mods["head"].pt(V).float(), dim=-1)[owner],
            ).cpu()
            if (
                a.local_center
            ):  # the same centering as the score, so the statistics describe what the model uses
                o = owner.cpu()
                sim = (
                    sim
                    - (
                        torch.zeros(len(q), sim.shape[1]).index_add_(0, o, sim)
                        / torch.bincount(o, minlength=len(q))[:, None]
                    )[o]
                )
        for j, i in enumerate(q.tolist()):
            k = (owner == j).cpu()
            r = D["test"].iloc[i]
            out.append(
                {
                    "test_idx": i,
                    "file": r.IMAGE_FILE,
                    "author": r.AUTHOR,
                    "title": r.TITLE,
                    "sentences": (lambda t: phr_fn(t)[:MAXP] if a.phrases else split_fn(t)[:MAXS])(
                        str(r.DESCRIPTION) if a.viz_text == "raw" else mask(str(r.DESCRIPTION), r.AUTHOR)
                    ),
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
):  # stage 1 for rerank.py (test text: raw with --keep_names, else masked): per split sentence embeddings (padded to MAXS), text and painting vectors, views
    # after the tile Transformer, and the stage-1 scores (val/test: full matrix; train: top dump_k per text and per image,
    # with their scores, plus each true pair's score)
    st = torch.load(a.dump, map_location="cpu")
    mods.load_state_dict(st["mods"], strict=False)
    mods.eval()
    out = {"scale": st["logit_scale"].exp().clamp(max=a.max_scale).item()}
    for split in (
        ["train"] if a.fold >= 0 else ["train", "val", "test"]
    ):  # a fold model only mines its held-out fold
        tkey = "test_raw" if (split == "test" and a.keep_names) else split  # the protocol's test text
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
            G = (  # with --img_lora the whole view goes through the LoRA image tower, as in evaluate()
                torch.cat(
                    [
                        glob(px)
                        for px, _ in DataLoader(Pix(split, eval_tf), batch_size=128, num_workers=a.workers)
                    ]
                )
                if a.img_lora
                else None
            )
            for i in range(0, n, 256):
                u, V = image_side(**views(split, slice(i, i + 256)), g=None if G is None else G[i : i + 256])
                U.append(u)
                VV.append(V)
            U, VV = torch.cat(U), torch.cat(VV)
            for i in range(0, n, 32):
                idx = torch.arange(i, min(n, i + 32))
                v, E, owner = text_side(tkey, idx)
                pos = segs(tkey, idx)[3]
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
            if FOLD_IDX is not None:
                r["idx"] = FOLD_IDX  # row of each dumped text/painting in the full training set
        else:
            r["S"] = torch.cat(rows)
        out[split] = r
        print(split, {k: tuple(x.shape) for k, x in r.items()}, flush=True)
    torch.save(out, f"{a.out}/stage1.pt")
    print("wrote", f"{a.out}/stage1.pt")
    raise SystemExit


if (
    a.eval_sent
):  # each labelled test sentence is its own text -> image query; rank of its painting among the test set
    st = torch.load(a.eval_sent, map_location="cpu")
    mods.load_state_dict(st["mods"], strict=False)
    mods.eval()
    Q = json.load(open(a.sent_queries))
    truth = torch.tensor([q["test_idx"] for q in Q])
    # tokens from the start of the masked description to the end of the sentence: inside CLIP's first 77 or not
    desc = {
        i: mask(str(D["test"].DESCRIPTION.iloc[i]), D["test"].AUTHOR.iloc[i]) for i in set(truth.tolist())
    }
    end_tok = [len(tok(desc[q["test_idx"]][: q["char_start"]] + " " + q["text"])["input_ids"]) for q in Q]
    n = len(D["test"])
    with torch.no_grad():
        G = (
            torch.cat(
                [
                    glob(px)
                    for px, _ in DataLoader(Pix("test", eval_tf), batch_size=128, num_workers=a.workers)
                ]
            )
            if a.img_lora
            else None
        )
        U, VV = [], []
        for i in range(0, n, 256):
            u, V = image_side(**views("test", slice(i, i + 256)), g=None if G is None else G[i : i + 256])
            U.append(u)
            VV.append(V)
        U, VV = torch.cat(U), torch.cat(VV)
        out = {}
        for mode in [
            "first",
            "original",
        ]:  # aggregator position: as a lone first sentence, or its place in the text
            R = []
            for i in range(0, len(Q), 128):
                qs = Q[i : i + 128]
                b = tok(
                    [q["text"] for q in qs],
                    padding="max_length",
                    truncation=True,
                    max_length=77,
                    return_tensors="pt",
                )
                L = int(
                    b["attention_mask"].sum(1).max()
                )  # pad = eos in CLIP, so cutting padding keeps pooling right
                ids, am = b["input_ids"][:, :L].to(dev), b["attention_mask"][:, :L].to(dev)
                owner = torch.arange(len(qs), device=dev)
                pos = (
                    torch.zeros(len(qs), dtype=torch.long, device=dev)
                    if mode == "first"
                    else torch.tensor([min(q["sent_idx"], MAXS - 1) for q in qs], device=dev)
                )
                with torch.autocast(**amp):
                    E = nrm(tproj(txt(input_ids=ids, attention_mask=am).pooler_output))
                v = E if a.text == "trunc" else mods["agg"](E, owner, pos, len(qs))
                S = score(nrm(v), E, owner, U, VV).float().cpu()
                t = truth[i : i + 128]
                R.append((S >= S[torch.arange(len(t)), t][:, None]).sum(1))
            out[mode] = torch.cat(R).tolist()
    pd.DataFrame(
        {
            "test_idx": truth.tolist(),
            "type": [q["type"] for q in Q],
            "end_token": end_tok,
            "rank_first": out["first"],
            "rank_original": out["original"],
        }
    ).to_csv(f"{od}/sent_eval.csv", index=False)
    print("wrote", f"{od}/sent_eval.csv")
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
        u, V = image_side(**views(split, slice(i, i + 256)), g=None if G is None else G[i : i + 256])
        U.append(u)
        VV.append(V)
    U, VV = torch.cat(U), torch.cat(VV)
    S = []
    for i in range(0, n, 128):
        idx = torch.arange(i, min(n, i + 128))
        v, E, owner = text_side(tkey, idx)
        S.append(score(v, E, owner, U, VV).cpu())
    return torch.cat(S)


if a.eval_text:  # text -> image ranks of every test query under each text variant, with a trained checkpoint
    st = torch.load(a.eval_ckpt, map_location="cpu")
    mods.load_state_dict(st["mods"], strict=False)
    logit_scale.data = st["logit_scale"].to(dev)
    out, rows = {"test_idx": list(range(len(D["test"])))}, []
    for name in ["test_raw"] + [f"ev_{k}" for k in EVT]:
        r = ranks(evaluate("test", name))
        out[f"rank_{name}"] = r.tolist()
        rows.append({"variant": name, **metrics(r), "rare R@1": metrics(r[rare])["R@1"]})
    pd.DataFrame(out).to_csv(f"{od}/eval_text_ranks.csv", index=False)
    torch.save(evaluate("val", "val"), f"{od}/val_scores.pt")  # texts x images, for late-fusion tuning on validation
    torch.save(evaluate("test", "test_raw"), f"{od}/test_scores_raw.pt")
    print(pd.DataFrame(rows).round(1).to_string(index=False))
    raise SystemExit


def targets(idx):  # metadata soft targets for batch idx (losses.soft_targets); identity when --eps 0
    return soft_targets({f: codes[f][idx] for f in alpha}, alpha, a.eps).to(dev)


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


NB = None  # --mine: [ntr, k] neighbour indices of each training text, refreshed every epoch
_wk = (D["train"].AUTHOR.astype(str) + "|" + D["train"].TITLE.astype(str).str.lower().str.strip()).to_numpy()
_wat = (D["train"].AUTHOR.astype(str) + "|" + D["train"].TYPE.astype(str)).to_numpy()
_tw = [
    {
        w
        for w in re.findall(r"[a-z]+", str(t).lower())
        if len(w) > 2 and w not in ("the", "and", "with", "from")
    }
    for t in D["train"].TITLE
]


@torch.no_grad()
def mine_neighbours():  # current model, global score only (cached global view; fast) -> [ntr, k] confusions
    mods.eval()
    U = torch.cat([image_side(**views("train", slice(i, i + 256)))[0] for i in range(0, ntr, 256)])
    out = []
    for i in range(0, ntr, 512):
        idx = torch.arange(i, min(ntr, i + 512))
        v = text_side("train", idx)[0]
        S = (v @ U.T).float()
        S[torch.arange(len(idx)), idx.to(dev)] = -1e9  # not the painting itself
        out.append(S.topk(a.mine + 8, 1).indices.cpu())
    T = torch.cat(out).numpy()
    keep = _wk[T] != _wk[:, None]  # drop versions of the same work
    if a.mine_strict:  # same author and type, or titles sharing at least half of their words
        keep &= _wat[T] != _wat[:, None]
        for i in range(ntr):
            ti = _tw[i]
            for c in range(T.shape[1]):
                if keep[i, c] and ti and len(ti & _tw[T[i, c]]) >= 0.5 * min(len(ti), len(_tw[T[i, c]])):
                    keep[i, c] = False
    NBk = np.full((ntr, a.mine), -1)
    for i in range(ntr):
        c = T[i][keep[i]][: a.mine]
        NBk[i, : len(c)] = c
    mods.train()
    return NBk


def epoch_batches():  # list of nb index tensors; with --hard_key, chunks of hard_chunk same-key paintings, chunks shuffled
    if NB is not None:  # anchors in random order, each with its first unused neighbours; every painting once
        used = np.zeros(ntr, dtype=bool)
        ch = []
        for i in np.random.permutation(ntr):
            if used[i]:
                continue
            if used.mean() >= a.mine_frac:  # the rest of the epoch in random order, one painting per "group"
                ch.append(np.array([i]))
                used[i] = True
                continue
            cand = [j for j in NB[i] if j >= 0 and not used[j]]
            if a.mine_sample:
                cand = list(np.random.permutation(cand))
            g = [i] + cand[: a.hard_chunk - 1]
            used[g] = True
            ch.append(np.array(g))
        perm = torch.from_numpy(np.concatenate([ch[k] for k in np.random.permutation(len(ch))]))
        return [perm[b * a.bs : (b + 1) * a.bs] for b in range(nb)] if ntr >= a.bs else [perm]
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
    if a.mine:
        NB = mine_neighbours()
    B = epoch_batches()
    it_ = (
        DataLoader(Pix("train", train_tf), batch_sampler=B, num_workers=a.workers)
        if a.img_lora
        else ((None, b) for b in B)
    )
    for px, idx in it_:
        v, E, owner = text_side("train", idx)
        u, V = image_side(**views("train", idx), drop=a.tile_drop, g=None if px is None else glob(px))
        same += same_key_share(idx)
        lg = logit_scale.exp().clamp(max=a.max_scale) * score(v, E, owner, u, V).T  # images x texts
        Q = targets(idx)
        loss = hn_infonce(lg, a.hn_beta) if a.hn_beta > 0 else soft_target_infonce(lg, Q)
        if (
            AUXT is not None
        ):  # distillation: description embedding -> its own rewrite, against the batch's others
            loss = loss + a.aux_w * infonce((v @ AUXT[idx.to(dev)].T) / a.aux_tau)
        if a.local_loss > 0:  # auxiliary loss on the local (sentence-tile) score alone
            loss = loss + a.local_loss * infonce(logit_scale.exp().clamp(max=a.max_scale) * score.last_local)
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
        if mods["head"].vb is not None:
            h["view_bias"] = [round(b, 4) for b in mods["head"].vb.tolist()]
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
