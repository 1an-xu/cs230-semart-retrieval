# Trained modules of our SemArt retrieval model (train_ours.py; flags and design are described in its header).
# LoRA wraps a frozen Linear (text tower; also the image tower with --img_lora). Aggregator pools sentence embeddings
# into one text embedding (--text sent). TileTransformer refines the 21 cached views (--image tiles). Head scores
# sentence-tile late interaction (--local). Zero-initialised output layers make each start from frozen CLIP.
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MAXS = 16  # sentences per description kept by the aggregator


class LoRA(nn.Module):
    def __init__(s, base, r):
        super().__init__()
        s.base = base
        s.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        s.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(s, x):
        return s.base(x) + x @ s.A.t() @ s.B.t()


class Aggregator(nn.Module):  # 800,001 parameters (layers 0)
    # layers > 0: before scoring, the sentences of a description attend to each other through a small pre-LN
    # Transformer (d, 8 heads, FFN 4d), added back through a zero-initialised projection, so training still starts
    # from the plain sentence mean.
    def __init__(s, e=768, layers=0, d=256):
        super().__init__()
        s.pos = nn.Parameter(torch.zeros(MAXS, e))
        s.score = nn.Sequential(nn.Linear(e, 256), nn.GELU(), nn.Linear(256, 1))
        s.lin = nn.Linear(e, e)
        for l in (s.score[2], s.lin):
            nn.init.zeros_(l.weight)
            nn.init.zeros_(l.bias)
        if layers:
            s.cin, s.cout = nn.Linear(e, d), nn.Linear(d, e)
            nn.init.zeros_(s.cout.weight)
            nn.init.zeros_(s.cout.bias)
            s.ctx = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d, 8, 4 * d, 0.1, "gelu", batch_first=True, norm_first=True),
                layers,
                enable_nested_tensor=False,
            )

    def forward(s, E, owner, pos, n):  # E [n_seg, 768] normalised sentence embeddings -> [n, 768]
        h = E + s.pos[pos]
        if hasattr(s, "ctx"):  # sentences of one description exchange context
            P = torch.zeros(n, MAXS, h.shape[1], device=h.device, dtype=h.dtype)
            P[owner, pos] = h
            pad = torch.ones(n, MAXS, dtype=torch.bool, device=h.device)
            pad[owner, pos] = False
            h = h + s.cout(s.ctx(s.cin(P), src_key_padding_mask=pad))[owner, pos]
        sc = s.score(h).squeeze(-1).float()
        w = torch.exp(
            sc
            - torch.zeros(n, device=sc.device).index_reduce_(0, owner, sc, "amax", include_self=False)[owner]
        )
        w = w / torch.zeros(n, device=w.device).index_add_(0, owner, w)[owner]
        s.last_w = w  # per-sentence weight, sums to 1 per text
        g = torch.zeros(n, h.shape[1], device=h.device).index_add_(0, owner, w[:, None] * h.float())
        return g + s.lin(g)


class TileTransformer(nn.Module):  # 1,980,160 parameters at d 256, FFN 1024 (21 grid views, no regions)
    # Grid views (global, 2x2, 4x4; the first n_grid of them) get learned position and scale embeddings. Optional
    # region views (detected boxes, ours/detect_regions.py) get an embedding of their box (x1, y1, x2, y2) and a
    # region-type embedding instead, and may be missing: `valid` masks them out of attention.
    # ed > 0 (--dino): each grid view also carries a frozen DINOv2 feature (ed-d), projected by its own Linear and
    # added to the view's input token; the residual stays in CLIP space, so DINOv2 enters only through the output
    # layers (zero-initialised: training still starts from frozen CLIP).
    # cap_dim > 0 (--cap_token): one extra token from a text embedding of a VLM description of the painting,
    # projected and tagged with its own type embedding; it takes part in attention but is not returned as a view.
    def __init__(s, d, ffn, e=768, n_grid=21, n_reg=0, ed=0, cap_dim=0):
        super().__init__()
        s.n_grid = n_grid
        if cap_dim:
            s.cap, s.captype = nn.Linear(cap_dim, d), nn.Parameter(torch.randn(1, 1, d) * 0.02)
        if ed:
            s.dinp = nn.Linear(ed, d)
        s.inp, s.out = nn.Linear(e, d), nn.Linear(d, e)
        nn.init.zeros_(s.out.weight)
        nn.init.zeros_(s.out.bias)
        s.pos, s.scale, s.cls = (
            nn.Parameter(torch.randn(n_grid, d) * 0.02),
            nn.Parameter(torch.randn(3, d) * 0.02),
            nn.Parameter(torch.randn(1, 1, d) * 0.02),
        )
        s.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 8, ffn, 0.1, "gelu", batch_first=True, norm_first=True),
            2,
            enable_nested_tensor=False,
        )
        s.register_buffer("sid", torch.tensor(([0] + [1] * 4 + [2] * 16)[:n_grid]), persistent=False)
        if n_reg:
            s.box, s.reg = nn.Linear(4, d), nn.Parameter(torch.randn(1, 1, d) * 0.02)

    def forward(s, x, drop=0.0, valid=None, boxes=None, xd=None, cap=None):
        # x [B, n_grid + n_reg, 768] normalised views, valid [B, n_views] (False = no box), boxes [B, n_reg, 4],
        # xd [B, n_grid, ed] normalised DINOv2 views (--dino) -> painting [B, 768], views [B, n_views, 768]
        g = s.n_grid
        h = s.inp(x[:, :g]) + s.pos + s.scale[s.sid]
        if xd is not None:
            h = h + s.dinp(xd)
        t = [s.cls.expand(len(x), -1, -1), h]
        if x.shape[1] > g:
            t.append(s.inp(x[:, g:]) + s.box(boxes) + s.reg)
        nv = x.shape[1]
        if cap is not None:  # cap [B, cap_dim] normalised -> one more token after the views
            t.append(s.cap(cap)[:, None] + s.captype)
        z = torch.cat(t, 1)
        pad = torch.zeros(len(x), z.shape[1], dtype=torch.bool, device=x.device)
        if valid is not None:
            pad[:, 1 : 1 + nv] = ~valid
        if drop > 0:  # never the [CLS], the global view or the caption token
            pad[:, 2 : 1 + nv] |= torch.rand(len(x), nv - 1, device=x.device) < drop
        o = s.out(s.enc(z, src_key_padding_mask=pad))
        return x[:, 0] + o[:, 0], x + o[:, 1 : 1 + nv]


class TilePool(nn.Module):  # 803,841 parameters at 21 views: the tile-side ablation of TileTransformer
    # Attention pooling over the views, as the sentence aggregator does over sentences: each view (plus position and
    # scale embeddings) is scored by an MLP, softmax-weighted, and the pooled vector is added to the global view
    # through a zero-initialised Linear, so training starts from frozen CLIP as with TileTransformer. The views are
    # returned unchanged: unlike the Transformer, no view sees any other. Same call signature as TileTransformer.
    def __init__(s, e=768, n_views=21):
        super().__init__()
        s.pos = nn.Parameter(torch.zeros(n_views, e))
        s.score = nn.Sequential(nn.Linear(e, 256), nn.GELU(), nn.Linear(256, 1))
        s.lin = nn.Linear(e, e)
        for l in (s.score[2], s.lin):
            nn.init.zeros_(l.weight)
            nn.init.zeros_(l.bias)

    def forward(s, x, drop=0.0, valid=None, boxes=None):  # x [B, n_views, 768] -> painting [B, 768], views
        h = x + s.pos[: x.shape[1]]
        sc = s.score(h).squeeze(-1).float()
        off = torch.zeros_like(sc, dtype=torch.bool)
        if valid is not None:
            off |= ~valid
        if drop > 0:  # never the global view
            off[:, 1:] |= torch.rand(len(x), x.shape[1] - 1, device=x.device) < drop
        w = torch.softmax(sc.masked_fill(off, float("-inf")), 1)
        g = (w[..., None] * h.float()).sum(1)
        return x[:, 0] + s.lin(g.to(s.lin.weight.dtype)), x


class Head(nn.Module):  # 393,729 parameters (393,730 with the temperature, as counted in the report)
    def __init__(s, e=768, n_views=0):
        super().__init__()
        s.ps, s.pt = nn.Linear(e, 256), nn.Linear(e, 256)
        s.mix = nn.Parameter(torch.tensor(-2.0))
        # --view_bias: one learned score offset per view slot (global, 2x2, 4x4 or boxes), zero-initialised, added
        # before the max over views so training can favour or penalise a scale (e.g. 4x4 tiles that win by chance)
        s.vb = nn.Parameter(torch.zeros(n_views)) if n_views else None

    def local(
        s, Es, owner, n, V, w=None, center=False
    ):  # Es [n_seg, 768] sentences, V [m, 21, 768] views -> [n texts, m images]; w: sentence weights
        a_ = F.normalize(s.ps(Es).float(), dim=-1)
        b_ = F.normalize(s.pt(V).float(), dim=-1)
        sim = torch.einsum("kd,mtd->kmt", a_, b_)  # [n_seg, m, 21]
        cnt = torch.zeros(n, device=sim.device).index_add_(
            0, owner, torch.ones_like(owner, dtype=torch.float)
        )
        if (
            center
        ):  # subtract each text's common-mode view score (mean over its sentences): no view wins every sentence
            common = (
                torch.zeros(n, *sim.shape[1:], device=sim.device).index_add_(0, owner, sim)
                / cnt[:, None, None]
            )
            sim = sim - common[owner]
        if s.vb is not None:
            sim = sim + s.vb
        best = sim.amax(-1)  # [n_seg, m]
        if w is not None:
            return torch.zeros(n, best.shape[1], device=best.device).index_add_(0, owner, w[:, None] * best)
        return torch.zeros(n, best.shape[1], device=best.device).index_add_(0, owner, best) / cnt[:, None]
