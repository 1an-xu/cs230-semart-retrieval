# Text preprocessing shared by our model's scripts: artist-name masking, sentence splitting, CLIP tokenization.
# mask() and the sentence split are identical to baselines/zeroshot.py, so every model sees the same text.
import re

import numpy as np
import torch

from models import MAXS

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


def mask(text, author):  # every 3+ letter part of the AUTHOR field -> "the artist"
    parts = {q for q in re.split(r"[\s,()'.-]+", str(author)) if len(q) >= 3 and q.lower() not in PART}
    for q in sorted(parts, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(q)}\b", "the artist", text, flags=re.I)
    return text


sents = lambda t: [s for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"(])', t.strip()) if len(s) > 2] or [
    t
]  # as zeroshot.py


def tokenize(
    d, masked, tok, trunc
):  # SemArt rows -> ids [n_seg, 77], attention [n_seg, 77], owner [n_seg] (row), position [n_seg]
    # trunc: one segment per description, cut at 77 tokens; else one segment per sentence, first MAXS sentences
    T_ = [mask(t, au) if masked else t for t, au in zip(d.DESCRIPTION.astype(str), d.AUTHOR)]
    seg = [[t] for t in T_] if trunc else [sents(t)[:MAXS] for t in T_]
    b = tok(
        [s for g in seg for s in g], padding="max_length", truncation=True, max_length=77, return_tensors="pt"
    )
    return (
        b["input_ids"],
        b["attention_mask"],
        torch.tensor(np.repeat(np.arange(len(seg)), [len(g) for g in seg])),
        torch.tensor([k for g in seg for k in range(len(g))]),
    )
