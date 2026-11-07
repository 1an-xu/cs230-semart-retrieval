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

# v2 splitter: also splits where SemArt lost the space after a full stop ("carpet.Standing"), and does not split
# after common abbreviations ("St.", "c.", "No.", "Fig.") or single initials ("J."), which v1 cuts into fragments.
ABBR = re.compile(
    r"(\b(St|Sts|Ss|SS|c|ca|Mr|Mrs|Dr|No|no|nos|vol|fig|Fig|figs|cat|Cat|inv|Inv|pl|p|pp|ed|eds|Jr|Sr|ff|cf|ibid|op|ill)|\b[A-Z])\.$"
)


def sents_v2(t):
    t = re.sub(r"(?<=[a-z0-9]{2}[.!?])(?=[A-Z][a-z])", " ", t.strip())  # restore the missing space
    out = []
    for piece in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"(])', t):
        if out and ABBR.search(out[-1]):  # the previous cut was after an abbreviation: undo it
            out[-1] = out[-1] + " " + piece
        else:
            out.append(piece)
    return [x for x in out if len(x) > 2] or [t]


# Phrase splitter for sentence-tile matching: cuts a sentence at ; and :, before a comma that introduces a new clause
# or attribute (", and", ", with", ...), and before clause words (while, which, ...) or attribute words (with, holding, wearing, ...);
# pieces under MINW words are merged into their neighbour so no fragment like "the" is left on its own.
CUT = re.compile(
    r"\s*[;:]\s+"
    r"|,\s+(?=(?:and|but|while|whereas|which|who|whom|whose|where|with|holding|wearing|in|on|at|behind|beside|before|below|above)\b)"
    r"|\s+(?=(?:while|whereas|which|who|whom|whose|where|with|holding|wearing)\s)"
)
MINW, MAXP = 4, 24


def phrases(sentence):
    out = []
    for piece in (x.strip(" ,") for x in CUT.split(sentence)):
        if not piece:
            continue
        if out and (len(piece.split()) < MINW or len(out[-1].split()) < MINW):
            out[-1] = out[-1] + " " + piece
        else:
            out.append(piece)
    return out or [sentence]


def tokenize(
    d, masked, tok, trunc, split=None, cap=MAXS
):  # SemArt rows -> ids [n_seg, 77], attention [n_seg, 77], owner [n_seg] (row), position [n_seg]
    # trunc: one segment per description, cut at 77 tokens; else one segment per sentence, first MAXS sentences
    # split: sentence splitter (default sents, the v1 rule shared with zeroshot.py); cap: segments kept per text
    split = split or sents
    T_ = [mask(t, au) if masked else t for t, au in zip(d.DESCRIPTION.astype(str), d.AUTHOR)]
    seg = [[t] for t in T_] if trunc else [split(t)[:cap] for t in T_]
    b = tok(
        [s for g in seg for s in g], padding="max_length", truncation=True, max_length=77, return_tensors="pt"
    )
    return (
        b["input_ids"],
        b["attention_mask"],
        torch.tensor(np.repeat(np.arange(len(seg)), [len(g) for g in seg])),
        torch.tensor([k for g in seg for k in range(len(g))]),
    )
