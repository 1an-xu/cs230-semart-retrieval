# Sentence-level queries for the SemArt test set: every test sentence that Bai et al. (Explain Me the Painting,
# ICCV 2021) labelled content / form / context becomes its own text -> image query for its painting. Text is
# artist-name masked as in ours/text.py; no pronoun resolution. Also records where the sentence sits in the masked
# description (character offset, and its index among our sentence split), so the GPU side can tell whether it
# falls within CLIP's first 77 tokens. Output: JSON list of {test_idx, file, type, text, char_start, sent_idx}.
# Usage: sentence_queries.py <semart_test.csv> <semart_topic_annotated_test.json> <out.json>
import sys
import json
import difflib
import os

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ours"))
from text import mask, sents

csv, ann_path, out = sys.argv[1:4]
D = pd.read_csv(csv, sep="\t", encoding="latin1")
ann = {a["img"]: a for a in json.load(open(ann_path))["annotations"]}
Q, unmatched = [], 0
for i, r in D.iterrows():
    a = ann.get(r.IMAGE_FILE)
    if a is None:
        continue
    desc = mask(str(r.DESCRIPTION), r.AUTHOR)
    ours = sents(desc)
    for t in ["content", "form", "context"]:
        for s in a[t]:
            m = mask(s, r.AUTHOR).strip()
            start = desc.find(m)
            if start < 0:  # annotation differs slightly from the description: closest of our sentences
                best = max(ours, key=lambda x: difflib.SequenceMatcher(None, m, x).ratio())
                if difflib.SequenceMatcher(None, m, best).ratio() < 0.8:
                    unmatched += 1
                    continue
                start = desc.find(best)
            k = max(range(len(ours)), key=lambda j: difflib.SequenceMatcher(None, m, ours[j]).ratio())
            Q.append(
                {
                    "test_idx": int(i),
                    "file": r.IMAGE_FILE,
                    "type": t,
                    "text": m,
                    "char_start": start,
                    "sent_idx": k,
                }
            )
json.dump(Q, open(out, "w"), indent=0)
print(
    len(Q),
    "queries from",
    len({q["test_idx"] for q in Q}),
    "paintings;",
    unmatched,
    "annotated sentences not found",
)
print(pd.Series([q["type"] for q in Q]).value_counts().to_dict())
