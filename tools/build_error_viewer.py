# Builds a local error-analysis viewer for SemArt test retrieval (open <out>/index.html in a browser).
# Per test painting: E4 and B3 ranks in both directions with their top retrievals, the masked description split into
# sentences with Bai et al.'s topic label, E4's aggregator weight and best-matching view per sentence, and, when the
# sentence-level evaluation is given, each sentence's rank as a query on its own. Thumbnails are written to <out>/img.
# Usage: build_error_viewer.py --semart <SemArt dir> --runs <aws_out dir> --topics <semart_topic_annotated_test.json>
#        --queries <sent_queries_test.json> --out <dir> [--sent_e4 <sent_eval.csv> --sent_b3 <sent_eval.csv>]
import argparse
import difflib
import json
import os
import shutil
import time
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ours"))
from text import mask, sents

p = argparse.ArgumentParser()
for k in ["--semart", "--runs", "--topics", "--queries", "--out"]:
    p.add_argument(k, required=True)
p.add_argument("--sent_e4", default="")
p.add_argument("--sent_b3", default="")
p.add_argument(
    "--e4_run", default="", help="E4 run dir with test_scores_<text>.pt (default <runs>/ours/E4/seed0)"
)
p.add_argument("--b3_run", default="", help="B3 run dir with test_emb_<text>.pt (default <runs>/b3/seed0)")
p.add_argument(
    "--text", choices=["masked", "raw"], default="masked", help="test text the scores were computed on"
)
p.add_argument(
    "--add_title", action="store_true", help="runs trained and tested with the title as first sentence"
)
p.add_argument("--viz", default=None, help="E4 viz.json (aggregator weights, best views); 'none' to skip")
p.add_argument(
    "--tokjson", default="", help="CLIP tokenizer.json: mark the 77-token cut without --sent_* files"
)
p.add_argument(
    "--mix", type=float, default=None, help="E4 local-score weight sigmoid(beta), shown in the header"
)
p.add_argument("--thumb", type=int, default=640, help="long side of thumbnails, px")
p.add_argument("--det", default="", help="run dir of E4-det (test_scores_masked.pt) to compare against E4")
p.add_argument("--det_viz", default="", help="viz.json of E4-det: each sentence's best view, grid or box")
p.add_argument(
    "--det_regions", default="", help="regions_test.json: the detected boxes drawn on each painting"
)
a = p.parse_args()
torch.set_num_threads(1)
os.makedirs(f"{a.out}/img", exist_ok=True)

rd = lambda s: pd.read_csv(f"{a.semart}/semart_{s}.csv", sep="\t", encoding="latin1")
D, tr = rd("test"), rd("train")
rare = (D.AUTHOR.map(tr.AUTHOR.value_counts()).fillna(0) < 30).to_numpy()
S_e4 = torch.load(
    f"{a.e4_run or a.runs + '/ours/E4/seed0'}/test_scores_{a.text}.pt"
).float()  # texts x images
S_det = torch.load(f"{a.det}/test_scores_masked.pt").float() if a.det else None
viz_det = {r["test_idx"]: r for r in json.load(open(a.det_viz))} if a.det_viz else {}
boxes = json.load(open(a.det_regions)) if a.det_regions else {}
e = torch.load(f"{a.b3_run or a.runs + '/b3/seed0'}/test_emb_{a.text}.pt")
S_b3 = e["T"].float() @ e["I"].float().T
vpath = a.viz if a.viz is not None else f"{a.runs}/viz/seed0/viz.json"
viz = {} if vpath == "none" else {r["test_idx"]: r for r in json.load(open(vpath))}
mk = (lambda t, au: mask(t, au)) if a.text == "masked" else (lambda t, au: t)
TOK = None
if a.tokjson:
    from tokenizers import Tokenizer

    TOK = Tokenizer.from_file(a.tokjson)
topics = {x["img"]: x for x in json.load(open(a.topics))["annotations"]}
Q = json.load(open(a.queries))
sent_rank = {}  # (test_idx, sentence index in our split) -> {"e4": rank, "b3": rank}
in77 = {}  # (test_idx, sentence index) -> True if the whole sentence lies within CLIP's first 77 tokens
for key, path in [("e4", a.sent_e4), ("b3", a.sent_b3)]:
    if path:
        R = pd.read_csv(path)
        assert len(R) == len(Q), f"{path} does not match the queries"
        for q, r, e in zip(Q, R.rank_first, R.end_token):
            d = sent_rank.setdefault((q["test_idx"], q["sent_idx"]), {})
            d[key] = min(int(r), d.get(key, 10**9))
            in77[(q["test_idx"], q["sent_idx"])] = in77.get((q["test_idx"], q["sent_idx"]), True) and e <= 77


def within77(
    i, n, ss=None
):  # per sentence: True / False from the tokenizer counts, unlabelled ones inferred by order
    if (
        TOK is not None and ss is not None
    ):  # count directly: start token + each sentence's tokens, end token at 77
        out, used = [], 1
        for s in ss:
            used += len(TOK.encode(s, add_special_tokens=False).ids)
            out.append(used + 1 <= 77)
        return out
    known = {k: in77[(i, k)] for k in range(n) if (i, k) in in77}
    out = []
    for k in range(n):
        if k in known:
            out.append(known[k])
        elif any(not v for j, v in known.items() if j < k):
            out.append(False)  # an earlier sentence already runs past the limit
        elif any(v for j, v in known.items() if j > k):
            out.append(True)  # a later sentence is still inside it
        else:
            out.append(None)
    return out


def ranks_top(S, k):  # rank of the true item per row (ties count against it) and the top-k indices
    r = (S >= S.diag()[:, None]).sum(1)
    return r.tolist(), S.topk(k, dim=1).indices.tolist()


models = [("e4", S_e4), ("b3", S_b3)] + ([("det", S_det)] if S_det is not None else [])
t2i = {m: ranks_top(S, 5) for m, S in models}
i2t = {m: ranks_top(S.T, 3) for m, S in models}

items = []
for i, r in D.iterrows():
    src, dst = f"{a.semart}/Images/{r.IMAGE_FILE}", f"{a.out}/img/{r.IMAGE_FILE}"
    if not os.path.exists(dst):
        im = Image.open(src)
        im.draft("RGB", (a.thumb, a.thumb))
        im = im.convert("RGB")
        im.thumbnail((a.thumb, a.thumb))
        im.save(dst, "JPEG", quality=82)
    desc = (str(r.TITLE).strip().rstrip(".") + ". " if a.add_title else "") + str(r.DESCRIPTION)
    desc = mk(desc, r.AUTHOR)
    v = viz.get(i)
    ss = v["sentences"] if v else sents(desc)[:16]
    lab = []
    if r.IMAGE_FILE in topics:
        t = topics[r.IMAGE_FILE]
        lab = [(k, mk(s, r.AUTHOR)) for k in ["content", "form", "context"] for s in t[k]]
    out_s, w77 = [], within77(i, len(ss), ss)
    for k, s in enumerate(ss):
        best = max(lab, key=lambda x: difflib.SequenceMatcher(None, s, x[1]).ratio(), default=None)
        typ = best[0] if best and difflib.SequenceMatcher(None, s, best[1]).ratio() >= 0.8 else ""
        out_s.append(
            {
                "t": s,
                "type": typ,
                "w": round(v["weight"][k] * len(ss), 2) if v else None,  # 1 = uniform weight
                "view": int(np.argmax(v["view_cos"][k])) if v else None,
                "cos": (
                    round(float(np.max(v["view_cos"][k])), 3) if v else None
                ),  # matching-head cosine, best view
                # E4-det views: 0 whole, 1-4 2x2, 5+ detected box (view - 5); missing boxes repeat the whole view
                "view_det": (
                    int(np.argmax(viz_det[i]["view_cos"][k]))
                    if i in viz_det and k < len(viz_det[i]["view_cos"])
                    else None
                ),
                "in77": w77[k],
                **{f"r_{m}": x for m, x in sent_rank.get((i, k), {}).items()},
            }
        )
    items.append(
        {
            "file": r.IMAGE_FILE,
            "title": str(r.TITLE),
            "author": str(r.AUTHOR),
            "type": str(r.TYPE),
            "school": str(r.SCHOOL),
            "timeframe": str(r.TIMEFRAME),
            "technique": str(r.TECHNIQUE),
            "rare": bool(rare[i]),
            "topics": r.IMAGE_FILE in topics,
            "desc": desc,
            "sents": out_s,
            "extra": sents(desc)[len(ss) :],  # sentences past E4's 16-sentence limit
            "boxes": [[round(x, 4) for x in b[:4]] + [b[5]] for b in boxes.get(r.IMAGE_FILE, [])],
            "t2i": {m: t2i[m][0][i] for m in t2i} | {f"{m}_top": t2i[m][1][i] for m in t2i},
            "i2t": {m: i2t[m][0][i] for m in i2t} | {f"{m}_top": i2t[m][1][i] for m in i2t},
        }
    )
setup = (
    "SemArt test, 1,069 paintings, "
    + ("artist names kept" if a.text == "raw" else "artist names masked")
    + (", title added as the first sentence (train and test)" if a.add_title else "")
    + ". E4 = ours (aggregator + tiles + matching, seed 0); B3 = CLIP + LoRA, standard loss (seed 0)"
    + ("; E4-det = E4 with detected boxes in place of the 4x4 grid (seed 0)" if S_det is not None else "")
    + (
        f". Final E4 score = {1 - a.mix:.3f} x global + {a.mix:.3f} x sentence-tile score (mean over sentences of each"
        " sentence's best-view cosine)"
        if a.mix is not None
        else ""
    )
    + ". Ranks among all 1,069 test items; ties count against the query."
)
with open(f"{a.out}/data.js", "w") as f:
    f.write("const D = " + json.dumps({"setup": setup, "items": items}, ensure_ascii=False) + ";\n")
html = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "error_viewer.html")).read()
# a version tag on data.js so the browser does not keep showing a cached build of another protocol
open(f"{a.out}/index.html", "w").write(html.replace('src="data.js"', f'src="data.js?v={int(time.time())}"'))
n1 = sum(x["t2i"]["e4"] > 1 for x in items)
print(f"wrote {a.out}/index.html: {len(items)} paintings, {n1} text->image failures at R@1 for E4")
