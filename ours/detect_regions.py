# Object regions for SemArt paintings with zero-shot Grounding DINO, to replace the 4x4 grid in the tile branch.
# Each painting is prompted with a fixed list of generic phrases (no description text, so regions do not depend on
# the query and can be cached). Boxes are kept if they cover 1-85% of the painting, overlapping boxes are reduced by
# NMS, and the 10 most confident remain. Output <out>/regions_<split>.json: {file: [[x1, y1, x2, y2, score, label], ...]}
# with coordinates as fractions of the image size.
# Usage: detect_regions.py --data <SemArt dir> --out <dir> [--splits test --limit 30 --bs 8]
import argparse
import json
import os
import time

import pandas as pd
import torch
from PIL import Image
from torchvision.ops import nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

Image.MAX_IMAGE_PIXELS = None
p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--splits", default="train,val,test")
p.add_argument("--model", default="IDEA-Research/grounding-dino-base")
p.add_argument("--prompt", default="person . animal . building . tree . plant . object . furniture . boat .")
p.add_argument("--box_thr", type=float, default=0.3)
p.add_argument("--text_thr", type=float, default=0.25)
p.add_argument("--max_boxes", type=int, default=10)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--limit", type=int, default=0, help="sanity check: first rows per split")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
proc = AutoProcessor.from_pretrained(a.model)
model = AutoModelForZeroShotObjectDetection.from_pretrained(a.model).to(dev).eval()


def post(outputs, ids, sizes):  # transformers renamed box_threshold to threshold; accept either
    kw = dict(text_threshold=a.text_thr, target_sizes=sizes)
    try:
        return proc.post_process_grounded_object_detection(outputs, ids, threshold=a.box_thr, **kw)
    except TypeError:
        return proc.post_process_grounded_object_detection(outputs, ids, box_threshold=a.box_thr, **kw)


for split in a.splits.split(","):
    ck = f"{a.out}/regions_{split}.json"
    if os.path.exists(ck):
        print(split, "done")
        continue
    files = pd.read_csv(f"{a.data}/semart_{split}.csv", sep="\t", encoding="latin1").IMAGE_FILE.tolist()
    if a.limit:
        files = files[: a.limit]
    R, t0 = {}, time.time()
    for i in range(0, len(files), a.bs):
        fs = files[i : i + a.bs]
        ims = []
        for f in fs:
            im = Image.open(f"{a.data}/Images/{f}")
            im.draft("RGB", (1024, 1024))
            ims.append(im.convert("RGB"))
        x = proc(images=ims, text=[a.prompt] * len(ims), return_tensors="pt").to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            o = model(**x)
        res = post(o, x["input_ids"], [im.size[::-1] for im in ims])
        for f, im, r in zip(fs, ims, res):
            W, H = im.size
            b, s = r["boxes"].float().cpu(), r["scores"].float().cpu()
            lab = r.get("text_labels", r.get("labels"))
            area = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])) / (W * H)
            keep = ((area >= 0.01) & (area <= 0.85)).nonzero().flatten()
            keep = keep[nms(b[keep], s[keep], 0.7)][: a.max_boxes] if len(keep) else keep
            R[f] = [
                [
                    round(float(b[k, 0]) / W, 4),
                    round(float(b[k, 1]) / H, 4),
                    round(float(b[k, 2]) / W, 4),
                    round(float(b[k, 3]) / H, 4),
                    round(float(s[k]), 3),
                    str(lab[k]),
                ]
                for k in keep.tolist()
            ]
        if (i // a.bs) % 100 == 0:
            print(f"{split} {i + len(fs)}/{len(files)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    json.dump(R, open(ck + ".part", "w"))
    os.replace(ck + ".part", ck)
    n = [len(v) for v in R.values()]
    print(
        split,
        f"{len(R)} paintings, {sum(n) / len(n):.1f} boxes each, {sum(x == 0 for x in n)} with none",
        flush=True,
    )
