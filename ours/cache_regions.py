# Cache frozen CLIP ViT-L/14 features of the detected regions (ours/detect_regions.py), as cache_tiles.py does for
# grid tiles. Each box is cropped from the original image, padded to a square with CLIP's mean colour (so the whole
# object stays in view), resized to 224 and encoded; feature = visual_projection(pooler_output), fp16, not normalised.
# Output <out>/regions_<split>.pt: {"feats": [N, K, 768], "boxes": [N, K, 4] (fractions), "mask": [N, K] (True = box)}
# in CSV row order, K = --max_boxes; paintings with fewer boxes are padded and masked.
# Usage: cache_regions.py --data <SemArt dir> --regions <dir with regions_<split>.json> --out <dir> [--max_boxes 10]
import argparse
import json
import os
import time

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from transformers import CLIPModel

Image.MAX_IMAGE_PIXELS = None
p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--regions", required=True)
p.add_argument("--out", required=True)
p.add_argument("--max_boxes", type=int, default=10)
p.add_argument("--bs", type=int, default=16, help="paintings per batch")
p.add_argument("--workers", type=int, default=4)
p.add_argument("--limit", type=int, default=0, help="smoke test: rows per split")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
FILL = tuple(int(255 * m) for m in MEAN)
tf = T.Compose(
    [T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(MEAN, STD)]
)
K = a.max_boxes


def square(im):  # pad to a square with the mean colour, centred
    w, h = im.size
    s = max(w, h)
    out = Image.new("RGB", (s, s), FILL)
    out.paste(im, ((s - w) // 2, (s - h) // 2))
    return out


class DS(Dataset):
    def __init__(s, files, R):
        s.f, s.R = files, R

    def __len__(s):
        return len(s.f)

    def __getitem__(s, i):
        boxes = s.R.get(s.f[i], [])[:K]
        x = torch.zeros(K, 3, 224, 224)
        bx, m = torch.zeros(K, 4), torch.zeros(K, dtype=torch.bool)
        if not boxes:  # nothing detected: all slots masked, no need to open the image
            return x, bx, m
        im = Image.open(f"{a.data}/Images/{s.f[i]}")
        im.draft("RGB", (1024, 1024))
        im = im.convert("RGB")
        w, h = im.size
        for k, (x1, y1, x2, y2, *_) in enumerate(boxes):
            c = im.crop(
                (
                    int(x1 * w),
                    int(y1 * h),
                    max(int(x2 * w), int(x1 * w) + 1),
                    max(int(y2 * h), int(y1 * h) + 1),
                )
            )
            x[k], bx[k], m[k] = tf(square(c)), torch.tensor([x1, y1, x2, y2]), True
        return x, bx, m


clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
vm, proj = clip.vision_model.to(dev).eval(), clip.visual_projection.to(dev).eval()
del clip
amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda")
for split in ["train", "val", "test"]:
    ck = f"{a.out}/regions_{split}.pt"
    if os.path.exists(ck):
        print(split, "cached")
        continue
    files = pd.read_csv(f"{a.data}/semart_{split}.csv", sep="\t", encoding="latin1").IMAGE_FILE.tolist()
    if a.limit:
        files = files[: a.limit]
    R = json.load(open(f"{a.regions}/regions_{split}.json"))
    Fs, Bs, Ms, t0 = [], [], [], time.time()
    with torch.no_grad():
        for j, (x, bx, m) in enumerate(DataLoader(DS(files, R), batch_size=a.bs, num_workers=a.workers)):
            f = torch.zeros(len(x), K, 768)
            if m.any():
                with torch.autocast(**amp):
                    e = proj(vm(pixel_values=x[m].to(dev)).pooler_output)
                f[m] = e.float().cpu()
            Fs.append(f.half()), Bs.append(bx), Ms.append(m)
            if j % 100 == 0:
                print(f"{split} {j * a.bs}/{len(files)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    out = {"feats": torch.cat(Fs), "boxes": torch.cat(Bs), "mask": torch.cat(Ms)}
    torch.save(out, ck + ".part")
    os.replace(ck + ".part", ck)
    print(
        split,
        tuple(out["feats"].shape),
        f"{out['mask'].float().sum(1).mean():.1f} boxes per painting",
        flush=True,
    )
open(f"{a.out}/DONE", "w").write("ok")
