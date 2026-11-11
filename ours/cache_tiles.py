# Cache frozen CLIP ViT-L/14 image features of 21 views per SemArt painting for our model (train_ours.py).
# Views, in this order: global, 2x2 tiles, 4x4 tiles (row-major); each view resized (short side 224, bicubic) and
# centre-cropped to 224, as the CLIP processor and our attribution pipeline. Feature = visual_projection(pooler_output),
# 768-d, not normalised, stored fp16. Reads the original images.
# Output <out>/tiles_<split>.pt: tensor [N, 21, 768] in CSV row order. Usage: cache_tiles.py --data <dir> --out <dir>
# --backbone dinov2: the same 21 views through frozen DINOv2 ViT-L/14 (facebook/dinov2-large, ImageNet normalisation),
#   feature = pooler_output (layer-normed CLS), 1024-d, fp16, written to <out>/dino_<split>.pt (train_ours.py --dino).
import argparse
import os
import time
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from transformers import CLIPModel

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--bs", type=int, default=16, help="paintings per batch (x21 views)")
p.add_argument("--workers", type=int, default=4)
p.add_argument("--limit", type=int, default=0, help="smoke test: rows per split")
p.add_argument("--backbone", choices=["clip", "dinov2"], default="clip")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
MEAN, STD = (
    ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
    if a.backbone == "clip"
    else ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
)
tf = T.Compose(
    [
        T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ]
)


def views(im):
    w, h = im.size
    out = [im]
    for g in (2, 4):
        out += [
            im.crop((i * w // g, j * h // g, (i + 1) * w // g, (j + 1) * h // g))
            for j in range(g)
            for i in range(g)
        ]
    return torch.stack([tf(v) for v in out])


class DS(Dataset):
    def __init__(s, files):
        s.f = files

    def __len__(s):
        return len(s.f)

    def __getitem__(
        s, i
    ):  # JPEG decoded at >= 896 px short side (4x4 tiles keep >= 224 px): faster, same views
        im = Image.open(f"{a.data}/Images/{s.f[i]}")
        im.draft("RGB", (896, 896))
        return views(im.convert("RGB"))


if a.backbone == "clip":
    clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
    m, proj = clip.vision_model.to(dev).eval(), clip.visual_projection.to(dev).eval()
    del clip
else:
    from transformers import AutoModel

    m, proj = AutoModel.from_pretrained("facebook/dinov2-large").to(dev).eval(), nn.Identity()
name = "tiles" if a.backbone == "clip" else "dino"
amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda")
for split in ["train", "val", "test"]:
    ck = f"{a.out}/{name}_{split}.pt"
    if os.path.exists(ck):
        print(split, "cached")
        continue
    files = pd.read_csv(f"{a.data}/semart_{split}.csv", sep="\t", encoding="latin1").IMAGE_FILE.tolist()
    if a.limit:
        files = files[: a.limit]
    E, t0 = [], time.time()
    with torch.no_grad():
        for k, x in enumerate(DataLoader(DS(files), batch_size=a.bs, num_workers=a.workers)):
            B = x.shape[0]
            with torch.autocast(**amp):
                e = proj(m(pixel_values=x.flatten(0, 1).to(dev)).pooler_output)
            E.append(e.float().view(B, 21, -1).half().cpu())
            if k % 100 == 0:
                print(f"{split} {k * a.bs}/{len(files)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    E = torch.cat(E)
    torch.save(E, ck + ".part")
    os.replace(ck + ".part", ck)
    print(split, tuple(E.shape), flush=True)
open(f"{a.out}/DONE" if a.backbone == "clip" else f"{a.out}/DONE_dino", "w").write("ok")
