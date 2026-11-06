# Pack SemArt for AWS: images resized so the short side is <= SHORT px (never upscaled), JPEG q95, same file names; the
# three split CSVs copied unchanged. SHORT 336 for B3 (RandomResizedCrop 224 of the whole painting); 896 for the tile
# cache (cache_tiles.py), so each 4x4 tile still has a 224 px short side.
# Usage: pack_semart.py <SemArt dir> <out dir> [SHORT=336]
import sys
import os
import shutil
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
src, out = sys.argv[1:3]
SHORT = int(sys.argv[3]) if len(sys.argv) > 3 else 336
os.makedirs(f"{out}/Images", exist_ok=True)
files = []
for s in ["train", "val", "test"]:
    shutil.copy(f"{src}/semart_{s}.csv", out)
    files += pd.read_csv(f"{src}/semart_{s}.csv", sep="\t", encoding="latin1").IMAGE_FILE.tolist()


def work(f):
    dst = f"{out}/Images/{f}"
    if os.path.exists(dst):
        return
    im = Image.open(f"{src}/Images/{f}")
    im.draft("RGB", (SHORT, SHORT))
    im = im.convert("RGB")
    w, h = im.size
    s = SHORT / min(w, h)
    if s < 1:
        im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
    im.save(dst + ".part", "JPEG", quality=95)
    os.replace(dst + ".part", dst)


with ThreadPoolExecutor(8) as ex:
    list(ex.map(work, files))
print("packed", len(files), "images")
