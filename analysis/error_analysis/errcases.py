# Sample t2i errors (same-type wrong top-1 first), write blinded A/B composites + descriptions + a hidden key.
# Usage: errcases.py <test_scores_raw.pt> <semart_test.csv> <test image dir> <out dir for caseNN.jpg/.txt> <n>
# The judged run: E4 + HN-NCE + DINOv2 (names kept), seed 0, n = 40; descriptions are in cases/, the key in errcases_key.json.
import os, sys, json, random, torch, pandas as pd, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
from PIL import Image, ImageDraw
scores, csvp, imgdir, out, n = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
S = torch.load(scores, map_location="cpu").float().numpy()
d = pd.read_csv(csvp, sep="\t", encoding="latin1")
N = len(d); diag = S[np.arange(N), np.arange(N)]
rank = (S > diag[:, None]).sum(1) + 1
top = S.argmax(1); err = np.flatnonzero(top != np.arange(N))
same = [i for i in err if d.TYPE[top[i]] == d.TYPE[i]]
rng = random.Random(0); pick = rng.sample(same, n)
key = []
def thumb(f):
    im = Image.open(f"{imgdir}/{f}").convert("RGB"); im.thumbnail((640, 640)); return im
for k, i in enumerate(pick):
    j = int(top[i]); a_true = rng.random() < 0.5
    A, B = (i, j) if a_true else (j, i)
    ia, ib = thumb(d.IMAGE_FILE[A]), thumb(d.IMAGE_FILE[B])
    W = ia.width + ib.width + 30; H = max(ia.height, ib.height) + 40
    c = Image.new("RGB", (W, H), "white"); c.paste(ia, (0, 40)); c.paste(ib, (ia.width + 30, 40))
    g = ImageDraw.Draw(c); g.text((10, 10), "A", fill="black"); g.text((ia.width + 40, 10), "B", fill="black")
    c.save(f"{out}/case{k:02d}.jpg", quality=85)
    open(f"{out}/case{k:02d}.txt", "w").write(d.DESCRIPTION[i])
    key.append(dict(case=k, true="A" if a_true else "B", true_file=d.IMAGE_FILE[i], wrong_file=d.IMAGE_FILE[j],
                    type=d.TYPE[i], true_author=d.AUTHOR[i], wrong_author=d.AUTHOR[j], true_title=d.TITLE[i],
                    wrong_title=d.TITLE[j], rank_true=int(rank[i])))
json.dump(key, open(f"{HERE}/errcases_key.json", "w"), indent=1)
print(f"errors {len(err)}, same-type {len(same)}, sampled {n}")
