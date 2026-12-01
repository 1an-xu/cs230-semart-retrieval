# Usage: probe.py <cached test tiles .pt> <semart_test.csv>. Cues P were written by the judge after the key was revealed.
# Frozen CLIP probe: for each error case, does a short text naming the description's distinguishing cue score the true
# painting above the wrong top-1? Uses the cached 21-view features (global + 2x2 + 4x4) that the model consumes.
import sys, json, torch, pandas as pd, torch.nn.functional as F
from transformers import CLIPModel, CLIPTokenizer
feats, csvp = sys.argv[1:3]
import os
keyp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "errcases_key.json")
P = {0: "a portrait with an architectural background", 1: "a portrait of a man in armour with a red scarf",
 5: "the Holy Family with Joseph, the Virgin breastfeeding the Christ Child standing on a stone parapet",
 6: "an altarpiece with a carved shrine between two painted panels of St Anthony",
 7: "Tobias catching a huge fish, accompanied by an angel",
 9: "a winter landscape on a frozen river with a white horse with its head bowed",
 10: "a landscape with peasants working in the fields",
 11: "a picture of the Virgin and Child in a golden frame held by angels",
 12: "St Ursula pierced by an arrow, sheltering her companions under her robe",
 13: "Tobias with the archangel Raphael and a large fish",
 14: "the Madonna embracing the Child, seated in an elaborate chair",
 15: "a portrait of a young man with the inscription AETATIS 19",
 16: "the Doge's Palace and the Riva degli Schiavoni waterfront with many boats",
 19: "a hall with frescoes of Phaethon and the chariot of the sun, ceiling painted as an open sky",
 20: "Apollo rising from the sea among Nereids and Tritons, with the white horses of the sun",
 21: "a still life of fruit with a walnut, insects and a snail", 22: "a portrait of a woman",
 23: "a large gilded altarpiece with predella scenes", 24: "a still life of fruit, fish and dead game on a table",
 25: "St Cecilia playing a small organ", 26: "Atalanta stooping to pick up a golden apple as Hippomenes runs past",
 28: "King Midas kneeling before Bacchus, with the drunken Silenus asleep nearby",
 29: "a fresco of Christ and the apostles split into two levels by an arch in the wall",
 32: "a panoramic landscape with a very low horizon and a town with a church tower",
 34: "Moses before the burning bush, with the Virgin and Child in a circle of flaming rose bushes",
 35: "an elegant company in a landscape serenaded by musicians, a classical building beyond",
 37: "a Dutch lady tuning a mandolin with a child beside her", 38: "Venus waiting while Vulcan forges armour"}
LOCAL = {7, 9, 13, 15, 21, 25, 35}
d = pd.read_csv(csvp, sep="\t", encoding="latin1"); idx = {f: i for i, f in enumerate(d.IMAGE_FILE)}
K = {k["case"]: k for k in json.load(open(keyp))}
X = F.normalize(torch.load(feats).float(), dim=-1)  # [1069, 21, 768]
m = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").eval(); tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
enc = lambda b: m.text_projection(m.text_model(**b).pooler_output)
with torch.no_grad():
    T = F.normalize(enc(tok([f"a painting of {p}" if not p.startswith(("a ", "an ", "the ")) else p for p in P.values()], padding=True, return_tensors="pt")), dim=-1)
    Dt = F.normalize(enc(tok([d.DESCRIPTION[idx[K[c]["true_file"]]] for c in P], padding=True, truncation=True, max_length=77, return_tensors="pt")), dim=-1)
rows = []
for t, dt, c in zip(T, Dt, P):
    i, j = idx[K[c]["true_file"]], idx[K[c]["wrong_file"]]
    g = X[:, 0] @ t; v = (X @ t).amax(1)  # global view; best of the 21 views
    gd = X[:, 0] @ dt
    rk = lambda s: int((s > s[i]).sum()) + 1
    rows.append(dict(case=c, local=c in LOCAL, glob_win=bool(g[i] > g[j]), glob_rank=rk(g), view_win=bool(v[i] > v[j]), view_rank=rk(v),
                     desc_win=bool(gd[i] > gd[j]), desc_rank=rk(gd), margin=round(float(g[i] - g[j]), 3)))
R = pd.DataFrame(rows); pd.set_option("display.width", 200); print(R.to_string(index=False))
for name, s in [("all 28", R), ("coarse 21", R[~R.local]), ("local 7", R[R.local])]:
    print(f"{name:10s} probe beats wrong: global {s.glob_win.mean():.0%}, best view {s.view_win.mean():.0%} | "
          f"median rank of true /1069: global {s.glob_rank.median():.0f}, best view {s.view_rank.median():.0f} | "
          f"full description (77 tok) beats wrong {s.desc_win.mean():.0%}, median rank {s.desc_rank.median():.0f}")
