# Usage: cue_sentence.py <cached test tiles .pt> <semart_test.csv>
# Frozen CLIP: rank of the true painting with (a) the whole description (77 tokens), (b) the mean of its sentence
# embeddings, (c) only the sentence that describes the picture (picked from the text alone, before this run).
import sys, re, json, torch, pandas as pd, torch.nn.functional as F
from transformers import CLIPModel, CLIPTokenizer
feats, csvp = sys.argv[1:3]
import os
HERE = os.path.dirname(os.path.abspath(__file__)); keyp = f"{HERE}/errcases_key.json"
CUE = {0: [2], 1: [1], 5: [2], 6: [0], 7: [2], 9: [1], 10: [0], 11: [3], 12: [7, 8, 9], 13: [3], 14: [0], 15: [0], 16: [2],
       19: [6], 20: [1], 21: [0], 22: [0], 23: [3], 24: [0], 25: [2], 26: [5], 28: [4], 29: [1], 32: [1], 34: [4], 35: [0],
       37: [0], 38: [0]}
d = pd.read_csv(csvp, sep="\t", encoding="latin1"); idx = {f: i for i, f in enumerate(d.IMAGE_FILE)}
K = {k["case"]: k for k in json.load(open(keyp))}
X = F.normalize(torch.load(feats)[:, 0].float(), dim=-1)  # global view [1069, 768]
m = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").eval(); tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
enc = lambda L: F.normalize(m.text_projection(m.text_model(**tok(L, padding=True, truncation=True, max_length=77, return_tensors="pt")).pooler_output), dim=-1)
rows = []
with torch.no_grad():
    for c, cue in CUE.items():
        t = open(f"{HERE}/cases/case{c:02d}.txt").read()
        S = [s.strip() for s in re.split(r"(?<=[.!?])\s*(?=[A-Z])", t) if s.strip()]
        full, sents, cs = enc([t])[0], enc(S), enc([" ".join(S[k] for k in cue)])[0]
        i, j = idx[K[c]["true_file"]], idx[K[c]["wrong_file"]]
        r = {}
        for name, q in [("full", full), ("sent_mean", F.normalize(sents.mean(0), dim=-1)), ("cue", cs)]:
            s = X @ q; r[name + "_rank"] = int((s > s[i]).sum()) + 1; r[name + "_beats_wrong"] = bool(s[i] > s[j])
        rows.append(dict(case=c, n_sent=len(S), **r))
R = pd.DataFrame(rows); pd.set_option("display.width", 220); print(R.to_string(index=False))
for name, s in [("all 28", R), ("multi-sentence (n>1)", R[R.n_sent > 1]), ("single sentence", R[R.n_sent == 1])]:
    print(f"{name:22s} n={len(s):2d} | median rank: full {s.full_rank.median():.0f}, sentence mean {s.sent_mean_rank.median():.0f}, cue {s.cue_rank.median():.0f}"
          f" | R@1: full {(s.full_rank==1).mean():.0%}, mean {(s.sent_mean_rank==1).mean():.0%}, cue {(s.cue_rank==1).mean():.0%}"
          f" | R@5: full {(s.full_rank<=5).mean():.0%}, mean {(s.sent_mean_rank<=5).mean():.0%}, cue {(s.cue_rank<=5).mean():.0%}"
          f" | beats wrong: full {s.full_beats_wrong.mean():.0%}, mean {s.sent_mean_beats_wrong.mean():.0%}, cue {s.cue_beats_wrong.mean():.0%}")
