# Usage: build_evaltext.py <semart_test.csv> <rewrites.json> <out.json>
# Query variants for train_ours.py --eval_text: Qwen rewrite (all rows), rewrite + original, and for the 28 analysed
# error cases only: the picture sentence from the description, and the hand-written probe.
import os, sys, re, json, importlib.util, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
csvp, rw, out = sys.argv[1:4]
d = pd.read_csv(csvp, sep="\t", encoding="latin1"); idx = {f: i for i, f in enumerate(d.IMAGE_FILE)}
K = {k["case"]: k for k in json.load(open(f"{HERE}/errcases_key.json"))}
load = lambda f: (lambda s: (s.loader.exec_module(m := importlib.util.module_from_spec(s)), m)[1])(importlib.util.spec_from_file_location("x", f))
CUE = re.search(r"CUE = (\{.*?\})\n", open(f"{HERE}/cue_sentence.py").read(), re.S).group(1); CUE = eval(CUE)
PR = re.search(r"P = (\{.*?\})\nLOCAL", open(f"{HERE}/probe.py").read(), re.S).group(1); PR = eval(PR)
Q = json.load(open(rw)); assert len(Q) == len(d)
V = {"qwen": Q, "qwen_plus_orig": [q.rstrip(".") + ". " + str(o) for q, o in zip(Q, d.DESCRIPTION)],
     "cue28": [None] * len(d), "probe28": [None] * len(d)}
for c, cue in CUE.items():
    i = idx[K[c]["true_file"]]; t = open(f"{HERE}/cases/case{c:02d}.txt").read()
    S = [s.strip() for s in re.split(r"(?<=[.!?])\s*(?=[A-Z])", t) if s.strip()]
    V["cue28"][i] = " ".join(S[k] for k in cue); V["probe28"][i] = PR[c]
json.dump(V, open(out, "w"))
json.dump({c: idx[K[c]["true_file"]] for c in CUE}, open(f"{HERE}/case28_rows.json", "w"))
print({k: sum(x is not None for x in v) for k, v in V.items()})
