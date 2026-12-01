# Name-leak audit of VLM descriptions: share mentioning the artist's surname, and share containing at least half of the
# title's content words (generic words such as portrait, landscape, virgin, child excluded). Writes a stripped copy
# with artist surnames removed. Usage: audit_vlm.py <csv> <caps.json> <out_stripped.json>
import sys, json, re, pandas as pd
csvp, capp, outp = sys.argv[1:4]
d = pd.read_csv(csvp, sep="\t", encoding="latin1"); C = json.load(open(capp))
GEN = set("the and with from portrait self still life landscape view virgin child saint madonna holy family young woman man "
          "lady girl boy head study scene interior painting picture panel altarpiece left right wing part detail".split())
words = lambda s: {w for w in re.findall(r"[a-z]+", str(s).lower()) if len(w) > 3 and w not in GEN}
sur = [re.sub(r"[^a-z ]", "", str(a).split(",")[0].lower()).split() for a in d.AUTHOR]
art = [any(len(p) > 3 and re.search(rf"\b{p}\b", c.lower()) for p in s) for s, c in zip(sur, C)]
tw = [words(t) for t in d.TITLE]; tit = [len(t) > 0 and len(t & words(c)) >= 0.5 * len(t) for t, c in zip(tw, C)]
print(f"n {len(C)} | artist surname in description: {sum(art)} ({sum(art) / len(C):.1%}) | at least half of title words: {sum(tit)} ({sum(tit) / len(C):.1%})")
for i in [i for i, a in enumerate(art) if a][:5]: print("  artist:", d.AUTHOR[i], "|", C[i][:140])
for i in [i for i, t in enumerate(tit) if t][:5]: print("  title:", d.TITLE[i], "|", C[i][:140])
out = [c for c in C]
for i, s in enumerate(sur):
    for p in s:
        if len(p) > 3: out[i] = re.sub(rf"\b{p}\b", "the artist", out[i], flags=re.I)
json.dump(out, open(outp, "w"), indent=0); print("stripped copy:", outp)
