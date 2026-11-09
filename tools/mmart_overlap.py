# MMArt (WikiArt) vs SemArt overlap, metadata only. Usage: mmart_overlap.py <MMArt data/data.parquet> <SemArt dir>
# Needs pyarrow + pandas. Matches SemArt AUTHOR last name to the WikiArt artist slug, then title words (Jaccard).
# MMArt (WikiArt) vs SemArt overlap by artist + title, from metadata only. Usage: overlap.py <mmart parquet> <SemArt dir>
import sys, re, unicodedata, collections
import pandas as pd, pyarrow.parquet as pq

mm = pq.read_table(
    sys.argv[1], columns=["image_id", "artist", "date", "style", "e_unified", "e_historical"]
).to_pandas()
rd = lambda s: pd.read_csv(f"{sys.argv[2]}/semart_{s}.csv", sep="\t", encoding="latin1")
S = {s: rd(s) for s in ["train", "val", "test"]}
fold = lambda t: unicodedata.normalize("NFKD", str(t)).encode("ascii", "ignore").decode().lower()
toks = lambda t: [w for w in re.findall(r"[a-z]+", fold(t))]
STOP = {
    "the",
    "a",
    "an",
    "of",
    "and",
    "in",
    "with",
    "on",
    "at",
    "de",
    "la",
    "le",
    "von",
    "van",
    "der",
    "del",
    "di",
    "da",
    "to",
}


def mm_title(iid):
    t = iid.split("/")[-1].rsplit(".", 1)[0].split("_", 1)[-1]
    return [w for w in toks(t) if w not in STOP and not w.isdigit()]


mm["tt"] = mm.image_id.map(mm_title)
mm["atok"] = mm.artist.map(lambda a: set(toks(a)))
by_last = collections.defaultdict(list)
for i, a in enumerate(mm["atok"]):
    for w in a:
        by_last[w].append(i)
print(
    "MMArt rows",
    len(mm),
    "| date < 1900:",
    f"{(mm.date < 1900).mean():.1%}",
    "| median unified words",
    int(mm.e_unified.str.split().str.len().median()),
)
for s, d in S.items():
    exact = fuzzy = artist_only = 0
    for au, ti in zip(d.AUTHOR, d.TITLE):
        last = [w for w in toks(str(au).split(",")[0]) if w not in STOP and len(w) > 2]
        cand = set.intersection(*[set(by_last.get(w, [])) for w in last]) if last else set()
        if not cand:
            continue
        artist_only += 1
        st = set(w for w in toks(ti) if w not in STOP)
        best = 0
        for j in cand:
            mt = set(mm.tt[j])
            if st and mt:
                best = max(best, len(st & mt) / len(st | mt))
        exact += best >= 0.999
        fuzzy += best >= 0.6
    n = len(d)
    print(
        f"SemArt {s:5s} n={n:5d}  artist in MMArt {artist_only/n:5.1%}  title match exact {exact/n:5.1%}  fuzzy(J>=0.6) {fuzzy/n:5.1%}"
    )
# how much MMArt survives each filter
ev = pd.concat([S["val"], S["test"]])
drop_title, drop_artist = set(), set()
for au, ti in zip(ev.AUTHOR, ev.TITLE):
    last = [w for w in toks(str(au).split(",")[0]) if w not in STOP and len(w) > 2]
    cand = set.intersection(*[set(by_last.get(w, [])) for w in last]) if last else set()
    drop_artist |= cand
    st = set(w for w in toks(ti) if w not in STOP)
    for j in cand:
        mt = set(mm.tt[j])
        if st and mt and len(st & mt) / len(st | mt) >= 0.6:
            drop_title.add(j)
old = mm.date < 1900
print(f"MMArt rows matching a SemArt val/test painting by title (J>=0.6): {len(drop_title)}")
print(f"MMArt rows by any SemArt val/test artist: {len(drop_artist)} ({len(drop_artist)/len(mm):.1%})")
keep_t = ~mm.index.isin(drop_title)
keep_a = ~mm.index.isin(drop_artist)
print(
    f"kept after title filter: {keep_t.sum()} (pre-1900: {(keep_t & old).sum()}) | after artist filter: {keep_a.sum()} (pre-1900: {(keep_a & old).sum()})"
)
