# Paired bootstrap, E4 vs B3 on SemArt test (names masked): per-query hits from each seed's saved test scores,
# averaged over the 3 seeds per model, then 10,000 resamples of the 1,069 queries (same queries for both models).
# Usage: bootstrap.py <aws_out dir> <dir with semart_{train,test}.csv>
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
R = sys.argv[1]
rng = np.random.default_rng(0)
ranks = lambda S: (lambda A: (A >= np.diag(A)[:, None]).sum(1))(
    S.numpy()
)  # pessimistic ties, as in training scripts


def b3(s):
    e = torch.load(f"{R}/b3/seed{s}/test_emb_masked.pt")
    return e["T"].float() @ e["I"].float().T  # rows = texts


e4 = lambda s: torch.load(f"{R}/ours/E4/seed{s}/test_scores_masked.pt").float()
# rows of both score matrices are text queries (checked against test.csv R@1 for seed 0)
rd = lambda x: pd.read_csv(f"{sys.argv[2]}/semart_{x}.csv", sep="\t", encoding="latin1")
rare = (rd("test").AUTHOR.map(rd("train").AUTHOR.value_counts()).fillna(0) < 30).to_numpy()
rk = {m: [(ranks(f(s)), ranks(f(s).T)) for s in range(3)] for m, f in [("B3", b3), ("E4", e4)]}
idx = rng.integers(0, 1069, (10000, 1069))
rows = []
for d, di in [("text->image", 0), ("image->text", 1)]:
    for k in [1, 10]:
        hit = {m: np.mean([r[di] <= k for r in rk[m]], 0) for m in rk}  # per-query hit rate over 3 seeds
        for sub, msk in [("all", np.ones(1069, bool)), ("rare (676)", rare)]:
            q = np.flatnonzero(msk)
            diff = (hit["E4"] - hit["B3"])[q]
            bs = diff[rng.integers(0, len(q), (10000, len(q)))].mean(1)
            rows.append(
                {
                    "direction": d,
                    "metric": f"R@{k}",
                    "subset": sub,
                    "B3": hit["B3"][q].mean() * 100,
                    "E4": hit["E4"][q].mean() * 100,
                    "diff": diff.mean() * 100,
                    "ci95_lo": np.percentile(bs, 2.5) * 100,
                    "ci95_hi": np.percentile(bs, 97.5) * 100,
                    "p_one_sided": (bs <= 0).mean(),
                }
            )
T = pd.DataFrame(rows)
print(T.round(2).to_string(index=False))
T.to_csv(f"{R}/bootstrap_E4_vs_B3.csv", index=False)
