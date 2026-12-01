# Usage: bootstrap_seeds.py <aws_out sync dir with out/ours/<run>/seed*/test_scores_raw.pt>
# Paired bootstrap over test queries: R@1 hit per query averaged over seeds, run vs control, 10,000 resamples.
import sys, torch
import numpy as np
D = sys.argv[1]
def hits(run, seeds=(0, 1, 2)):
    t, i = [], []
    for s in seeds:
        S = torch.load(f"{D}/out/ours/{run}/seed{s}/test_scores_raw.pt", map_location="cpu").float()
        t.append(((S >= S.diag()[:, None]).sum(1) <= 1).float().numpy())
        i.append(((S.T >= S.diag()[:, None]).sum(1) <= 1).float().numpy())
    return np.mean(t, 0), np.mean(i, 0)
rng = np.random.RandomState(0)
for run, ctrl, ss in [("E4_imglora_hn_raw_lllw", "E4_imglora_hn_raw", (0, 1, 2)), ("E4_raw_hn_mine2", "E4_raw_hn", (0, 1)), ("E4_raw_hn_lllw", "E4_raw_hn", (0, 1, 2))]:
    a, c = hits(run, ss), hits(ctrl, ss)
    for name, x, y in [("t->i", a[0], c[0]), ("i->t", a[1], c[1])]:
        d = x - y; n = len(d)
        bs = np.array([d[rng.randint(0, n, n)].mean() for _ in range(10000)]) * 100
        lo, hi = np.percentile(bs, [2.5, 97.5]); p = (bs <= 0).mean()
        print(f"{run} vs {ctrl} {name}: {x.mean()*100:.1f} vs {y.mean()*100:.1f}, diff {d.mean()*100:+.2f}, 95% CI [{lo:+.2f}, {hi:+.2f}], one-sided p {p:.3f}")
