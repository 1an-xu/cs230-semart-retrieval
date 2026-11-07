# Builds the cross-fitted stage-1 file for rerank.py. The training part comes from the fold models (train_ours.py
# --fold k --dump): each fold's texts, paintings and top-K candidates, mined by a model that did not train on them,
# concatenated with candidate indices shifted to the merged order. Validation, test and the temperature come from the
# full stage-1 model (train_ours.py --dump), the one re-ranked at test time.
# Prints stage-1 R@1 on the training candidates (fold dumps vs the full model's own training dump) as a check that
# the cross-fitted candidates are hard.
# Usage: merge_stage1.py --full <stage1.pt> --folds <fold0 stage1.pt> <fold1 stage1.pt> ... --out <stage1_cf.pt>
import argparse

import torch

p = argparse.ArgumentParser()
p.add_argument("--full", required=True)
p.add_argument("--folds", nargs="+", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()

full = torch.load(a.full)
F = [torch.load(f)["train"] for f in a.folds]
assert all("idx" in f for f in F), "fold dumps need train_ours.py --fold k --dump"
idx = torch.cat([f["idx"] for f in F])
n_full = len(full["train"]["v"])
assert len(idx) == n_full and len(set(idx.tolist())) == n_full, "folds must partition the training set"


def r1(top):  # share of queries whose own match is the top candidate
    return 100 * (top[:, 0] == torch.arange(len(top))).float().mean().item()


print(
    f"full model on its own training pairs: t2i R@1 {r1(full['train']['top_t2i']):.1f}, i2t {r1(full['train']['top_i2t']):.1f}"
)
off, train = 0, {}
for k, f in enumerate(F):
    print(
        f"fold {k} ({len(f['v'])} pairs, held out from its model): t2i R@1 {r1(f['top_t2i']):.1f}, i2t {r1(f['top_i2t']):.1f}"
    )
    g = dict(f)
    g["top_t2i"], g["top_i2t"] = f["top_t2i"] + off, f["top_i2t"] + off
    for key, x in g.items():
        train.setdefault(key, []).append(x)
    off += len(f["v"])
train = {key: torch.cat(xs) for key, xs in train.items()}
out = {"scale": full["scale"], "train": train, "val": full["val"], "test": full["test"], "folds": a.folds}
torch.save(out, a.out)
print("wrote", a.out, {key: tuple(x.shape) for key, x in train.items()})
