# Retrieval metrics shared by train_ours.py and rerank.py (protocol of the progress report): each query ranks every
# item of the split; rank = 1 + number of items scoring at least as high as the true match (ties count against it).
import numpy as np


def ranks(S):
    return (S >= S.diag()[:, None]).sum(1).numpy()  # ties count against the query (pessimistic)


def metrics(r):
    return {
        "R@1": (r <= 1).mean() * 100,
        "R@5": (r <= 5).mean() * 100,
        "R@10": (r <= 10).mean() * 100,
        "MedR": float(np.median(r)),
    }


def summary(S):
    ti, it = metrics(ranks(S)), metrics(ranks(S.T))
    return ti, it, sum(ti[k] + it[k] for k in ["R@1", "R@5", "R@10"])
