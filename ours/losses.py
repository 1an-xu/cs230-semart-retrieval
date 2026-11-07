# Losses of our SemArt retrieval model (train_ours.py). Logits are images x texts, scaled by the temperature.
# soft_target_infonce with an identity target is the standard symmetric InfoNCE (CLIP); soft_targets builds the
# metadata soft targets of the proposal's Loss section, q_ij ~ [i = j] + eps * m_ij [i != j], with
# m_ij = sum_f alpha_f [f_i = f_j] over catalogue fields (author, school, timeframe, type).
import torch
import torch.nn.functional as F


def soft_targets(
    field_codes, alpha, eps
):  # {field: codes [B]}, {field: weight}, eps -> targets [B, B], rows sum to 1
    B = len(next(iter(field_codes.values())))
    Q = torch.eye(B)
    if eps > 0:
        M = sum(w * (field_codes[f][:, None] == field_codes[f][None]).float() for f, w in alpha.items())
        Q = Q + eps * M * (1 - torch.eye(B))
    return Q / Q.sum(1, keepdim=True)


def soft_target_infonce(lg, Q):  # logits [B, B] (images x texts), targets [B, B] -> mean of both directions
    return (-(Q * F.log_softmax(lg, 1)).sum(1).mean() - (Q * F.log_softmax(lg.T, 1)).sum(1).mean()) / 2


def infonce(lg):  # logits [B, B] with the true pairs on the diagonal -> symmetric InfoNCE
    y = torch.arange(len(lg), device=lg.device)
    return (F.cross_entropy(lg, y) + F.cross_entropy(lg.T, y)) / 2


def hn_infonce(
    lg, beta
):  # logits [B, B], diagonal = true pairs -> symmetric HN-NCE (Radenovic et al., CVPR 2023)
    # Each negative's term in the softmax denominator is reweighted by w_ij = (B-1) softmax_{k != i}(beta * lg_ik)_j
    # (weights detached), so negatives the model already scores high count more; beta = 0 gives plain InfoNCE.
    def one(L):
        B = len(L)
        off = ~torch.eye(B, dtype=torch.bool, device=L.device)
        logw = torch.log_softmax((beta * L.detach()).masked_fill(~off, float("-inf")), 1) + torch.log(
            torch.tensor(B - 1.0, device=L.device)
        )
        den = torch.where(off, L + logw, L)  # positive keeps weight 1
        return (torch.logsumexp(den, 1) - L.diag()).mean()

    return (one(lg) + one(lg.T)) / 2
