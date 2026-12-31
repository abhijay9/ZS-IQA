"""Distances between intermediate features.

Every function takes two tensors of shape ``(B, L, T, C)`` (batch, layers,
tokens, channels) and returns one score per batch element, shape ``(B,)``.
"""
import torch
import torch.nn.functional as F
from ot.lp import wasserstein_1d

WINDOW = 8


def l2(x, y):
    return ((x - y) ** 2).mean(dim=(2, 3)).float().sum(dim=1)


def cos(x, y):
    return (1 - F.cosine_similarity(x, y, dim=-1)).mean(dim=2).float().sum(dim=1)


def l2_maps(xs, ys):
    """L2 for a list of layers with different shapes ``(B, ...)``."""
    return sum(((x - y) ** 2).flatten(1).mean(dim=1).float() for x, y in zip(xs, ys))


def cos_maps(xs, ys, ignore_invalid=False):
    """Cosine distance along the last dimension for a list of layers.

    ``ignore_invalid`` skips NaNs and zeroes infinities, which half precision
    CLIP ResNet features produce for all-zero rows.
    """
    total = 0
    for x, y in zip(xs, ys):
        d = (1 - F.cosine_similarity(x, y, dim=-1)).reshape(len(x), -1)
        if ignore_invalid:
            d = d.masked_fill(torch.isinf(d), 0.0).nanmean(dim=1)
        else:
            d = d.mean(dim=1)
        total = total + d.float()
    return total


def _to_columns(x, win=WINDOW):
    """Pad (or crop) the last two dims to multiples of ``win`` and return ``(B, win*win, N)``."""
    h, w = x.shape[-2:]
    x = F.pad(x, (round(w / win) * win - w, 0, 0, round(h / win) * win - h))
    return x.reshape(x.shape[0], win * win, -1)


def _weighted_l2(x, y, div):
    """Euclidean term of the distribution measures, down-weighted where ``div`` is large."""
    w = 1 / (torch.sqrt(torch.exp(-1 / (div + 10))) * (div + 10) ** 2)
    return ((x - y) ** 2).sum(dim=1) * w


def _compress(score):
    # Rounding can push the score of identical images just below zero.
    return torch.log(score.float().clamp(min=0) + 1) ** 0.25


def _probabilities(x, eps):
    return torch.clamp(F.softmax(x, dim=1) + eps, min=eps)


def _kl(log_q, p):
    kl = F.kl_div(log_q, p, reduction='none').sum(dim=1)
    return kl.masked_fill(kl == float('inf'), 0)


def skld(x, y, eps=1e-10):
    x, y = _to_columns(x), _to_columns(y)
    p, q = _probabilities(x, eps), _probabilities(y, eps)
    div = (_kl(q.log(), p) + _kl(p.log(), q)) / 2
    return _compress((div + _weighted_l2(x, y, div)).mean(dim=1))


def jsd(x, y, eps=1e-10):
    p, q = _probabilities(_to_columns(x), eps), _probabilities(_to_columns(y), eps)
    log_mean = ((p + q) / 2 + 1e-17).log()
    return _compress(((_kl(log_mean, p) + _kl(log_mean, q)) / 2).mean(dim=1))


def wsd(x, y):
    # One window at a time: the 1D optimal transport needs a lot of memory.
    scores = []
    for xi, yi in zip(_to_columns(x).float(), _to_columns(y).float()):
        n = torch.arange(xi.shape[0], device=xi.device, dtype=xi.dtype)
        n = n[:, None].expand_as(xi).contiguous()
        div = wasserstein_1d(n, n, F.softmax(xi, dim=-1), F.softmax(yi, dim=-1), 1)
        scores.append((div + _weighted_l2(xi[None], yi[None], div)).mean())
    return _compress(torch.stack(scores))


def swd(x, y):
    """Sliced Wasserstein distance over layers, with fixed random projections."""
    layers = x.shape[1]
    generator = torch.Generator().manual_seed(0)
    directions = F.normalize(torch.randn(layers, layers, generator=generator), dim=1)
    directions = directions.to(x.device)

    def project(feats):
        return torch.einsum('bln,ml->bmn', feats.flatten(2).float(), directions).sort(dim=2)[0]

    return ((project(x) - project(y)) ** 2).mean(dim=1).sum(dim=1)


DISTANCES = {'l2': l2, 'cos': cos, 'skld': skld, 'jsd': jsd, 'wsd': wsd, 'swd': swd}
