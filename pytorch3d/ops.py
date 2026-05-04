from collections import namedtuple

import torch


class _KNNResult(namedtuple("_KNNResult", "dists idx knn")):
    __slots__ = ()


class _BallQueryResult(namedtuple("_BallQueryResult", "dists idx knn")):
    __slots__ = ()


def _chunked_cdist_topk(x, y, k, largest=False):
    bsz, n_pts, _ = x.shape
    m_pts = y.shape[1]
    k = min(k, m_pts)
    dists_out = []
    idx_out = []
    # Keep temporary distance matrices modest for pure PyTorch compatibility.
    chunk = max(1, min(n_pts, 131072 // max(m_pts, 1)))
    for start in range(0, n_pts, chunk):
        dist = torch.cdist(x[:, start:start + chunk], y, p=2) ** 2
        dists, idx = torch.topk(dist, k=k, dim=-1, largest=largest)
        dists_out.append(dists)
        idx_out.append(idx)
    return torch.cat(dists_out, dim=1), torch.cat(idx_out, dim=1)


def _gather_points(y, idx):
    bsz, _, channels = y.shape
    expanded = y[:, None].expand(bsz, idx.shape[1], y.shape[1], channels)
    gather_idx = idx[..., None].clamp_min(0).expand(*idx.shape, channels)
    return torch.gather(expanded, 2, gather_idx)


def knn_points(x, y, lengths1=None, lengths2=None, K=1, return_nn=False, **kwargs):
    if x.dim() != 3 or y.dim() != 3:
        raise ValueError("knn_points expects x and y shaped (B, N, C) and (B, M, C)")
    dists, idx = _chunked_cdist_topk(x, y, K, largest=False)
    knn = _gather_points(y, idx) if return_nn else None
    return _KNNResult(dists=dists, idx=idx, knn=knn)


def ball_query(p1, p2, lengths1=None, lengths2=None, K=1, radius=0.2, return_nn=False, **kwargs):
    if p1.dim() != 3 or p2.dim() != 3:
        raise ValueError("ball_query expects p1 and p2 shaped (B, N, C) and (B, M, C)")
    dists, idx = _chunked_cdist_topk(p1, p2, K, largest=False)
    outside = dists > radius * radius
    idx = idx.masked_fill(outside, -1)
    dists = dists.masked_fill(outside, 0.0)
    knn = _gather_points(p2, idx) if return_nn else None
    return _BallQueryResult(dists=dists, idx=idx, knn=knn)
