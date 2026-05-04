import torch


def chamfer_distance(x, y, norm=2, **kwargs):
    if x.dim() != 3 or y.dim() != 3:
        raise ValueError("chamfer_distance expects x and y shaped (B, N, C) and (B, M, C)")
    dists = torch.cdist(x, y, p=norm)
    x_to_y = dists.min(dim=2).values
    y_to_x = dists.min(dim=1).values
    return x_to_y.mean() + y_to_x.mean(), None
