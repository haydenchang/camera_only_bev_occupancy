import numpy as np
from src.data.bev_spec import BEVSpec

def make_distance_bin_masks(bev: BEVSpec, bins_m):
    '''
    bins_m: list of (r0, r1) distances in meters, using ego-centric distance sqrt(x^2 + y^2)
    :return: list of (name, mask) where mask is HXW {0, 1}
    '''
    H, W = bev.height, bev.width

    xs = bev.x_min + (np.arange(H) + 0.5) * bev.resolution
    ys = bev.y_min + (np.arange(W) + 0.5) * bev.resolution
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    R = np.sqrt(X**2 + Y**2)

    out = []
    for (r0, r1) in bins_m:
        m = ((R >= r0) & (R < r1)).astype(np.uint8)
        out.append((f"{r0:.0f}-{r1:.0f}m", m))
    return out