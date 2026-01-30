import numpy as np
from src.data.bev_spec import BEVSpec

bev = BEVSpec()
print("BEV HxW:", bev.height, bev.width)

# Corners sanity
xs = np.array([0.0, 49.9])
ys = np.array([-25.0, 24.9])
r, c = bev.meters_to_grid(xs, ys)
print("rows:", r, "cols:", c)
print("in bounds:", bev.in_bounds(r, c))
