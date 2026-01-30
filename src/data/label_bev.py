from pathlib import Path
import numpy as np

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from pyquaternion import Quaternion

from src.data.bev_spec import BEVSpec

def _transform_pc_to_ego(pc: LidarPointCloud, rotation_q, translation):
    R = Quaternion(rotation_q).rotation_matrix
    t = np.array(translation).reshape(3, 1)
    pc.rotate(R)
    pc.translate(t)

def make_bev_labels_for_sample(
    nusc: NuScenes,
    sample_token: str,
    bev: BEVSpec,
):
    """
    Returns:
        occ: (H, W) uint8 {0, 1}
        known_mask: (H, W) uint8 {0, 1}
    """
    sample = nusc.get("sample", sample_token)
    lidar_token = sample["data"]["LIDAR_TOP"]
    lidar_sd = nusc.get("sample_data", lidar_token)

    lidar_path = Path(nusc.dataroot) / lidar_sd["filename"]
    pc = LidarPointCloud.from_file(str(lidar_path))

    # Lidar sensor -> ego frame at lidar time
    lidar_cs = nusc.get("calibrated_sensor", lidar_sd["calibrated_sensor_token"])
    _transform_pc_to_ego(pc, lidar_cs["rotation"], lidar_cs["translation"])

    pts_ego = pc.points[:3, :]
    x = pts_ego[0, :]
    y = pts_ego[1, :]
    z = pts_ego[2, :]

    # BEV box filter (shared)
    in_box = (
            (x >= bev.x_min) & (x < bev.x_max) &
            (y >= bev.y_min) & (y < bev.y_max)
    )

    z_thresh = 0.3

    # occupied = above-ground hits (obstacles)
    keep_occ = in_box & (z > z_thresh)

    # free = ground-ish hits (drivable surface proxy)
    keep_free = in_box & (z <= z_thresh)

    H, W = bev.height, bev.width
    occ = np.zeros((H, W), dtype=np.uint8)
    free = np.zeros((H, W), dtype=np.uint8)

    # rasterize occ
    x_occ = x[keep_occ]
    y_occ = y[keep_occ]
    if x_occ.size > 0:
        r, c = bev.meters_to_grid(x_occ, y_occ)
        inb = bev.in_bounds(r, c)
        occ[r[inb], c[inb]] = 1

    # rasterize free
    x_free = x[keep_free]
    y_free = y[keep_free]
    if x_free.size > 0:
        r, c = bev.meters_to_grid(x_free, y_free)
        inb = bev.in_bounds(r, c)
        free[r[inb], c[inb]] = 1

    known = ((occ | free) > 0).astype(np.uint8)
    return occ, known


def cache_bev_labels(
    nusc: NuScenes,
    sample_tokens,
    out_dir: Path,
    bev: BEVSpec,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, tok in enumerate(sample_tokens):
        occ, known = make_bev_labels_for_sample(nusc, tok, bev)
        out_path = out_dir / f"{tok}.npz"
        np.savez_compressed(out_path, occ=occ, known_mask=known)
        if (i + 1) % 50 == 0:
            print(f"cached {i+1}/{len(sample_tokens)}")