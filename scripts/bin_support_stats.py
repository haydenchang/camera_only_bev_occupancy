from pathlib import Path
import numpy as np
from torch.utils.data import DataLoader
from nuscenes.nuscenes import NuScenes

from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION
from src.data.bev_spec import BEVSpec
from src.data.nuscenes_dataset import NuScenesSingleFrameBEVDataset
from src.eval_v1 import read_tokens
from src.utils.slices import make_distance_bin_masks

def main():
    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=str(NUSCENES_ROOT), verbose=False)
    bev = BEVSpec()

    val_tokens = read_tokens(Path("splits") / "mini_val.txt")
    label_dir = Path("labels") / "bev_v0"
    ds = NuScenesSingleFrameBEVDataset(nusc, val_tokens, label_dir, bev, img_size=(256, 448))
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    bins = [(0,10), (10,20), (20,30), (30,50)]
    bin_masks = make_distance_bin_masks(bev, bins)

    # accumulators: per bin masked coverage and occ rate on masked
    stats = {name: {"mask_cells": [], "occ_rate_on_mask": []} for name, _ in bin_masks}

    for batch in dl:
        occ = batch["occ"].numpy()[0, 0]
        known = batch["known_mask"].numpy()[0, 0].astype(np.uint8)

        for name, dist_mask in bin_masks:
            m = (known & dist_mask).astype(bool)
            if m.sum() == 0:
                continue
            stats[name]["mask_cells"].append(int(m.sum()))
            stats[name]["occ_rate_on_mask"].append(float(occ[m].mean()))

    print("=== BIN SUPPORT STATS (val) ===")
    for name in stats:
        if not stats[name]["mask_cells"]:
            print(name, "NO SUPPORT")
            continue
        print(
            name,
            "avg mask cells:", float(np.mean(stats[name]["mask_cells"])),
            "avg occ rate on mask:", float(np.mean(stats[name]["occ_rate_on_mask"])),
            "num samples with support:", len(stats[name]["mask_cells"]),
        )


if __name__ == "__main__":
    main()