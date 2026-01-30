from pathlib import Path
import numpy as np
from torch.utils.data import DataLoader
from nuscenes.nuscenes import NuScenes

from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION
from src.data.bev_spec import BEVSpec
from src.data.nuscenes_dataset import NuScenesSingleFrameBEVDataset
from src.eval_v1 import read_tokens


def main():
    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=str(NUSCENES_ROOT), verbose=False)
    bev = BEVSpec()

    val_tokens = read_tokens(Path("splits") / "mini_val.txt")
    label_dir = Path("labels") / "bev_v0"
    ds = NuScenesSingleFrameBEVDataset(nusc, val_tokens, label_dir, bev, img_size=(256, 448))
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    br = []
    for batch in dl:
        img = batch["img"][0]  # 3,H,W
        br.append(float(img.mean().item()))

    br = np.array(br)
    print("num:", len(br))
    print("min:", float(br.min()), "p10:", float(np.percentile(br, 10)),
          "p25:", float(np.percentile(br, 25)), "median:", float(np.median(br)),
          "p75:", float(np.percentile(br, 75)), "p90:", float(np.percentile(br, 90)),
          "max:", float(br.max()))
    print("sorted (first 10):", [float(x) for x in np.sort(br)[:10]])
    print("sorted (last 10):", [float(x) for x in np.sort(br)[-10:]])


if __name__ == "__main__":
    main()
