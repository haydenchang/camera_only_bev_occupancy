from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from nuscenes.nuscenes import NuScenes

from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION
from src.data.bev_spec import BEVSpec
from src.data.nuscenes_dataset import NuScenesSingleFrameBEVDataset
from src.models.bev_baseline import BEVBaseline
from src.eval_v1 import read_tokens


@torch.no_grad()
def main():
    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=str(NUSCENES_ROOT), verbose=False)
    bev = BEVSpec()

    val_tokens = read_tokens(Path("splits") / "mini_val.txt")
    label_dir = Path("labels") / "bev_v0"

    ds = NuScenesSingleFrameBEVDataset(nusc, val_tokens, label_dir, bev, img_size=(256, 448))
    dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)

    model = BEVBaseline()
    model.load_state_dict(torch.load(Path("results") / "v1_ckpt.pt", map_location="cpu"))
    model.eval()

    pred_occ_rates = []
    gt_occ_rates = []
    mask_rates = []

    for batch in dl:
        img = batch["img"]
        occ = batch["occ"].numpy()[:, 0]
        mask = batch["known_mask"].numpy()[:, 0]

        logits = model(img).cpu().numpy()[:, 0]
        prob = 1 / (1 + np.exp(-logits))
        pred = (prob > 0.5).astype(np.uint8)

        for b in range(pred.shape[0]):
            m = mask[b].astype(bool)
            if m.sum() == 0:
                continue
            pred_occ_rates.append(pred[b][m].mean())
            gt_occ_rates.append(occ[b][m].mean())
            mask_rates.append(m.mean())

    print("=== DISTRIBUTIONS ON MASKED CELLS ===")
    print("num samples:", len(pred_occ_rates))
    print("mask coverage mean:", float(np.mean(mask_rates)))
    print("gt occ rate (masked) mean:", float(np.mean(gt_occ_rates)))
    print("pred occ rate (masked) mean:", float(np.mean(pred_occ_rates)))
    print("pred occ rate (masked) min/max:", float(np.min(pred_occ_rates)), float(np.max(pred_occ_rates)))


if __name__ == "__main__":
    main()
