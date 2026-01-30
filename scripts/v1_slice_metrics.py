from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from nuscenes.nuscenes import NuScenes

from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION
from src.data.bev_spec import BEVSpec
from src.data.nuscenes_dataset import NuScenesSingleFrameBEVDataset
from src.models.bev_baseline import BEVBaseline
from src.eval_v1 import read_tokens
from src.utils.metrics import masked_iou_f1
from src.utils.slices import make_distance_bin_masks

BRIGHTNESS_THRESH = 0.4256351888179779  # median from scan

def brightness_bucket(img_chw: torch.Tensor, thresh: float):
    """
    img_chw: (3,H,W) in [0,1]
    :return: "day" or "night_proxy"
    """
    mean_brightness = float(img_chw.mean().item())
    return ("day" if mean_brightness >= thresh else "night_proxy"), mean_brightness

@torch.no_grad()
def main():
    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=str(NUSCENES_ROOT), verbose=False)
    bev = BEVSpec()

    val_tokens = read_tokens(Path("splits") / "mini_val.txt")
    label_dir = Path("labels") / "bev_v0"
    ds = NuScenesSingleFrameBEVDataset(nusc, val_tokens, label_dir, bev, img_size=(256,448))
    dl = DataLoader(ds,batch_size=4, shuffle=False, num_workers=0)

    model = BEVBaseline()
    model.load_state_dict(torch.load(Path("results") / "v1_ckpt.pt", map_location="cpu"))
    model.eval()

    bins = [(0,10), (10,20), (20,30), (30,50)]
    bin_masks = make_distance_bin_masks(bev, bins)

    slices = {}
    bright_vals = {"day": [], "night_proxy": []}

    for batch in dl:
        img = batch["img"]
        occ = batch["occ"].numpy()[:, 0]
        known = batch["known_mask"].numpy()[:, 0]

        logits = model(img).cpu().numpy()[:, 0]
        prob = 1 / (1 + np.exp(-logits))
        pred = (prob > 0.5).astype(np.uint8)

        for b in range(pred.shape[0]):
            bucket, br = brightness_bucket(img[b], thresh=BRIGHTNESS_THRESH)
            bright_vals[bucket].append(br)

            for dist_name, dist_mask in bin_masks:
                mask_slice = (known[b].astype(np.uint8) & dist_mask).astype(np.uint8)
                if mask_slice.sum() == 0:
                    continue
                iou, f1, tp, fp, fn = masked_iou_f1(pred[b], occ[b], mask_slice)
                key = (dist_name, bucket)
                slices.setdefault(key, []).append((iou, f1, tp, fp, fn))

    out = {}
    for (dist_name, bucket), vals in slices.items():
        ious = [v[0] for v in vals]
        f1s = [v[1] for v in vals]
        out.setdefault(bucket, {})[dist_name] = {
            "masked_iou_mean": float(np.mean(ious)),
            "masked_f1_mean": float(np.mean(f1s)),
            "num_samples_with_support": int(len(vals)),
        }

    summary = {
        "brightness_thresh": BRIGHTNESS_THRESH,
        "brightness_day_count": len(bright_vals["day"]),
        "brightness_night_proxy_count": len(bright_vals["night_proxy"]),
        "brightness_day_mean": float(np.mean(bright_vals["day"])) if bright_vals["day"] else None,
        "brightness_night_proxy_mean": float(np.mean(bright_vals["night_proxy"])) if bright_vals[
            "night_proxy"] else None,
        "slices": out,
    }

    Path("results").mkdir(parents=True, exist_ok=True)
    with open(Path("results") / "v1_slice_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Wrote results/v1_slice_metrics.json")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()