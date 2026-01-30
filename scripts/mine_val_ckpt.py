from pathlib import Path
import csv
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from nuscenes.nuscenes import NuScenes

from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION
from src.data.bev_spec import BEVSpec
from src.data.nuscenes_dataset import NuScenesSingleFrameBEVDataset
from src.models.bev_baseline import BEVBaseline
from src.eval_v1 import read_tokens
from src.utils.losses import masked_bce_with_logits


def masked_entropy(prob, mask, eps=1e-6):
    p = np.clip(prob, eps, 1 - eps)
    ent = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    m = mask.astype(bool)
    return float(ent[m].mean()) if m.sum() > 0 else 0.0


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to .pt checkpoint (state_dict)")
    ap.add_argument("--out", required=True, help="Output CSV path")
    args = ap.parse_args()

    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=str(NUSCENES_ROOT), verbose=False)
    bev = BEVSpec()

    val_tokens = read_tokens(Path("splits") / "mini_val.txt")
    label_dir = Path("labels") / "bev_v0"

    ds = NuScenesSingleFrameBEVDataset(nusc, val_tokens, label_dir, bev, img_size=(256, 448))
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    model = BEVBaseline()
    model.load_state_dict(torch.load(Path(args.ckpt), map_location="cpu"))
    model.eval()

    rows = []
    for batch in dl:
        tok = batch["token"][0]
        occ = batch["occ"][0, 0].numpy()
        mask = batch["known_mask"][0, 0].numpy()

        logits = model(batch["img"])
        loss = float(masked_bce_with_logits(logits, batch["occ"], batch["known_mask"]).item())

        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
        ent = masked_entropy(prob, mask)

        mask_cov = float(mask.mean())
        gt_occ_rate = float(occ[mask.astype(bool)].mean()) if mask.sum() > 0 else 0.0

        score = loss + 0.2 * ent

        rows.append({
            "token": tok,
            "loss": loss,
            "entropy": ent,
            "score": score,
            "mask_coverage": mask_cov,
            "gt_occ_rate_on_mask": gt_occ_rate,
        })

    rows.sort(key=lambda r: r["score"], reverse=True)

    out_csv = Path(args.out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["token", "loss", "entropy", "score", "mask_coverage", "gt_occ_rate_on_mask"],
        )
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("Wrote:", out_csv)
    print("Top 5:")
    for r in rows[:5]:
        print(r)


if __name__ == "__main__":
    main()
