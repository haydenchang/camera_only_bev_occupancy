from pathlib import Path
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt
from nuscenes.nuscenes import NuScenes

from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION, ARTIFACTS_DIR
from src.data.bev_spec import BEVSpec
from src.data.nuscenes_dataset import NuScenesSingleFrameBEVDataset
from src.models.bev_baseline import BEVBaseline
from src.utils.metrics import masked_iou_f1

def load_top_tokens(csv_path: Path, k: int = 30):
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        # Try DictReader first
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise RuntimeError("CSV has no header row (fieldnames is None).")

        # Normalize possible whitespace
        fieldnames = [fn.strip() for fn in reader.fieldnames]
        if "token" not in fieldnames:
            raise RuntimeError(f"CSV header missing 'token'. Found: {reader.fieldnames}")

        tokens = []
        for row in reader:
            # row should be dict; if not, fail loud with type
            if not isinstance(row, dict):
                raise RuntimeError(f"Expected dict row, got {type(row)}: {row}")
            tok = row.get("token")
            if tok is None:
                # fallback for headers with spaces like ' token'
                tok = row.get(" token")
            if tok is None:
                raise RuntimeError(f"Could not find token field in row keys: {list(row.keys())}")
            tokens.append(tok.strip())
            if len(tokens) >= k:
                break
        return tokens


@torch.no_grad()
def main():
    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=str(NUSCENES_ROOT), verbose=False)
    bev = BEVSpec()

    top_tokens = load_top_tokens(Path("results") / "hard_cases_v1.csv", k = 30)
    label_dir = Path("labels") / "bev_v0"

    ds = NuScenesSingleFrameBEVDataset(
        nusc = nusc,
        sample_tokens=top_tokens,
        label_dir=label_dir,
        bev=bev,
        img_size=(256,448)
    )

    model = BEVBaseline()
    model.load_state_dict(torch.load(Path("results") / "v1_ckpt.pt", map_location="cpu"))
    model.eval()

    out_dir = ARTIFACTS_DIR / "hard_cases_gallery_v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(len(ds)):
        sample = ds[i]
        tok = sample["token"]

        img = sample["img"][None]
        occ = sample["occ"][0].numpy()
        mask = sample["known_mask"][0].numpy()

        logits = model(img)[0, 0].cpu().numpy()
        prob = 1 / (1 + np.exp(-logits))
        pred = (prob > 0.5).astype(np.float32)

        logits = model(img)[0, 0].cpu().numpy()
        prob = 1 / (1 + np.exp(-logits))
        pred = (prob > 0.5).astype(np.float32)

        iou, f1, tp, fp, fn = masked_iou_f1(pred, occ, mask)

        fig = plt.figure(figsize=(10, 3))
        ax1 = fig.add_subplot(1, 4, 1)
        ax1.set_title("CAM_FRONT")
        ax1.imshow(sample["img"].permute(1, 2, 0).numpy())
        ax1.axis("off")

        ax2 = fig.add_subplot(1, 4, 2)
        ax2.set_title("GT occ")
        ax2.imshow(occ, origin="lower")
        ax2.axis("off")

        ax3 = fig.add_subplot(1, 4, 3)
        ax3.set_title("Pred")
        ax3.imshow(pred, origin="lower")
        ax3.axis("off")

        ax4 = fig.add_subplot(1, 4, 4)
        ax4.set_title(f"mask\nIoU {iou:.2f} F1 {f1:.2f}")
        ax4.imshow(mask, origin="lower")
        ax4.axis("off")

        out_path = out_dir / f"{i:03d}_{tok[:8]}_iou{iou:.2f}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close(fig)

    print("Wrote gallery to:", out_dir)

if __name__ == "__main__":
    main()