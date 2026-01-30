from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from nuscenes.nuscenes import NuScenes

from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION, ARTIFACTS_DIR
from src.data.bev_spec import BEVSpec
from src.data.sequence_dataset import NuScenesSequence3Dataset
from src.models.bev_baseline import BEVBaseline
from src.eval_v1 import read_tokens
from src.utils.metrics import masked_iou_f1

@torch.no_grad()
def main():
    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=str(NUSCENES_ROOT), verbose=False)
    tokens = read_tokens(Path("splits") / "mini_val.txt")[:10]

    bev = BEVSpec()
    ds = NuScenesSequence3Dataset(
        nusc=nusc,
        center_tokens=tokens,
        label_dir=Path("labels") / "bev_v0",
        bev=bev,
        img_size=(256,448),
    )

    model = BEVBaseline()
    model.load_state_dict(torch.load(Path("results") / "v1_ckpt.pt", map_location="cpu"))
    model.eval()

    out_dir = ARTIFACTS_DIR / "vT0_gallery"
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(len(ds)):
        s = ds[i]
        imgs = s["imgs"]
        img_prev, img_cur, img_next = imgs[0][None], imgs[1][None], imgs[2][None]

        occ = s["occ"][0].numpy()
        mask = s["known_mask"][0].numpy()
        tok = s["token"]

        # v1 = center only
        logits_v1 = model(img_cur)[0, 0].cpu().numpy()
        prob_v1 = 1 / (1 + np.exp(-logits_v1))
        pred_v1 = (prob_v1 > 0.5).astype(np.float32)

        # vT0 = avg logits
        logits_prev = model(img_prev)[0, 0].cpu().numpy()
        logits_next = model(img_next)[0, 0].cpu().numpy()
        logits_avg = (logits_prev + logits_v1 + logits_next) / 3.0
        prob_vt0 = 1 / (1 + np.exp(-logits_avg))
        pred_vt0 = (prob_vt0 > 0.5).astype(np.float32)

        iou1, f11, *_ = masked_iou_f1(pred_v1, occ, mask)
        iou0, f10, *_ = masked_iou_f1(pred_vt0, occ, mask)

        fig = plt.figure(figsize=(11, 3))
        ax1 = fig.add_subplot(1, 4, 1)
        ax1.set_title("Center image")
        ax1.imshow(imgs[1].permute(1, 2, 0).numpy())
        ax1.axis("off")

        ax2 = fig.add_subplot(1, 4, 2)
        ax2.set_title("GT occ")
        ax2.imshow(occ, origin="lower")
        ax2.axis("off")

        ax3 = fig.add_subplot(1, 4, 3)
        ax3.set_title(f"v1 pred\nIoU {iou1:.2f} F1 {f11:.2f})")
        ax3.imshow(pred_v1, origin="lower")
        ax3.axis("off")

        ax4 = fig.add_subplot(1, 4, 4)
        ax4.set_title(f"vT0 pred\nIoU {iou0:.2f} F1 {f10:.2f})")
        ax4.imshow(pred_vt0, origin="lower")
        ax4.axis("off")

        out_path = out_dir / f"{i:02d}_{tok[:8]}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close(fig)

    print("Wrote:", out_dir)

if __name__ == "__main__":
    main()