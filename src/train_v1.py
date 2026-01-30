from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from nuscenes.nuscenes import NuScenes

from src.configs.v1 import V1Config
from src.utils.repro import set_seed
from src.utils.losses import masked_bce_with_logits
from src.utils.metrics import masked_iou_f1
from src.utils.paths import ARTIFACTS_DIR
from src.data.bev_spec import BEVSpec
from src.data.nuscenes_dataset import NuScenesSingleFrameBEVDataset
from src.models.bev_baseline import BEVBaseline
from src.eval_v1 import read_tokens, eval_model
from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION

def save_gallery(model, nusc, tokens, label_dir: Path, img_size, out_dir: Path, max_items=20):
    out_dir.mkdir(parents=True, exist_ok=True)
    bev = BEVSpec()
    ds = NuScenesSingleFrameBEVDataset(nusc, tokens[:max_items], label_dir, bev, img_size)

    model.eval()
    with torch.no_grad():
        for i in range(min(max_items, len(ds))):
            sample = ds[i]
            img = sample["img"][None]
            occ = sample["occ"][0].numpy()
            mask = sample["known_mask"][0].numpy()
            tok = sample["token"]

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

            out_path = out_dir / f"{i:03d}_{tok[:8]}.png"
            plt.tight_layout()
            plt.savefig(out_path, dpi=150)
            plt.close(fig)

def main():
    cfg = V1Config()
    set_seed(cfg.seed)
    device = torch.device("cpu")

    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=str(NUSCENES_ROOT), verbose=False)

    train_tokens = read_tokens(Path(cfg.train_split))
    val_tokens = read_tokens(Path(cfg.val_split))

    label_dir = Path(cfg.label_dir)
    bev = BEVSpec()

    train_ds = NuScenesSingleFrameBEVDataset(
        nusc=nusc,
        sample_tokens=train_tokens,
        label_dir=label_dir,
        bev=bev,
        img_size=(cfg.img_h, cfg.img_w),
    )
    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)

    model = BEVBaseline().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    history = {"val": []}

    for epoch in range(cfg.num_epochs):
        model.train()
        epoch_losses = []

        for batch in train_dl:
            img = batch["img"].to(device)
            occ = batch["occ"].to(device)
            mask = batch["known_mask"].to(device)

            logits = model(img)
            loss = masked_bce_with_logits(logits, occ, mask)

            opt.zero_grad()
            loss.backward()
            opt.step()

            epoch_losses.append(loss.item())

        val_metrics = eval_model(
            model=model,
            nusc=nusc,
            tokens=val_tokens,
            label_dir=label_dir,
            img_size=(cfg.img_h, cfg.img_w),
            batch_size=cfg.batch_size,
        )

        print(f"epoch {epoch+1}/{cfg.num_epochs} train_loss={np.mean(epoch_losses):.4f}"
              f"val_iou={val_metrics['masked_iou_mean']:.3f} val_f1={val_metrics['masked_f1_mean']:.3f}")

        history["val"].append(val_metrics)

    out_metrics = {
        "config": cfg.__dict__,
        "final_val": history["val"][-1] if history["val"] else {},
        "val_history": history["val"],
    }
    with open(results_dir / "v1_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out_metrics, f, indent=2)

    torch.save(model.state_dict(), results_dir / "v1_ckpt.pt")

    save_gallery(
        model=model,
        nusc=nusc,
        tokens=val_tokens,
        label_dir=label_dir,
        img_size=(cfg.img_h, cfg.img_w),
        out_dir=ARTIFACTS_DIR / "v1_gallery",
        max_items=20,
    )

    print("Saved results/v1_metrics.json, results/v1_ckpt.pt, artifacts/v1_gallery/")

if __name__ == "__main__":
    main()