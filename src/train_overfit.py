from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from nuscenes.nuscenes import NuScenes

from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION, ARTIFACTS_DIR
from src.utils.repro import set_seed
from src.data.bev_spec import BEVSpec
from src.data.nuscenes_dataset import NuScenesSingleFrameBEVDataset
from src.models.bev_baseline import BEVBaseline
from src.utils.losses import masked_bce_with_logits
from src.utils.metrics import masked_iou_f1

def main():
    set_seed(0)
    device = torch.device("cpu")

    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=str(NUSCENES_ROOT), verbose=False)
    bev = BEVSpec()

    # Overfit
    scene = nusc.scene[0]
    tok = scene["first_sample_token"]
    tokens = []
    for _ in range(50):
        tokens.append(tok)
        s = nusc.get("sample", tok)
        tok = s["next"]
        if tok == "":
            break
    label_dir = Path("labels") / "bev_v0"

    ds = NuScenesSingleFrameBEVDataset(
        nusc=nusc,
        sample_tokens=tokens,
        label_dir=label_dir,
        bev=bev,
        img_size=(256,448),
    )

    dl = DataLoader(ds, batch_size=4, shuffle=True, num_workers=0)

    model = BEVBaseline().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    out_dir = ARTIFACTS_DIR / "overfit"
    out_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    for step in range(300):
        batch = next(iter(dl))
        img = batch["img"].to(device)
        occ = batch["occ"].to(device)
        mask = batch["known_mask"].to(device)

        logits = model(img)

        if logits.shape != occ.shape:
            raise RuntimeError(f"Shape mismatch: logits {logits.shape} vs occ {occ.shape}")

        loss = masked_bce_with_logits(logits, occ, mask)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 25 == 0:
            with torch.no_grad():
                msum = mask.sum().item()
            print(f"step {step:04d} loss={loss.item():.4f} msum={msum:.1f}")

        if step in {0, 50, 150, 299}:
            save_viz(model, ds, device, out_dir, step)

    print("Done. Check artifacts/overfit/ for snapshots.")

def save_viz(model, ds, device, out_dir: Path, step: int):
    model.eval()
    with torch.no_grad():
        sample = ds[0]
        img = sample["img"][None].to(device)
        occ = sample["occ"][0].cpu().numpy()
        mask = sample["known_mask"][0].cpu().numpy()

        logits = model(img)[0, 0].cpu().numpy()
        prob = 1 / (1 + np.exp(-logits))
        pred = (prob > 0.5).astype(np.float32)

    iou, f1, tp, fp, fn = masked_iou_f1(pred, occ, mask)
    print(f"[viz step {step:04d}] masked IoU={iou:.3f} F1={f1:.3f} (tp={tp} fp={fp} fn={fn})")

    fig = plt.figure(figsize=(9, 3))
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.set_title("GT occ")
    ax1.imshow(occ, origin="lower")
    ax1.axis("off")

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.set_title("Pred (p>0.5)")
    ax2.imshow(pred, origin="lower")
    ax2.axis("off")

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.set_title("known_mask")
    ax3.imshow(mask, origin="lower")
    ax3.axis("off")

    out_path = out_dir / f"step_{step:04d}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

    model.train()


if __name__ == "__main__":
    main()