from pathlib import Path
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from nuscenes.nuscenes import NuScenes
from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION, ARTIFACTS_DIR
from src.data.bev_spec import BEVSpec
from src.data.nuscenes_dataset import NuScenesSingleFrameBEVDataset

def main():
    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=str(NUSCENES_ROOT), verbose=False)
    bev = BEVSpec()

    scene = nusc.scene[0]
    tok = scene["first_sample_token"]
    tokens = []
    for _ in range(20):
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
        img_size=(256,448)
    )

    dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)

    batch = next(iter(dl))
    img = batch["img"]
    occ = batch["occ"]
    known = batch["known_mask"]

    print("img:", tuple(img.shape), img.dtype, img.min().item(), img.max().item())
    print("occ:", tuple(occ.shape), occ.dtype, occ.min().item(), occ.max().item())
    print("known:", tuple(known.shape), known.dtype, known.min().item(), known.max().item())
    print("token[0]:", batch["token"][0])

    out_dir = ARTIFACTS_DIR / "dataloader_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    img0 = img[0].permute(1, 2, 0).numpy()
    occ0 = occ[0, 0].numpy()
    known0 = known[0, 0].numpy()

    fig = plt.figure(figsize=(10,3))
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.set_title("CAM_FRONT (resized)")
    ax1.imshow(img0)
    ax1.axis("off")

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.set_title("occ")
    ax2.imshow(occ0, origin="lower")
    ax2.axis("off")

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.set_title("known_mask")
    ax3.imshow(known0, origin="lower")
    ax3.axis("off")

    out_path = out_dir / "batch0_vis.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

    print("Saved:", out_path)

if __name__ == "__main__":
    main()