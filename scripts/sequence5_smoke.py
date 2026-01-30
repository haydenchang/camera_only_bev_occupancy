from pathlib import Path
from torch.utils.data import DataLoader
from nuscenes.nuscenes import NuScenes
import matplotlib.pyplot as plt

from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION, ARTIFACTS_DIR
from src.data.bev_spec import BEVSpec
from src.data.sequence5_dataset import NuScenesSequence5Dataset
from src.eval_v1 import read_tokens


def main():
    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=str(NUSCENES_ROOT), verbose=False)
    bev = BEVSpec()

    tokens = read_tokens(Path("splits") / "mini_val.txt")
    ds = NuScenesSequence5Dataset(
        nusc=nusc,
        center_tokens=tokens,
        label_dir=Path("labels") / "bev_v0",
        bev=bev,
        img_size=(256, 448),
    )
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    b = next(iter(dl))

    print("imgs5:", tuple(b["imgs5"].shape))
    print("token_tm1:", b["token_tm1"][0])
    print("token_t:", b["token_t"][0])
    print("mask_tm1:", tuple(b["mask_tm1"].shape), "mask_t:", tuple(b["mask_t"].shape))

    out_dir = ARTIFACTS_DIR / "sequence5_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(12, 3))
    for i in range(5):
        ax = fig.add_subplot(1, 5, i + 1)
        ax.set_title(["t-2", "t-1", "t", "t+1", "t+2"][i])
        img = b["imgs5"][0, i].permute(1, 2, 0).numpy()
        ax.imshow(img)
        ax.axis("off")

    out_path = out_dir / "seq5_frames.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
