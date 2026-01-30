from pathlib import Path
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from nuscenes.nuscenes import NuScenes

from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION, ARTIFACTS_DIR
from src.data.bev_spec import BEVSpec
from src.data.sequence_dataset import NuScenesSequence3Dataset
from src.eval_v1 import read_tokens

def main():
    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=str(NUSCENES_ROOT), verbose=False)
    bev = BEVSpec()

    center_tokens = read_tokens(Path("splits") / "mini_val.txt")
    label_dir = Path("labels") / "bev_v0"

    ds = NuScenesSequence3Dataset(nusc, center_tokens, label_dir, bev, img_size=(256,448))
    dl = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)

    batch = next(iter(dl))
    imgs = batch["imgs"]
    print("imgs:", tuple(imgs.shape))
    print("occ:", tuple(batch["occ"].shape))
    print("known:", tuple(batch["known_mask"].shape))
    print("token[0]:", batch["token"][0])
    print("prev/next[0]:", batch["prev_token"][0], batch["next_token"][0])

    out_dir = ARTIFACTS_DIR / "sequence_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(9, 3))
    for t in range(3):
        ax = fig.add_subplot(1, 3, t+1)
        ax.set_title(["prev", "img", "next"][t])
        img = imgs[0, t].permute(1, 2, 0).numpy()
        ax.imshow(img)
        ax.axis("off")

    out_path = out_dir / "seq0_frames.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

    print("Saved:", out_path)

if __name__ == "__main__":
    main()