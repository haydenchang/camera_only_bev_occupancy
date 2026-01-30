from pathlib import Path
from nuscenes.nuscenes import NuScenes

from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION
from src.data.bev_spec import BEVSpec
from src.data.label_bev import cache_bev_labels


def read_tokens(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def main():
    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=str(NUSCENES_ROOT), verbose=False)
    bev = BEVSpec()

    train_tokens = read_tokens(Path("splits") / "mini_train.txt")
    val_tokens = read_tokens(Path("splits") / "mini_val.txt")
    all_tokens = train_tokens + val_tokens

    out_dir = Path("labels") / "bev_v0"
    cache_bev_labels(nusc, all_tokens, out_dir, bev)

    print("Cached labels for:", len(all_tokens), "samples")


if __name__ == "__main__":
    main()
