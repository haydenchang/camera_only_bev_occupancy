from pathlib import Path
from nuscenes.nuscenes import NuScenes

from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION
from src.data.splits import make_mini_splits, save_tokens


def main():
    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=str(NUSCENES_ROOT), verbose=False)

    # Deterministic choice: first 3 scenes for train, 4th for val.
    # (You can change these later, but keep them fixed once you start reporting numbers.)
    train_scene_indices = [0, 1, 2]
    val_scene_indices = [3]

    train_tokens, val_tokens = make_mini_splits(
        nusc,
        train_scene_indices=train_scene_indices,
        val_scene_indices=val_scene_indices,
        max_samples_per_scene=200,
        stride=1,
    )

    out_dir = Path("splits")
    save_tokens(train_tokens, out_dir / "mini_train.txt")
    save_tokens(val_tokens, out_dir / "mini_val.txt")

    print("mini_train samples:", len(train_tokens))
    print("mini_val samples:", len(val_tokens))
    print("wrote:", out_dir)


if __name__ == "__main__":
    main()
