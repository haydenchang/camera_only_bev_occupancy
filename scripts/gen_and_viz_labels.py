from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from nuscenes.nuscenes import NuScenes

from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION, ARTIFACTS_DIR
from src.data.bev_spec import BEVSpec
from src.data.label_bev import cache_bev_labels

def main():
    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=str(NUSCENES_ROOT), verbose = False)
    bev = BEVSpec()

    # 20 samples from first scene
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
    cache_bev_labels(nusc, tokens, label_dir, bev)

    out_dir = ARTIFACTS_DIR / "bev_label_viz"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Visualize first 10
    for i, tok in enumerate(tokens[:10]):
        data = np.load(label_dir / f"{tok}.npz")
        occ = data["occ"]
        known = data["known_mask"]

        fig = plt.figure(figsize = (8, 4))
        ax1 = fig.add_subplot(1, 2, 1)
        ax1.set_title("occ (1 = hit cell)")
        ax1.imshow(occ, origin = "lower")
        ax1.axis("off")

        ax2 = fig.add_subplot(1, 2, 2)
        ax2.set_title("known_mask (v0)")
        ax2.imshow(known, origin = "lower")
        ax2.axis("off")

        out_path = out_dir / f"bev_{i}_{tok[:8]}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi = 150)
        plt.close(fig)

    print("Wrote label viz to:", out_dir)

if __name__ == "__main__":
    main()