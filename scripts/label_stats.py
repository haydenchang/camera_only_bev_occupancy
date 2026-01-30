from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def main():
    label_dir = Path("labels") / "bev_v0"
    paths = sorted(label_dir.glob("*.npz"))
    if not paths:
        raise RuntimeError(f"No labels found in {label_dir}")

    occ_fracs = []
    known_fracs = []

    for p in paths:
        d = np.load(p)
        occ = d["occ"].astype(np.float32)
        known = d["known_mask"].astype(np.float32)

        occ_fracs.append(float(occ.mean()))
        known_fracs.append(float(known.mean()))

    occ_fracs = np.array(occ_fracs)
    known_fracs = np.array(known_fracs)

    print("=== LABEL STATS ===")
    print("num samples:", len(paths))
    print("occ mean:", occ_fracs.mean(), "min:", occ_fracs.min(), "max:", occ_fracs.max())
    print("known mean:", known_fracs.mean(), "min:", known_fracs.min(), "max:", known_fracs.max())

    out_dir = Path("artifacts") / "label_stats"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Histogram of occupied fraction
    plt.figure(figsize=(6, 4))
    plt.hist(occ_fracs, bins=30)
    plt.title("Occupied fraction per sample (occ.mean)")
    plt.xlabel("occ fraction")
    plt.ylabel("count")
    out_path = out_dir / "occ_fraction_hist.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    print("Saved:", out_path)


if __name__ == "__main__":
    main()
