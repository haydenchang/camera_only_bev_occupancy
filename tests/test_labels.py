import numpy as np
from pathlib import Path

def test_label_stats_sane():
    label_dir = Path("labels") / "bev_v0"
    files = list(label_dir.glob("*.npz"))
    assert len(files) > 0

    occ_fracs = []
    known_fracs = []

    for f in files[:50]:
        data = np.load(f)
        occ = data["occ"]
        mask = data["known_mask"]

        occ_fracs.append(occ.mean())
        known_fracs.append(mask.mean())

    occ_mean = float(np.mean(occ_fracs))
    known_mean = float(np.mean(known_fracs))

    # sanity bounds, not exact values
    assert 0.02 < occ_mean < 0.20
    assert known_mean > occ_mean
