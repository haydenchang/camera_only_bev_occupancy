from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from nuscenes.nuscenes import NuScenes

from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION
from src.data.bev_spec import BEVSpec
from src.data.sequence5_dataset import NuScenesSequence5Dataset
from src.models.bev_baseline import BEVBaseline
from src.eval_v1 import read_tokens
from src.utils.slices import make_distance_bin_masks

def flip_rate(pred_a: np.ndarray, pred_b: np.ndarray, mask: np.ndarray) -> float:
    """
    pred_a, pred_b, mask: HxW {0,1}
    """
    m = mask.astype(bool)
    if m.sum() == 0:
        return 0.0
    return float((pred_a[m] != pred_b[m]).mean())

@torch.no_grad()
def main():
    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=str(NUSCENES_ROOT), verbose=False)
    bev = BEVSpec()

    center_tokens = read_tokens(Path("splits") / "mini_val.txt")
    ds = NuScenesSequence5Dataset(
        nusc=nusc,
        center_tokens=center_tokens,
        label_dir=Path("labels") / "bev_v0",
        bev=bev,
        img_size=(256,448),
    )
    dl = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)

    model = BEVBaseline()
    model.load_state_dict(torch.load(Path("results") / "v1_ckpt.pt", map_location="cpu"))
    model.eval()

    bins = [(0,10), (10,20), (20,30), (30,50)]
    bin_masks = make_distance_bin_masks(bev, bins)

    all_v1 = []
    all_vt0 = []
    by_bin = {name: {"v1": [], "vt0": []} for name, _ in bin_masks}

    for batch in dl:
        imgs5 = batch["imgs5"]
        mask_tm1 = batch["mask_tm1"].numpy()[:, 0]
        mask_t = batch["mask_t"].numpy()[:, 0]

        mask_int = (mask_tm1.astype(np.uint8) & mask_t.astype(np.uint8))

        # Indices: [t-2,t-1,t,t+1,t+2] -> 0,1,2,3,4
        img_tminus2 = imgs5[:, 0]
        img_tminus1 = imgs5[:, 1]
        img_t = imgs5[:, 2]
        img_tplus1 = imgs5[:, 3]

        # v1 predictions at t-1 and t
        logits_tm1 = model(img_tminus1)[:, 0].cpu().numpy()
        logits_t = model(img_t)[:, 0].cpu().numpy()

        pred_v1_tm1 = (1 / (1 + np.exp(-logits_tm1)) > 0.5).astype(np.uint8)
        pred_v1_t = (1 / (1 + np.exp(-logits_t)) > 0.5).astype(np.uint8)

        # vT0 windowed predictions:
        # vT0(t-1): avg logits of (t-2,t-1,t)
        logits_tminus2 = model(img_tminus2)[:, 0].cpu().numpy()
        logits_vt0_tm1 = (logits_tminus2 + logits_tm1 + logits_t) / 3.0
        pred_vt0_tm1 = (1 / (1 + np.exp(-logits_vt0_tm1)) > 0.5).astype(np.uint8)

        # vT0(t): avg logits of (t-1,t,t+1)
        logits_tplus1 = model(img_tplus1)[:, 0].cpu().numpy()
        logits_vt0_t = (logits_tm1 + logits_t + logits_tplus1) / 3.0
        pred_vt0_t = (1 / (1 + np.exp(-logits_vt0_t)) > 0.5).astype(np.uint8)

        # compute flip rates per sample
        B = pred_v1_t.shape[0]
        for b in range(B):
            m = mask_int[b]
            fr_v1 = flip_rate(pred_v1_tm1[b], pred_v1_t[b], m)
            fr_vt0 = flip_rate(pred_vt0_tm1[b], pred_vt0_t[b], m)
            all_v1.append(fr_v1)
            all_vt0.append(fr_vt0)

            for name, bm in bin_masks:
                m_bin = (m & bm).astype(np.uint8)
                if m_bin.sum() == 0:
                    continue
                by_bin[name]["v1"].append(flip_rate(pred_v1_tm1[b], pred_v1_t[b], m_bin))
                by_bin[name]["vt0"].append(flip_rate(pred_vt0_tm1[b], pred_vt0_t[b], m_bin))

    out = {
        "masking": "intersection(mask_tm1, mask_t)",
        "num_samples": len(center_tokens),
        "flip_rate_v1_mean": float(np.mean(all_v1)) if all_v1 else 0.0,
        "flip_rate_vT0_mean": float(np.mean(all_vt0)) if all_vt0 else 0.0,
        "by_distance_bin": {},
    }

    for name in by_bin:
        out["by_distance_bin"][name] = {
            "v1_mean": float(np.mean(by_bin[name]["v1"])) if by_bin[name]["v1"] else None,
            "vT0_mean": float(np.mean(by_bin[name]["vt0"])) if by_bin[name]["vt0"] else None,
            "num_samples_with_support": int(min(len(by_bin[name]["v1"]), len(by_bin[name]["vt0"]))),
        }

    Path("results").mkdir(parents=True, exist_ok=True)
    with open(Path("results") / "stability_flicker_v1_vs_vT0.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("Wrote results/stability_flicker_v1_vs_vT0.json")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()