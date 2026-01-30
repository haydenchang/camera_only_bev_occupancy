from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from nuscenes.nuscenes import NuScenes

from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION
from src.utils.metrics import masked_iou_f1
from src.data.bev_spec import BEVSpec
from src.data.nuscenes_dataset import NuScenesSingleFrameBEVDataset


def read_tokens(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


@torch.no_grad()
def eval_model(model, nusc, tokens, label_dir: Path, img_size, batch_size=4):
    bev = BEVSpec()
    ds = NuScenesSingleFrameBEVDataset(
        nusc=nusc,
        sample_tokens=tokens,
        label_dir=label_dir,
        bev=bev,
        img_size=img_size,
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model.eval()

    ious, f1s = [], []
    tp_sum = fp_sum = fn_sum = 0

    for batch in dl:
        img = batch["img"]
        occ = batch["occ"].numpy()[:, 0]          # B,H,W
        mask = batch["known_mask"].numpy()[:, 0]  # B,H,W

        logits = model(img).cpu().numpy()[:, 0]
        prob = 1 / (1 + np.exp(-logits))
        pred = (prob > 0.5).astype(np.uint8)

        for b in range(pred.shape[0]):
            iou, f1, tp, fp, fn = masked_iou_f1(pred[b], occ[b], mask[b])
            ious.append(iou)
            f1s.append(f1)
            tp_sum += tp
            fp_sum += fp
            fn_sum += fn

    metrics = {
        "masked_iou_mean": float(np.mean(ious)) if ious else 0.0,
        "masked_f1_mean": float(np.mean(f1s)) if f1s else 0.0,
        "tp": int(tp_sum),
        "fp": int(fp_sum),
        "fn": int(fn_sum),
        "num_samples": int(len(tokens)),
    }
    return metrics
