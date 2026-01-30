from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from nuscenes.nuscenes import NuScenes

from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION
from src.data.bev_spec import BEVSpec
from src.data.sequence_dataset import NuScenesSequence3Dataset
from src.models.bev_baseline import BEVBaseline
from src.utils.metrics import masked_iou_f1
from src.eval_v1 import read_tokens

@torch.no_grad()
def eval_vt0(model, nusc, center_tokens, label_dir: Path, img_size, batch_size=2):
    bev = BEVSpec()
    ds = NuScenesSequence3Dataset(
        nusc=nusc,
        center_tokens=center_tokens,
        label_dir=label_dir,
        bev=bev,
        img_size=img_size,
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    ious, f1s = [], []
    tp_sum = fp_sum = fn_sum = 0

    model.eval()

    for batch in dl:
        imgs = batch["imgs"]
        occ = batch["occ"].numpy()[:, 0]
        mask = batch["known_mask"].numpy()[:, 0]

        logits_list = []
        for t in range(3):
            img_t = imgs[:, t]
            logits_t = model(img_t)
            logits_list.append(logits_t)

        logits_avg = torch.stack(logits_list, dim=0).mean(dim=0)

        logits_np = logits_avg[:, 0].cpu().numpy()
        prob = 1 / (1 + np.exp(-logits_np))
        pred = (prob > 0.5).astype(np.uint8)

        for b in range(pred.shape[0]):
            iou, f1, tp, fp, fn = masked_iou_f1(pred[b], occ[b], mask[b])
            ious.append(iou)
            f1s.append(f1)
            tp_sum += tp
            fp_sum += fp
            fn_sum += fn

    return {
        "masked_iou_mean": float(np.mean(ious)) if ious else 0.0,
        "masked_f1_mean": float(np.mean(f1s)) if f1s else 0.0,
        "tp": int(tp_sum),
        "fp": int(fp_sum),
        "fn": int(fn_sum),
        "num_samples": int(len(center_tokens)),
    }

def main():
    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=str(NUSCENES_ROOT), verbose=False)
    val_tokens = read_tokens(Path("splits") / "mini_val.txt")

    model = BEVBaseline()
    model.load_state_dict(torch.load(Path("results") / "v1_ckpt.pt", map_location="cpu"))

    metrics = eval_vt0(
        model=model,
        nusc=nusc,
        center_tokens=val_tokens,
        label_dir=Path("labels") / "bev_v0",
        img_size=(256, 448),
        batch_size=2
    )

    Path("results").mkdir(parents=True, exist_ok=True)
    with open(Path("results") / "vT0_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("vT0 metrics:", json.dumps(metrics, indent=2))
    print("Wrote results/vT0_metrics.json")

if __name__ == "__main__":
    main()