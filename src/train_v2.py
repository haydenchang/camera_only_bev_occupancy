from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader

from nuscenes.nuscenes import NuScenes

from src.utils.repro import set_seed
from src.utils.losses import masked_bce_with_logits
from src.utils.paths import ARTIFACTS_DIR, NUSCENES_ROOT, NUSCENES_VERSION
from src.data.bev_spec import BEVSpec
from src.data.nuscenes_dataset import NuScenesSingleFrameBEVDataset
from src.models.bev_baseline import BEVBaseline
from src.eval_v1 import read_tokens, eval_model
from src.train_v1 import save_gallery  # reuse


def make_oversampled_tokens(train_tokens, hard_tokens, hard_repeat: int = 2):
    """
    Return a list where hard tokens appear more frequently.
    Simple, deterministic oversampling: repeat hard_tokens hard_repeat times + full train_tokens once.
    """
    hard_set = set(hard_tokens)
    base = list(train_tokens)
    hard_list = [t for t in train_tokens if t in hard_set]  # keep only those present in train
    return base + hard_list * hard_repeat


def main():
    seed = 0
    set_seed(seed)
    device = torch.device("cpu")

    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=str(NUSCENES_ROOT), verbose=False)
    bev = BEVSpec()

    train_tokens = read_tokens(Path("splits") / "mini_train.txt")
    val_tokens = read_tokens(Path("splits") / "mini_val.txt")
    hard_tokens = read_tokens(Path("splits") / "hard_train_v1_top20.txt")

    # Oversample
    oversampled_tokens = make_oversampled_tokens(train_tokens, hard_tokens, hard_repeat=2)
    print("Train tokens:", len(train_tokens), "Hard tokens:", len(hard_tokens),
          "Oversampled length:", len(oversampled_tokens))

    label_dir = Path("labels") / "bev_v0"
    train_ds = NuScenesSingleFrameBEVDataset(
        nusc=nusc,
        sample_tokens=oversampled_tokens,
        label_dir=label_dir,
        bev=bev,
        img_size=(256, 448),
    )
    train_dl = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)

    model = BEVBaseline().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    num_epochs = 3
    history = {"val": []}

    for epoch in range(num_epochs):
        model.train()
        losses = []
        for batch in train_dl:
            img = batch["img"].to(device)
            occ = batch["occ"].to(device)
            mask = batch["known_mask"].to(device)

            logits = model(img)
            loss = masked_bce_with_logits(logits, occ, mask)

            opt.zero_grad()
            loss.backward()
            opt.step()

            losses.append(loss.item())

        val_metrics = eval_model(
            model=model,
            nusc=nusc,
            tokens=val_tokens,
            label_dir=label_dir,
            img_size=(256, 448),
            batch_size=4,
        )

        print(f"epoch {epoch+1}/{num_epochs} train_loss={np.mean(losses):.4f} "
              f"val_iou={val_metrics['masked_iou_mean']:.3f} val_f1={val_metrics['masked_f1_mean']:.3f}")
        history["val"].append(val_metrics)

    # Save outputs
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    out_metrics = {
        "seed": seed,
        "oversampling": {"hard_repeat": 2, "hard_tokens": len(hard_tokens), "train_tokens": len(train_tokens)},
        "final_val": history["val"][-1],
        "val_history": history["val"],
    }

    with open(results_dir / "v2_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out_metrics, f, indent=2)

    torch.save(model.state_dict(), results_dir / "v2_ckpt.pt")

    save_gallery(
        model=model,
        nusc=nusc,
        tokens=val_tokens,
        label_dir=label_dir,
        img_size=(256, 448),
        out_dir=ARTIFACTS_DIR / "v2_gallery",
        max_items=20,
    )

    print("Saved results/v2_metrics.json, results/v2_ckpt.pt, artifacts/v2_gallery/")


if __name__ == "__main__":
    main()
