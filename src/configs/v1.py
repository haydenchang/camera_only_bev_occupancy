from dataclasses import dataclass

@dataclass(frozen=True)
class V1Config:
    seed: int = 0
    img_h: int = 256
    img_w: int = 448
    batch_size: int = 4
    lr: float = 1e-3
    num_epochs: int = 3
    num_workers: int = 0  # windows safe
    label_dir: str = "labels/bev_v0"
    train_split: str = "splits/mini_train.txt"
    val_split: str = "splits/mini_val.txt"
