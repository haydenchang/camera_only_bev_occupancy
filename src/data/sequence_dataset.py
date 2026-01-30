from pathlib import Path
import torch
from torch.utils.data import Dataset

from src.data.nuscenes_dataset import NuScenesSingleFrameBEVDataset

class NuScenesSequence3Dataset(Dataset):
    """
    Returns 3 frame sequence [prev, curr, next] for CAM_FRONT.
    Labels correspond to the center (curr) frame only
    """
    def __init__(self, nusc, center_tokens, label_dir: Path, bev, img_size = (256, 448)):
        self.nusc = nusc
        self.center_tokens = list(center_tokens)
        self.label_dir = Path(label_dir)
        self.bev = bev
        self.img_size = img_size

        # Reuse single frame loader helpers (image + Label)
        self.single = NuScenesSingleFrameBEVDataset(
            nusc=nusc,
            sample_tokens=self.center_tokens,
            label_dir=self.label_dir,
            bev=self.bev,
            img_size=self.img_size
        )

    def __len__(self):
        return len(self.center_tokens)

    def __get_prev_next_tokens(self, center_token: str):
        sample = self.nusc.get("sample", center_token)
        prev_tok = sample["prev"]
        next_tok = sample["next"]

        if prev_tok == "":
            prev_tok = center_token
        if next_tok == "":
            next_tok = center_token

        return prev_tok, center_token, next_tok

    def __getitem__(self, idx):
        center_token = self.center_tokens[idx]
        t0, t1, t2 = self.__get_prev_next_tokens(center_token)

        img0 = self.single._load_image(t0)
        img1 = self.single._load_image(t1)
        img2 = self.single._load_image(t2)

        imgs = torch.stack([img0, img1, img2], dim=0)

        occ, known = self.single._load_label(t1)

        return {
            "imgs": imgs,
            "occ": occ,
            "known_mask": known,
            "token": t1,
            "prev_token": t0,
            "next_token": t2
        }