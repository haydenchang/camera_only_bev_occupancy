from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2

from nuscenes.nuscenes import NuScenes
from src.data.bev_spec import BEVSpec

class NuScenesSingleFrameBEVDataset(Dataset):
    def __init__(
        self,
        nusc: NuScenes,
        sample_tokens,
        label_dir: Path,
        bev: BEVSpec,
        img_size=(256, 448),
    ):
        self.nusc = nusc
        self.sample_tokens = list(sample_tokens)
        self.label_dir = Path(label_dir)
        self.bev = bev
        self.img_h, self.img_w = img_size

    def __len__(self):
        return len(self.sample_tokens)

    def _load_image(self, sample_token: str):
        sample = self.nusc.get("sample", sample_token)
        cam_token = sample["data"]["CAM_FRONT"]
        cam_sd = self.nusc.get("sample_data", cam_token)
        img_path = Path(self.nusc.dataroot) / cam_sd["filename"]
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_rgb = cv2.resize(img_rgb, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)

        # Normalize to [0, 1]
        img = img_rgb.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        return torch.from_numpy(img)

    def _load_label(self, sample_token: str):
        path = self.label_dir / f"{sample_token}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing label cache: {path}")

        data = np.load(path)
        occ = data["occ"].astype(np.float32)
        known = data["known_mask"].astype(np.float32)

        occ = torch.from_numpy(occ)[None, :, :]
        known = torch.from_numpy(known)[None, :, :]
        return occ, known

    def __getitem__(self, index):
        tok = self.sample_tokens[index]
        img = self._load_image(tok)
        occ, known = self._load_label(tok)
        return {
            "img": img,
            "occ": occ,
            "known_mask": known,
            "token": tok,
        }