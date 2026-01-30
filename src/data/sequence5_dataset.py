from pathlib import Path
import torch
from torch.utils.data import Dataset

from src.data.nuscenes_dataset import NuScenesSingleFrameBEVDataset

class NuScenesSequence5Dataset(Dataset):
    '''
    Returns 5 frame chain [t-2, t-1, t, t+1, t+2] for CAM_FRONT.
    Also returns occ/mask for t-1 and t (for flicker masking + optional metrics)
    '''
    def __init__(self, nusc, center_tokens, label_dir: Path, bev, img_size = (256, 448)):
        self.nusc = nusc
        self.center_tokens = list(center_tokens)
        self.label_dir = Path(label_dir)
        self.bev = bev
        self.img_size = img_size

        self.single = NuScenesSingleFrameBEVDataset(
            nusc=nusc,
            sample_tokens=self.center_tokens,
            label_dir=self.label_dir,
            bev=self.bev,
            img_size=self.img_size
        )

    def __len__(self):
        return len(self.center_tokens)

    def _safe_prev(self, tok: str) -> str:
        s = self.nusc.get("sample", tok)
        return s["prev"] if s["prev"] != "" else tok

    def _safe_next(self, tok: str) -> str:
        s = self.nusc.get("sample", tok)
        return s["next"] if s["next"] != "" else tok

    def __getitem__(self, idx):
        t = self.center_tokens[idx]
        t_minus_1 = self._safe_prev(t)
        t_minus_2 = self._safe_prev(t_minus_1)
        t_plus_1 = self._safe_next(t)
        t_plus_2 = self._safe_next(t_plus_1)

        toks = [t_minus_2, t_minus_1, t, t_plus_1, t_plus_2]
        imgs = [self.single._load_image(x) for x in toks]
        imgs5 = torch.stack(imgs, dim=0)

        occ_tm1, mask_tm1 = self.single._load_label(t_minus_1)
        occ_t, mask_t = self.single._load_label(t)

        return {
            "imgs5": imgs5,
            "token_t": t,
            "token_tm1": t_minus_1,
            "occ_t": occ_t,
            "mask_t": mask_t,
            "occ_tm1": occ_tm1,
            "mask_tm1": mask_tm1
        }