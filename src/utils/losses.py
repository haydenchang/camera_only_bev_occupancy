import torch
import torch.nn.functional as F

def masked_bce_with_logits(logits, target, mask, eps: float = 1e-6):
    """

    :param logits: (b, 1, H, W)
    :param target: (B, 1, H, W) float in {0, 1}
    :param mask:  (B, 1, H, W) float in {0, 1}
    """
    per_cell = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    masked = per_cell * mask
    denom = mask.sum().clamp_min(eps)
    return masked.sum() / denom