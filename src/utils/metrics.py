import numpy as np

def masked_iou_f1(pred_bin: np.ndarray, gt_bin: np.ndarray, mask: np.ndarray, eps: float = 1e-6):
    """
    pred_bin, gt_bin, mask: HxW arrays, values in {0,1}
    Computes metrics on cells where mask==1.
    """
    m = mask.astype(bool)
    p = pred_bin[m].astype(bool)
    g = gt_bin[m].astype(bool)

    tp = np.logical_and(p, g).sum()
    fp = np.logical_and(p, np.logical_not(g)).sum()
    fn = np.logical_and(np.logical_not(p), g).sum()

    iou = tp / (tp + fp + fn + eps)
    f1 = (2 * tp) / (2 * tp + fp + fn + eps)
    return float(iou), float(f1), int(tp), int(fp), int(fn)
