"""FG-ARI and mBO of one clip (numpy)."""
import numpy as np

from ari import compute_ari  # STEVE's ARI (evaluate branch of the official repo)


def clip_scores(gt_ids, pred_masks):
    """gt_ids: (T, H, W) integer object ids, 0 = background.  pred_masks: (T, K, H, W) soft slot masks.

    Every pixel is assigned to its arg-max slot; both scores are computed over the whole clip (T frames together,
    so a slot must keep the same object across frames).
      FG-ARI: adjusted Rand index over the ground-truth foreground pixels (as in STEVE's eval_fgari_video.py).
      mBO:    every ground-truth object mask is matched to the predicted slot mask with the highest IoU;
              the clip score is the mean of these best IoUs over the objects (background is not an object).
    Returns (fg_ari, mbo), or None if the clip has no foreground pixel.
    """
    gt = np.asarray(gt_ids).reshape(-1)
    K = pred_masks.shape[1]
    pred = np.asarray(pred_masks).argmax(axis=1).reshape(-1)
    fg = gt > 0
    if not fg.any():
        return None

    # FG-ARI
    gt_u, gt_inv = np.unique(gt[fg], return_inverse=True)
    pr_u, pr_inv = np.unique(pred[fg], return_inverse=True)
    table = np.zeros((len(gt_u), len(pr_u)), dtype=np.int64)
    np.add.at(table, (gt_inv, pr_inv), 1)
    ari = compute_ari(table)
    ari = 0.0 if np.isnan(ari) else float(ari)

    # mBO
    pred_area = np.bincount(pred, minlength=K)
    best = []
    for obj in gt_u:
        m = gt == obj
        inter = np.bincount(pred[m], minlength=K)
        union = m.sum() + pred_area - inter
        best.append((inter / union).max())
    return ari, float(np.mean(best))
