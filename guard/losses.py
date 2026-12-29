"""Loss terms (paper Section 3.3)."""
import numpy as np
import torch
import torch.nn.functional as F

from .config import BAND_PX, DELTA, DEVICE, LV, N_CLASSES, ZONE_CAP


def autocast():
    """bfloat16 mixed precision on the GPU; plain float32 on the CPU."""
    return torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda")


def dice_loss(logits, target):
    """Soft Dice loss over the three foreground structures (batch-level)."""
    p = logits.float().softmax(1)
    onehot = F.one_hot(target, N_CLASSES).permute(0, 3, 1, 2).float()
    inter = (p * onehot).sum((0, 2, 3))
    denom = p.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    return 1 - ((2 * inter + 1) / (denom + 1))[1:].mean()


def seg_loss_from_logits(logits, target):
    """L_seg = cross-entropy + soft Dice."""
    return F.cross_entropy(logits.float(), target) + dice_loss(logits, target)


def segmentation_loss(model, images, masks):
    with autocast():
        logits = model(images)
    return seg_loss_from_logits(logits, masks)


def lv_volume_straight_through(logits, voxel_ml, band_px=BAND_PX):
    """LV volume (mL) whose value is the hard (argmax) volume but whose gradient is soft.

    Forward: number of pixels labelled LV after argmax, times the voxel volume -- exactly the volume used
    for EF and the guideline decision. Backward: gradient of the summed soft LV probability, restricted to a
    band of +-band_px pixels around the predicted LV border (straight-through estimator, Bengio et al.,
    2013). The band is the predicted mask dilated minus the mask eroded, recomputed at every call.
    """
    p = logits.float().softmax(1)
    hard = (p.argmax(1) == LV).float()
    if hard.sum() > 0:
        m, k = hard.unsqueeze(1), 2 * band_px + 1
        dilated = F.max_pool2d(m, k, 1, band_px)
        eroded = 1 - F.max_pool2d(1 - m, k, 1, band_px)
        band = (dilated - eroded).squeeze(1).detach()
    else:
        band = torch.ones_like(hard)
    soft = (p[:, LV] * band).sum()
    return (hard.sum() + soft - soft.detach()) * voxel_ml


def safe_zone_penalty(ef, lower, upper):
    """V_p(e) = min(C, ((L - e)+ + (e - U)+) / DELTA) (Equation 6): zero inside the safe zone."""
    v = ef.new_zeros(())
    if np.isfinite(lower):
        v = v + F.relu(lower - ef)
    if np.isfinite(upper):
        v = v + F.relu(ef - upper)
    return torch.clamp(v / DELTA, max=ZONE_CAP)


def pct_loss(student_logits, teacher_logits, target):
    """Positive-congruent training (Yan et al., 2021) for segmentation: KL divergence towards the deployed
    model f0, averaged over the pixels that f0 labels correctly."""
    kl = F.kl_div(student_logits.float().log_softmax(1), teacher_logits.float().softmax(1),
                  reduction="none").sum(1)
    correct = (teacher_logits.argmax(1) == target).float()
    return (kl * correct).sum() / correct.sum().clamp_min(1.0)
