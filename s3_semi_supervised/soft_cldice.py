import torch
import torch.nn as nn
import torch.nn.functional as F

# Reference: https://github.com/jocpae/clDice


def soft_erode(img):
    """Morphological erosion via negative max pooling."""
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def soft_dilate(img):
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def soft_open(img):
    return soft_dilate(soft_erode(img))


def soft_skel(img, iter_):
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for j in range(iter_):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_dice(y_true, y_pred, smooth=1.):
    intersection = (y_true * y_pred).sum()
    return 1. - (2. * intersection + smooth) / (y_true.sum() + y_pred.sum() + smooth)


class Soft_clDice(nn.Module):
    """Soft centerline Dice loss for single-channel vessel segmentation.
    Adapted from Benchmark (removed [:, 1:, ...] multi-class slicing).
    Input: prediction (B, 1, H, W) logits, target (B, 1, H, W) binary.
    """
    def __init__(self, iter_=5, alpha=0.5, smooth=1.):
        super().__init__()
        self.iter = iter_
        self.smooth = smooth
        self.alpha = alpha

    def forward(self, prediction, target):
        prediction = torch.sigmoid(prediction)

        dice = soft_dice(target, prediction)
        skel_pred = soft_skel(prediction, self.iter)
        skel_true = soft_skel(target, self.iter)

        # Single-channel: no [:, 1:, ...] slicing needed
        tprec = (torch.sum(skel_pred * target) + self.smooth) / \
                (torch.sum(skel_pred) + self.smooth)
        tsens = (torch.sum(skel_true * prediction) + self.smooth) / \
                (torch.sum(skel_true) + self.smooth)

        cl_dice = 1. - 2.0 * (tprec * tsens) / (tprec + tsens)
        return (1.0 - self.alpha) * dice + self.alpha * cl_dice
