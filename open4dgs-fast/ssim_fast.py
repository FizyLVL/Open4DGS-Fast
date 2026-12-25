"""SSIM torchmetrics (гаусс 11x11, sigma 1.5, отражение по краям) в двух проходах 11x1 и 1x11.

Гауссово ядро раскладывается в произведение точно, поэтому это то же число: отличается только
округление float32 (сложений 22 вместо 121). Для эталонного кадра градиент не нужен, его
свёртки в граф не входят. Память: меньше промежуточных тензоров, чем в исходном варианте.
"""
import os

import torch
import torch.nn.functional as F


GROUPED = os.environ.get("SSIM_GROUPED") == "1"      # какой из двух способов быстрее на видеокарте, показывает bench_train.py


def _blur(x, g):
    n, c, h, w = x.shape
    if GROUPED:
        return F.conv2d(F.conv2d(x, g[None, None, :, None].expand(c, 1, -1, 1), groups=c),
                        g[None, None, None, :].expand(c, 1, 1, -1), groups=c)
    x = x.reshape(n * c, 1, h, w)
    x = F.conv2d(F.conv2d(x, g[None, None, :, None]), g[None, None, None, :])
    return x.reshape(n, c, *x.shape[-2:])


def structural_similarity_index_measure(preds, target, data_range=1.0):
    if preds.shape != target.shape or preds.ndim != 4:
        raise ValueError(f"SSIM: {tuple(preds.shape)} и {tuple(target.shape)}")
    d = torch.arange(-5, 6, dtype=preds.dtype, device=preds.device)
    g = torch.exp(-(d / 1.5).pow(2) / 2)
    g = g / g.sum()
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    p = F.pad(preds, (5, 5, 5, 5), mode="reflect")
    with torch.no_grad():
        t = F.pad(target, (5, 5, 5, 5), mode="reflect")
        mt, tt = _blur(torch.cat((t, t * t)), g).chunk(2)
        mt2 = mt.pow(2)
        vt = torch.clamp(tt - mt2, min=0.0)
    mp, pp, pt = _blur(torch.cat((p, p * p, p * t)), g).chunk(3)
    mp2, mpt = mp.pow(2), mp * mt
    vp, cov = torch.clamp(pp - mp2, min=0.0), pt - mpt
    full = ((2 * mpt + c1) * (2 * cov + c2)) / ((mp2 + mt2 + c1) * ((vp + vt) + c2))
    return full.reshape(full.shape[0], -1).mean(-1).mean()
