"""GPU-аугментация батчей изображений (в точности как в ноутбуках проекта).

Геометрическая часть: независимое случайное аффинное преобразование на
каждое изображение батча (поворот ±8°, сдвиг ±6%, масштаб [0.92, 1.08]),
билинейная интерполяция, паддинг — репликация границы. Фотометрическая
часть: случайный gain/bias вокруг среднего изображения (контраст ±20%,
яркость ±0.15) + аддитивный гауссов шум (sigma=0.02).

В mask/roi-сериях ноутбуков дополнительно применялся явный случайный
zoom-in/zoom-out 10–15% (масштаб домножается на 1 ± U(0.10, 0.15), знак —
подброс монеты) — параметр ``zoom``.
"""
import math

import torch
import torch.nn.functional as F


def augment_batch(x, rot_deg=8.0, translate=0.06, scale=(0.92, 1.08),
                  zoom=None, brightness=0.15, contrast=0.2, noise_std=0.02):
    """Случайная геометрическая + фотометрическая аугментация батча на GPU.

    :param x: (B, 1, H, W) float32 в [0, 1]
    :param zoom: None (P1, без zoom) или кортеж (lo, hi), например
        (0.10, 0.15) для серий P2/P3 — дополнительный случайный
        zoom-in/zoom-out: масштаб домножается на 1 ± U(lo, hi)
    :return: аугментированный батч (клэмп в [0, 1])
    """
    b, dev = x.size(0), x.device

    angle = (torch.rand(b, device=dev) * 2 - 1) * math.radians(rot_deg)
    s = torch.empty(b, device=dev).uniform_(*scale)
    if zoom is not None:
        zoom_mag = torch.empty(b, device=dev).uniform_(*zoom)
        zoom_dir = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
        s = s * (1.0 + zoom_dir * zoom_mag)
    tx = (torch.rand(b, device=dev) * 2 - 1) * translate
    ty = (torch.rand(b, device=dev) * 2 - 1) * translate
    cos, sin = torch.cos(angle) * s, torch.sin(angle) * s
    theta = torch.stack([torch.stack([cos, -sin, tx], dim=1),
                         torch.stack([sin,  cos, ty], dim=1)], dim=1)
    grid = F.affine_grid(theta, size=x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode='bilinear', padding_mode='border', align_corners=False)

    gain = 1.0 + (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * contrast
    bias = (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * brightness
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * gain + mean + bias
    if noise_std > 0:
        x = x + noise_std * torch.randn_like(x)
    return x.clamp_(0.0, 1.0)
