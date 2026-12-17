# -*- coding: utf-8 -*-
"""206-C bozulmalari: 5 aile, 12 tur, 5 siddet.

Bozulmalar modelin gordugu 224 x 224 merkez kirpmaya uygulanir (ImageNet-C ile ayni: parametreler
224 piksellik goruntuler icin tanimlidir, boylece siddet duzeyleri ImageNet-C ile karsilastirilabilir).
ImageNet-C turlerinde parametreler Hendrycks ve Dietterich (2019) ile aynidir; dusuk isik, renk sicakligi,
kenara kaymis kirpma ve kismi ortunme bu calisma icin tanimlanmistir (parametreler asagida).
Her goruntu/tur/siddet icin rastgelelik sabit bir tohumdan turetilir; ayni girdi her zaman ayni ciktiyi verir.

    from bozulmalar import AILELER, uygula
    img224 = uygula(img224, "motion_blur", 3, tohum)
"""
import io
import zlib

import numpy as np
from PIL import Image
from scipy import ndimage

AILELER = {
    "gurultu": ["gaussian_noise", "shot_noise"],
    "bulaniklik": ["defocus_blur", "motion_blur"],
    "dijital": ["jpeg", "pixelate"],
    "fotometrik": ["brightness", "contrast", "low_light", "color_temperature"],
    "geometrik": ["offset_crop", "occlusion"],
}
TURLER = [t for ts in AILELER.values() for t in ts]
AILE = {t: a for a, ts in AILELER.items() for t in ts}

# siddet 1..5 parametreleri
P = {
    "gaussian_noise": [0.08, 0.12, 0.18, 0.26, 0.38],                       # ImageNet-C
    "shot_noise": [60, 25, 12, 5, 3],                                       # ImageNet-C
    "defocus_blur": [(3, 0.1), (4, 0.5), (6, 0.5), (8, 0.5), (10, 0.5)],    # ImageNet-C
    "motion_blur": [(10, 3), (15, 5), (15, 8), (15, 12), (20, 15)],         # ImageNet-C (yaricap, sigma)
    "jpeg": [25, 18, 15, 10, 7],                                            # ImageNet-C (kalite)
    "pixelate": [0.6, 0.5, 0.4, 0.3, 0.25],                                 # ImageNet-C
    "brightness": [0.1, 0.2, 0.3, 0.4, 0.5],                                # ImageNet-C (HSV V artisi)
    "contrast": [0.4, 0.3, 0.2, 0.1, 0.05],                                 # ImageNet-C
    "low_light": [(1.5, 0.01), (2.0, 0.02), (2.5, 0.03), (3.0, 0.04), (3.5, 0.05)],  # (gamma, gurultu)
    "color_temperature": [0.08, 0.16, 0.24, 0.32, 0.40],                    # sicak isik: R artar, B azalir
    "offset_crop": [0.85, 0.7, 0.55, 0.45, 0.35],                           # kalan kenar orani, koseye kayik
    "occlusion": [0.1, 0.2, 0.3, 0.4, 0.5],                                 # ortulen alan orani
}


def tohum(kimlik, tur, siddet, taban=2026):
    return zlib.crc32(f"{taban}|{kimlik}|{tur}|{siddet}".encode()) & 0x7FFFFFFF


def _f(img):
    return np.asarray(img, dtype=np.float32) / 255.0


def _img(x):
    return Image.fromarray((np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8))


def _disk(radius, alias_blur):
    L = np.arange(-8, 9) if radius <= 8 else np.arange(-radius, radius + 1)
    X, Y = np.meshgrid(L, L)
    k = ((X ** 2 + Y ** 2) <= radius ** 2).astype(np.float32)
    k /= k.sum()
    return ndimage.gaussian_filter(k, alias_blur)


def _motion_kernel(radius, sigma, angle):
    n = 2 * radius + 1
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    w = np.exp(-(x ** 2) / (2 * sigma ** 2))
    k = np.zeros((n, n), np.float32)
    k[radius, :] = w
    k = ndimage.rotate(k, angle, reshape=False, order=1)
    return k / k.sum()


def _conv(x, k):
    return np.stack([ndimage.convolve(x[..., c], k, mode="reflect") for c in range(3)], -1)


def uygula(img, tur, siddet, seed):
    """img: 224 x 224 RGB PIL goruntusu; siddet 1..5. Donus: ayni boyutta PIL goruntusu."""
    rng = np.random.default_rng(seed)
    c = P[tur][siddet - 1]
    if tur == "gaussian_noise":
        x = _f(img)
        return _img(x + rng.normal(size=x.shape, scale=c))
    if tur == "shot_noise":
        return _img(rng.poisson(_f(img) * c) / c)
    if tur == "defocus_blur":
        return _img(_conv(_f(img), _disk(*c)))
    if tur == "motion_blur":
        return _img(_conv(_f(img), _motion_kernel(c[0], c[1], rng.uniform(-45, 45))))
    if tur == "jpeg":
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=c)
        return Image.open(buf).convert("RGB")
    if tur == "pixelate":
        w, h = img.size
        return img.resize((int(w * c), int(h * c)), Image.BOX).resize((w, h), Image.BOX)
    if tur == "brightness":
        hsv = np.asarray(img.convert("HSV"), dtype=np.float32) / 255.0
        hsv[..., 2] = np.clip(hsv[..., 2] + c, 0, 1)
        return Image.fromarray((hsv * 255 + 0.5).astype(np.uint8), "HSV").convert("RGB")
    if tur == "contrast":
        x = _f(img)
        m = x.mean(axis=(0, 1), keepdims=True)
        return _img((x - m) * c + m)
    if tur == "low_light":
        gamma, sd = c
        x = _f(img) ** gamma
        return _img(x + rng.normal(size=x.shape, scale=sd))
    if tur == "color_temperature":
        x = _f(img)
        x[..., 0] *= 1 + c
        x[..., 2] *= 1 - c
        return _img(x)
    if tur == "offset_crop":
        w, h = img.size
        cw, ch = int(w * c), int(h * c)
        left = 0 if rng.random() < 0.5 else w - cw
        top = 0 if rng.random() < 0.5 else h - ch
        return img.crop((left, top, left + cw, top + ch)).resize((w, h), Image.BICUBIC)
    if tur == "occlusion":
        w, h = img.size
        s = int(round(np.sqrt(c * w * h)))
        left, top = rng.integers(0, w - s + 1), rng.integers(0, h - s + 1)
        x = np.array(img)
        x[top:top + s, left:left + s] = 0
        return Image.fromarray(x)
    raise ValueError(tur)
