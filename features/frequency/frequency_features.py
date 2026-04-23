"""Extension points for frequency-domain feature work."""

from __future__ import annotations

import numpy as np


def radial_power_profile(gray_image: np.ndarray) -> np.ndarray:
    fft = np.fft.fftshift(np.fft.fft2(gray_image))
    power = np.abs(fft) ** 2
    h, w = power.shape
    yy, xx = np.indices((h, w))
    rr = np.sqrt((xx - w // 2) ** 2 + (yy - h // 2) ** 2).astype(np.int32)
    radial_sum = np.bincount(rr.ravel(), power.ravel())
    radial_count = np.bincount(rr.ravel())
    return radial_sum / np.maximum(radial_count, 1)


def spectral_energy_ratio(gray_image: np.ndarray, split_radius: int = 32) -> float:
    profile = radial_power_profile(gray_image)
    if len(profile) <= split_radius + 1:
        return 0.0
    low = np.sum(profile[:split_radius]) + 1e-12
    high = np.sum(profile[split_radius:])
    return float(high / low)

