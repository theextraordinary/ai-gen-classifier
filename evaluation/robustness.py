"""Robustness perturbation functions."""

from __future__ import annotations

import io
import random
from typing import Callable

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


def jpeg_recompress(image: Image.Image, quality: int = 60) -> Image.Image:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def resize_down_up(image: Image.Image, scale: float = 0.5) -> Image.Image:
    w, h = image.size
    dw, dh = max(8, int(w * scale)), max(8, int(h * scale))
    return image.resize((dw, dh), Image.BICUBIC).resize((w, h), Image.BICUBIC)


def gaussian_blur(image: Image.Image, radius: float = 1.2) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


def center_crop(image: Image.Image, crop_ratio: float = 0.9) -> Image.Image:
    w, h = image.size
    cw, ch = int(w * crop_ratio), int(h * crop_ratio)
    left, top = (w - cw) // 2, (h - ch) // 2
    return image.crop((left, top, left + cw, top + ch)).resize((w, h), Image.BICUBIC)


def random_crop(image: Image.Image, crop_ratio: float = 0.9) -> Image.Image:
    w, h = image.size
    cw, ch = int(w * crop_ratio), int(h * crop_ratio)
    max_x, max_y = max(0, w - cw), max(0, h - ch)
    x0 = random.randint(0, max_x) if max_x else 0
    y0 = random.randint(0, max_y) if max_y else 0
    return image.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.BICUBIC)


def screenshot_like_degradation(image: Image.Image) -> Image.Image:
    out = resize_down_up(image, scale=0.85)
    out = gaussian_blur(out, radius=0.6)
    out = jpeg_recompress(out, quality=70)
    out = ImageEnhance.Brightness(out).enhance(1.02)
    out = ImageEnhance.Contrast(out).enhance(0.97)
    return out


def text_overlay(image: Image.Image, text: str = "SAMPLE", opacity: int = 100) -> Image.Image:
    rgba = image.copy().convert("RGBA")
    overlay = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.text((int(rgba.size[0] * 0.04), int(rgba.size[1] * 0.9)), text, fill=(255, 255, 255, opacity))
    return Image.alpha_composite(rgba, overlay).convert("RGB")


def get_perturbation(name: str) -> Callable[[Image.Image], Image.Image]:
    registry: dict[str, Callable[[Image.Image], Image.Image]] = {
        "jpeg": jpeg_recompress,
        "resize_down_up": resize_down_up,
        "gaussian_blur": gaussian_blur,
        "center_crop": center_crop,
        "random_crop": random_crop,
        "screenshot_like": screenshot_like_degradation,
        "text_overlay": text_overlay,
    }
    if name not in registry:
        raise KeyError(f"Unknown perturbation: {name}.")
    return registry[name]

