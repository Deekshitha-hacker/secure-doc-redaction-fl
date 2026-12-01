"""Pixelation. May be reversible: not recommended for real documents."""
from PIL import Image


def apply_pixelate(image: Image.Image, box: tuple) -> None:
    crop = image.crop(box)
    w, h = crop.size
    block = max(12, int(h * 0.6))
    small = crop.resize((max(1, w // block), max(1, h // block)), Image.Resampling.BOX)
    image.paste(small.resize((w, h), Image.Resampling.NEAREST), box)
