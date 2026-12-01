"""Gaussian blur. May be reversible: not recommended for real documents."""
from PIL import Image, ImageFilter


def apply_blur(image: Image.Image, box: tuple) -> None:
    crop = image.crop(box)
    radius = max(12, crop.height // 2)
    image.paste(crop.filter(ImageFilter.GaussianBlur(radius)), box)
