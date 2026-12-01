"""Solid black masking. Removes every pixel inside the box (the safe choice)."""
from PIL import Image, ImageDraw


def apply_solid(image: Image.Image, box: tuple) -> None:
    x0, y0, x1, y1 = box
    ImageDraw.Draw(image).rectangle((x0, y0, x1 - 1, y1 - 1), fill=(0, 0, 0))
