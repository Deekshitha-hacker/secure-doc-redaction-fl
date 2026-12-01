"""Phase 6: apply the chosen redaction style to a copy of a page."""
from PIL import Image

from redaction.blur import apply_blur
from redaction.pixelate import apply_pixelate
from redaction.solid_mask import apply_solid

METHODS = {"solid": apply_solid, "pixelate": apply_pixelate, "blur": apply_blur}


def redact_image(image: Image.Image, boxes: list, method: str = "solid") -> Image.Image:
    """Return a redacted COPY. The original is never modified."""
    if method not in METHODS:
        raise ValueError(f"Unknown redaction method: {method}")
    output = image.copy().convert("RGB")
    for x0, y0, x1, y1 in boxes:
        box = (max(0, x0), max(0, y0), min(output.width, x1), min(output.height, y1))
        if box[2] > box[0] and box[3] > box[1]:
            METHODS[method](output, box)
    return output
