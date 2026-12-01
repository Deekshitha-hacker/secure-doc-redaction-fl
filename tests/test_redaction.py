import pytest
from PIL import Image

from redaction.redaction_pipeline import METHODS, redact_image


@pytest.mark.parametrize("method", list(METHODS))
def test_only_the_box_changes_and_original_is_kept(method):
    image = Image.effect_noise((100, 100), 80).convert("RGB")
    before = image.tobytes()
    out = redact_image(image, [(10, 10, 60, 40)], method)
    assert image.tobytes() == before
    assert out.crop((10, 10, 60, 40)).tobytes() != image.crop((10, 10, 60, 40)).tobytes()
    assert out.crop((0, 50, 100, 100)).tobytes() == image.crop((0, 50, 100, 100)).tobytes()


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        redact_image(Image.new("RGB", (10, 10)), [], "nothing")
