import pytest

from detection.coordinate_mapper import build_text, map_detections


def word(text, left, top, line):
    return {"text": text, "left": left, "top": top, "width": 50, "height": 20, "line_num": line}


WORDS = [word("Phone:", 10, 10, 1), word("98765", 80, 10, 1),
         word("43210", 140, 10, 1), word("Thanks", 10, 50, 2)]


def test_text():
    assert build_text(WORDS)[0] == "Phone: 98765 43210\nThanks"


def test_box_covers_both_words():
    _, spans = build_text(WORDS)
    [r] = map_detections([{"entity_type": "PHONE_IN", "start": 7, "end": 18}], spans, (200, 100))
    assert r["box"] == (77, 7, 193, 33)


def test_match_across_lines_gives_two_boxes():
    _, spans = build_text(WORDS)
    assert len(map_detections([{"start": 13, "end": 25}], spans, (200, 100))) == 2


def test_lines_without_line_numbers():
    words = [{"text": "a", "bbox": (0, 0, 10, 10)}, {"text": "b", "bbox": (20, 0, 30, 10)},
             {"text": "c", "bbox": (0, 30, 10, 40)}]
    assert build_text(words)[0] == "a b\nc"


def test_unmappable_detection_raises():
    _, spans = build_text(WORDS)
    with pytest.raises(ValueError):
        map_detections([{"start": 500, "end": 510}], spans, (200, 100))
