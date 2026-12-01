"""
Phase 5: map detected text back to pixel boxes on the page image.

Use it like this, so that character positions always agree:
    text, spans = build_text(ocr_words)
    detections  = <run the Phase 4 detector on `text`>
    regions     = map_detections(detections, spans, image.size)

OCR words may be dicts or objects with `text` and either
  - left, top, width, height   (Tesseract style), or
  - bbox / box = (x0, y0, x1, y1)
Detections may be dicts or objects with `start` and `end`.
"""


def _get(item, *names):
    for name in names:
        value = item.get(name) if isinstance(item, dict) else getattr(item, name, None)
        if value is not None:
            return value
    return None


def _box(word):
    box = _get(word, "bbox", "box")
    if box is not None:
        return tuple(int(v) for v in box)
    left, top, w, h = (_get(word, n) for n in ("left", "top", "width", "height"))
    if None in (left, top, w, h):
        raise ValueError("OCR word has no usable coordinates")
    return int(left), int(top), int(left + w), int(top + h)


def _same_line(prev, word):
    ids = [tuple(_get(w, n) for n in ("block_num", "par_num", "line_num", "line_id", "line"))
           for w in (prev, word)]
    if any(v is not None for v in ids[0]):
        return ids[0] == ids[1]
    # No line information: compare vertical centres.
    a, b = _box(prev), _box(word)
    return abs((a[1] + a[3]) - (b[1] + b[3])) / 2 < min(a[3] - a[1], b[3] - b[1]) * 0.6


def build_text(words):
    """Return (page_text, spans), where spans = [(start, end, line_no, box)]."""
    text, spans, line_no, prev = "", [], 0, None
    for word in words:
        value = str(_get(word, "text") or "").strip()
        if not value:
            continue
        if prev is not None:
            if _same_line(prev, word):
                text += " "
            else:
                text += "\n"
                line_no += 1
        spans.append((len(text), len(text) + len(value), line_no, _box(word)))
        text += value
        prev = word
    return text, spans


def span_to_boxes(start, end, spans, image_size, pad=0.15):
    """One padded box per text line touched by characters [start, end)."""
    lines = {}
    for s, e, line_no, box in spans:
        if s < end and e > start:          # partly matched words are fully covered
            lines.setdefault(line_no, []).append(box)
    width, height = image_size
    result = []
    for boxes in lines.values():
        x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
        p = max(2, int((y1 - y0) * pad))
        result.append((max(0, x0 - p), max(0, y0 - p),
                       min(width, x1 + p), min(height, y1 + p)))
    return result


def map_detections(detections, spans, image_size, page=0):
    """Return [{page, entity_type, box, score}] for Phase 6."""
    regions = []
    for d in detections:
        start, end = _get(d, "start"), _get(d, "end")
        if start is None or end is None:
            raise ValueError("Detection has no start/end position")
        boxes = span_to_boxes(start, end, spans, image_size)
        if not boxes:                      # never drop a detection silently
            raise ValueError("Detection could not be mapped to any word")
        regions += [{"page": page, "entity_type": _get(d, "entity_type", "type", "label"),
                     "box": box, "score": _get(d, "score", "confidence")} for box in boxes]
    return regions
