from detection.patterns import luhn_valid, verhoeff_check_digit, verhoeff_valid
from detection.regex_detector import detect_in_text, detect_in_words


def _types(text):
    return [d.entity_type for d in detect_in_text(text)]


def _synthetic_aadhaar():
    base = "23456789012"                      # 11 synthetic digits
    return base + str(verhoeff_check_digit(base))


# --- validators ------------------------------------------------------------

def test_verhoeff_known_example():
    assert verhoeff_valid("2363")             # textbook Verhoeff example
    assert not verhoeff_valid("2364")


def test_luhn_known_values():
    assert luhn_valid("4111111111111111")     # standard test card number
    assert not luhn_valid("4111111111111112")


# --- individual entity types -----------------------------------------------

def test_email():
    assert _types("Mail me at asha.k@example.com today") == ["EMAIL"]


def test_phone_with_country_code():
    dets = detect_in_text("Call +91 98765 43210 now")
    assert [d.entity_type for d in dets] == ["PHONE_IN"]
    assert dets[0].text == "+91 98765 43210"


def test_phone_plain():
    assert _types("Mobile: 9876543210") == ["PHONE_IN"]


def test_valid_aadhaar_detected():
    n = _synthetic_aadhaar()
    spaced = f"{n[:4]} {n[4:8]} {n[8:]}"
    assert _types(f"Aadhaar {spaced}") == ["AADHAAR"]


def test_aadhaar_bad_checksum_ignored():
    n = _synthetic_aadhaar()
    bad = n[:-1] + str((int(n[-1]) + 1) % 10)  # change only the check digit
    assert "AADHAAR" not in _types(f"Aadhaar {bad}")


def test_pan_and_ifsc():
    assert _types("PAN ABCPE1234F and IFSC SBIN0001234") == ["PAN", "IFSC"]


def test_card_valid_and_invalid():
    assert _types("Card 4111 1111 1111 1111") == ["CREDIT_CARD"]
    assert _types("Card 4111 1111 1111 1112") == []


def test_ipv4_and_date():
    assert _types("Server 10.0.0.5 logged in on 01-12-2026") == ["IPV4", "DATE"]


def test_plain_text_has_no_detections():
    assert _types("The quarterly meeting is on Monday in room 204.") == []


def test_card_not_also_flagged_as_phone():
    assert _types("Card 4111111111111111") == ["CREDIT_CARD"]


# --- OCR word mapping ------------------------------------------------------

def _word(text, left, line):
    return {"text": text, "left": left, "top": 10 * line, "width": 50,
            "height": 18, "page": 1, "line_num": line}


def test_word_mapping_aadhaar():
    n = _synthetic_aadhaar()
    words = [
        _word("Aadhaar:", 10, 1),
        _word(n[:4], 100, 1),
        _word(n[4:8], 160, 1),
        _word(n[8:], 220, 1),
        _word("Name", 10, 2),
    ]
    dets = detect_in_words(words)
    assert len(dets) == 1
    assert dets[0].entity_type == "AADHAAR"
    assert dets[0].word_indices == [1, 2, 3]
    assert [b["left"] for b in dets[0].boxes] == [100, 160, 220]


def test_lines_do_not_merge():
    # "98765" at the end of one line and "43210" on the next is NOT a phone number
    words = [_word("98765", 10, 1), _word("43210", 10, 2)]
    assert detect_in_words(words) == []