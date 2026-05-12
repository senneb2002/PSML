from tiny_repo.string_utils import literal_template, normalize_email, normalize_label, normalize_phone, raw_token, uppercase_code


def test_normalize_email():
    assert normalize_email("  USER@EXAMPLE.COM ") == "user@example.com"


def test_normalize_phone():
    assert normalize_phone("  ABC-123 ") == "abc-123"


def test_normalize_label():
    assert normalize_label("paid   invoice") == "paid invoice"


def test_regression_string_helpers():
    assert raw_token("  MIXED ") == "  MIXED "
    assert uppercase_code(" ab ") == " AB "
    assert literal_template() == "A  B"
