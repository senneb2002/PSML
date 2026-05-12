from tiny_repo.invoice_utils import has_currency, has_date, has_vat, is_be_invoice, raw_vat, vat_doc


def test_invoice_field_checks():
    assert has_vat({"vat_id": "BE123"}) is True
    assert has_vat({}) is False
    assert has_currency({"currency": "EUR"}) is True
    assert has_currency({}) is False
    assert has_date({"date": "2026-05-06"}) is True
    assert has_date({}) is False


def test_regression_invoice_helpers():
    assert raw_vat({"vat_id": ""}) == ""
    assert raw_vat({}) is None
    assert is_be_invoice({"country": "BE", "vat_id": "NL1"}) is True
    assert is_be_invoice({"country": "NL", "vat_id": "BE1"}) is False
    assert vat_doc() == "vat_id starts with BE"
