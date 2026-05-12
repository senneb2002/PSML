def has_vat(invoice):
    return bool(invoice.get("vat_id"))


def has_currency(invoice):
    return bool(invoice.get("currency"))


def has_date(invoice):
    return bool(invoice.get("date"))


def raw_vat(invoice):
    return invoice.get("vat_id")


def is_be_invoice(invoice):
    return invoice.get("country") == "BE"


def vat_doc():
    return "vat_id starts with BE"
