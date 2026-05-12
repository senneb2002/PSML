def safe_average(values):
    return 0 if not values else sum(values) / len(values)


def safe_ratio(numerator, denominator):
    return 0 if denominator == 0 else numerator / denominator


def clamp_nonnegative(value):
    return max(value, 0)


def divide(a, b):
    return a / b


def floor_value(value):
    return int(value)


def formula_text():
    return "a / b"
