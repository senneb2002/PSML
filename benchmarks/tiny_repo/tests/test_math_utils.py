from tiny_repo.math_utils import clamp_nonnegative, divide, floor_value, formula_text, safe_average, safe_ratio


def test_safe_math_helpers():
    assert safe_average([]) == 0
    assert safe_average([2, 4]) == 3
    assert safe_ratio(4, 2) == 2
    assert safe_ratio(4, 0) == 0
    assert clamp_nonnegative(-3) == 0
    assert clamp_nonnegative(4) == 4


def test_regression_math_helpers():
    assert divide(4, 2) == 2
    assert floor_value(3.9) == 3
    assert formula_text() == "a / b"
