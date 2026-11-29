from fractions import Fraction

import pytest

from examples.cyclic_lag_controls import (
    cyclic_autocorrelation,
    doubling_digits,
    one_seventh_digits,
)


@pytest.mark.parametrize(
    "digits,neighbor",
    [(one_seventh_digits(), Fraction(-23, 75)), (doubling_digits(), Fraction(11, 25))],
)
def test_neighbor_difference_and_common_half_turn(digits, neighbor):
    assert sorted(digits) == [1, 2, 4, 5, 7, 8]
    assert all(digits[i] + digits[(i + 3) % 6] == 9 for i in range(6))
    assert cyclic_autocorrelation(digits, 0) == 1
    assert cyclic_autocorrelation(digits, 1) == neighbor
    assert cyclic_autocorrelation(digits, 3) == -1
    for offset in range(6):
        rotated = digits[offset:] + digits[:offset]
        assert cyclic_autocorrelation(rotated, 1) == neighbor
    assert cyclic_autocorrelation(digits, -1) == neighbor


@pytest.mark.parametrize("values", [(), (1,), (1, 1)])
def test_uninformative_periods_are_rejected(values):
    with pytest.raises(ValueError):
        cyclic_autocorrelation(values, 1)
