"""A six-sample, exact-arithmetic teaching example, not a DRR benchmark."""

import json
from fractions import Fraction


def one_seventh_digits():
    """Generate a complete base-ten repetend without floating point."""
    remainder = 1
    digits = []
    for _ in range(6):
        digit, remainder = divmod(10 * remainder, 7)
        digits.append(digit)
    return tuple(digits)


def doubling_digits():
    """Generate the modulo-nine orbit of 1 under doubling."""
    digit = 1
    digits = []
    for _ in range(6):
        digits.append(digit)
        digit = 2 * digit % 9
    return tuple(digits)


def cyclic_autocorrelation(values, lag):
    """Correlate one complete period with a circularly shifted copy."""
    if len(values) < 2:
        raise ValueError("one full period with at least two values is required")
    mean = Fraction(sum(values), len(values))
    centered = tuple(value - mean for value in values)
    power = sum(value * value for value in centered)
    if not power:
        raise ValueError("cyclic correlation is undefined for a constant period")
    cross = sum(
        value * centered[(index + lag) % len(values)] for index, value in enumerate(centered)
    )
    return cross / power


def report():
    loops = {
        "decimal_1_over_7": one_seventh_digits(),
        "doubling_modulo_9": doubling_digits(),
    }
    return {
        "scope": "Literal digits; one full period with cyclic wrap. Descriptive only.",
        "loops": {
            name: {
                "digits": digits,
                "half_turn_pairs": list(zip(digits[:3], digits[3:])),
                "cyclic_autocorrelation": {
                    lag: str(cyclic_autocorrelation(digits, lag)) for lag in range(len(digits))
                },
            }
            for name, digits in loops.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
