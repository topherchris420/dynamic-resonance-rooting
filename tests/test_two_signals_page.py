"""Pin the exhibit to the same fixtures and scoring code as the research."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = spec_from_file_location("build_two_signals", ROOT / "scripts" / "build_two_signals.py")
builder = module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


def test_exhibit_compares_predictive_gain_at_fixed_lags():
    direct, shared = [row for _, row in builder.runs()]
    assert direct["source_gain_bits"] > 0.1
    assert shared["source_gain_bits"] > 0.1
    assert direct["controls"][0]["source_gain_given_control_bits"] > 0.1
    assert shared["controls"][0]["source_gain_given_control_bits"] <= 0.01


def test_checked_in_page_is_reproducible_from_the_engine():
    assert builder.OUTPUT.read_text(encoding="utf-8") == builder.render()
