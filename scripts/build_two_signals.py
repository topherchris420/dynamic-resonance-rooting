"""Generate the small, static browser companion from the public DRR fixtures."""

from argparse import ArgumentParser
from pathlib import Path

from drr_framework.competing_hypotheses import analyze_hypotheses
from drr_framework.hypothesis_fixtures import make_fixture

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "two-signals.html"
TEMPLATE = ROOT / "scripts" / "templates" / "two-signals.html"
N = 1024
SHOWN = 48


def runs():
    """Use the same held-out estimator and predetermined lags in both cases."""
    unrelated = make_fixture("independent", n=N, seed=6201)["x"]
    for name in ("direct", "common_driver"):
        fixture = make_fixture(name, n=N, seed=6200)
        z = fixture["controls"].get("driver", unrelated)
        report = analyze_hypotheses(
            fixture["x"], fixture["y"], controls={"z": z}, control_lags=(2,)
        )
        row = next(
            row for row in report["directional"] if row["direction"] == "x_to_y" and row["lag"] == 1
        )
        yield fixture, row


def render():
    examples = list(runs())
    limit = max(
        abs(v) for fixture, _ in examples for key in ("x", "y") for v in fixture[key][:SHOWN]
    )
    cards, controls = [], []
    for letter, (fixture, row) in zip("AB", examples):
        traces = []
        for key in ("x", "y"):
            points = " ".join(
                f"{4 + 312 * i / (SHOWN - 1):.1f},{50 - 44 * value / limit:.1f}"
                for i, value in enumerate(fixture[key][:SHOWN])
            )
            traces.append(f'<polyline class="{key}" points="{points}"></polyline>')
        cards.append(
            f"<article><h2>Example {letter}</h2><figure>"
            f'<svg viewBox="0 0 320 100" role="img" aria-label="The first 48 samples in example {letter}">'
            f'{"".join(traces)}</svg><figcaption><b class="x">X: solid</b> · <b class="y">Y: dashed</b>'
            f'</figcaption></figure><p class="gain">Prediction gain from X: '
            f'<strong>{row["source_gain_bits"]:+.3f} bits</strong></p></article>'
        )
        adjusted = row["controls"][0]["source_gain_given_control_bits"]
        controls.append(
            f"<div><h2>Example {letter}</h2><p>Extra gain from X after including Z: "
            f"<strong>{adjusted:+.3f} bits</strong></p></div>"
        )
    return (
        TEMPLATE.read_text(encoding="utf-8")
        .replace("@CARDS@", "\n      ".join(cards))
        .replace("@CONTROLS@", "\n        ".join(controls))
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the checked-in page")
    if parser.parse_args().check:
        if OUTPUT.read_text(encoding="utf-8") != render():
            parser.exit(1, "two-signals.html is stale; regenerate it with this script.\n")
    else:
        OUTPUT.write_text(render(), encoding="utf-8")
