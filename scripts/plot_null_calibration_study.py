#!/usr/bin/env python3
"""Figures for the null-calibration study, drawn from the committed artifact only.

    python scripts/plot_null_calibration_study.py

Every figure reads ``results/expected/null_calibration_study.json``; nothing is
simulated here. Each method keeps one color and marker in every figure, and
every rate is shown with its Wilson 95% interval.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from drr_framework.finance.validation.null_calibration import (  # noqa: E402
    THRESHOLDS,
    rejection,
)

#: Fixed categorical order: color follows the method in every figure.
STYLE: Dict[str, Dict[str, str]] = {
    "rotation_drr": {"color": "#257de0", "marker": "o", "name": "Rotation (Quant Lab, drawn)"},
    "rotation_exhaustive": {"color": "#f47230", "marker": "s", "name": "Rotation, every offset"},
    "rotation_full_group": {"color": "#00b894", "marker": "D", "name": "Rotation, full group"},
    "rotation_subgroup": {"color": "#f2a600", "marker": "^", "name": "Rotation, subgroup"},
    "tts": {"color": "#ee7fac", "marker": "v", "name": "Truncated time shift"},
    "block_t": {"color": "#008a17", "marker": "P", "name": "Block t (Ibragimov–Müller)"},
    "stationary_bootstrap": {"color": "#6a4ce2", "marker": "X", "name": "Stationary bootstrap"},
    "hac_newey_west": {"color": "#ec4647", "marker": "*", "name": "Newey–West HAC"},
    "rotation_differenced": {
        "color": "#4d4d4d",
        "marker": "h",
        "name": "Rotation of first differences (integrated only)",
    },
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
MAIN = [
    "rotation_drr",
    "rotation_full_group",
    "rotation_subgroup",
    "tts",
    "block_t",
    "stationary_bootstrap",
]

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 9.5,
        "axes.titlecolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "savefig.dpi": 160,
        "figure.facecolor": "white",
    }
)


def _rows(study: Mapping, panel: str) -> List[Mapping]:
    return [r for r in study["rows"] if r["cell"]["panel"] == panel]


def _rate(row: Mapping, label: str, threshold: float = 0.05):
    r = rejection(row, label, threshold)
    low = max(0.0, r["rate"] - r["ci95"][0])
    return 100 * r["rate"], 100 * low, 100 * max(0.0, r["ci95"][1] - r["rate"])


def _alpha(ax, horizontal: bool = True) -> None:
    if horizontal:
        ax.axhline(5, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    else:
        ax.axvline(5, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)


def _series(ax, xs, rows, label, offset=0.0, hollow=False, threshold=0.05, line=True):
    style = STYLE[label]
    values = [_rate(r, label, threshold) for r in rows]
    ax.errorbar(
        [x + offset for x in xs],
        [v[0] for v in values],
        yerr=[[v[1] for v in values], [v[2] for v in values]],
        color=style["color"],
        marker=style["marker"],
        markersize=6,
        markerfacecolor="white" if hollow else style["color"],
        markeredgewidth=1.4,
        linewidth=1.5 if line else 0,
        elinewidth=1,
        capsize=0,
        label=style["name"],
        zorder=3,
    )


def _legend(fig, labels: Sequence[str], ncol: int = 3, y: float = 1.0) -> None:
    handles = [
        plt.Line2D([], [], color=STYLE[m]["color"], marker=STYLE[m]["marker"], linewidth=1.5)
        for m in labels
    ]
    fig.legend(
        handles,
        [STYLE[m]["name"] for m in labels],
        loc="upper center",
        ncol=ncol,
        bbox_to_anchor=(0.5, y),
        fontsize=8.5,
    )


def _save(fig, directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def size_by_persistence(study: Mapping, directory: Path) -> Path:
    rows = _rows(study, "persistence_by_size")
    sizes = sorted({r["cell"]["n"] for r in rows})
    phis = sorted({r["cell"]["signal"]["phi"] for r in rows})
    fig, axes = plt.subplots(1, len(sizes), figsize=(11, 3.4), sharey=True)
    offsets = {m: (i - (len(MAIN) - 1) / 2) * 0.06 for i, m in enumerate(MAIN)}
    for ax, n in zip(axes, sizes):
        panel = sorted(
            (r for r in rows if r["cell"]["n"] == n), key=lambda r: r["cell"]["signal"]["phi"]
        )
        _alpha(ax)
        for label in MAIN:
            _series(ax, range(len(phis)), panel, label, offsets[label])
        ax.set_xticks(range(len(phis)), [str(p) for p in phis])
        ax.set_title(f"n = {n}")
        ax.set_xlabel("Signal persistence φ")
    axes[0].set_ylabel("False alarms at nominal 5% (%)")
    hac = [_rate(r, "hac_newey_west")[0] for r in rows]
    iid = [_rate(r, "iid_pearson")[0] for r in rows]
    fig.suptitle(
        "False alarms on independent pairs: 20-day forward volatility, daily signal",
        x=0.01,
        ha="left",
        y=1.13,
        color=TEXT,
        fontsize=11,
    )
    fig.text(
        0.01,
        1.05,
        f"{rows[0]['trials']:,} trials per point, Wilson 95% intervals; dashed line = 5%. Off scale: "
        f"Newey–West {min(hac):.0f}–{max(hac):.0f}%, i.i.d. Pearson {min(iid):.0f}–{max(iid):.0f}%.",
        color=MUTED,
        fontsize=8.5,
    )
    _legend(fig, MAIN, ncol=6, y=1.0)
    fig.subplots_adjust(top=0.82)
    return _save(fig, directory, "size_by_persistence.png")


def mechanisms(study: Mapping, directory: Path) -> Path:
    circular = {
        (r["cell"]["signal"]["phi"], r["cell"]["n"]): r
        for r in _rows(study, "circular")
        if r["cell"]["signal"]["phi"] >= 0.9
    }
    linear = {
        (r["cell"]["signal"]["phi"], r["cell"]["n"]): r for r in _rows(study, "persistence_by_size")
    }
    keys = sorted(circular, key=lambda k: (k[1], k[0]))
    xs = range(len(keys))
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    _alpha(ax)
    for label, offset in (("rotation_exhaustive", -0.12), ("rotation_full_group", 0.12)):
        _series(ax, xs, [linear[k] for k in keys], label, offset - 0.05, line=False)
        _series(ax, xs, [circular[k] for k in keys], label, offset + 0.05, hollow=True, line=False)
    ax.set_xticks(list(xs), [f"φ={k[0]}\nn={k[1]}" for k in keys])
    ax.set_ylabel("False alarms at nominal 5% (%)")
    ax.set_title(
        "Two sources of excess: the exclusion band (orange above teal) and the seam "
        "(filled teal above hollow teal)",
        loc="left",
    )
    handles = [
        plt.Line2D([], [], color=STYLE["rotation_exhaustive"]["color"], marker="s", linewidth=0),
        plt.Line2D([], [], color=STYLE["rotation_full_group"]["color"], marker="D", linewidth=0),
        plt.Line2D([], [], color=MUTED, marker="o", linewidth=0),
        plt.Line2D([], [], color=MUTED, marker="o", markerfacecolor="white", linewidth=0),
    ]
    ax.legend(
        handles,
        [
            "Band: offsets ≥ one forward window",
            "Full group: every nonzero offset",
            "Ordinary stationary AR(1) (has a seam)",
            "Circular AR(1) (rotation exact)",
        ],
        ncol=2,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
    )
    return _save(fig, directory, "mechanisms.png")


def few_offsets(study: Mapping, directory: Path) -> Path:
    rows = sorted(_rows(study, "few_rotations"), key=lambda r: r["cell"]["n"])
    labels = ["rotation_drr", "rotation_exhaustive", "rotation_full_group", "tts", "block_t"]
    ks = [r["cell"]["n"] - 2 * r["min_shift"] + 1 for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    _alpha(ax)
    for i, label in enumerate(labels):
        _series(ax, range(len(ks)), rows, label, (i - 2) * 0.07)
    ax.set_xticks(range(len(ks)), [f"K = {k}\n(n = {r['cell']['n']})" for k, r in zip(ks, rows)])
    ax.set_ylabel("False alarms at nominal 5% (%)")
    ax.set_title("Few admissible offsets (h = 60, daily, φ = 0.5)", loc="left")
    ax.legend(fontsize=8, loc="upper right")
    return _save(fig, directory, "few_offsets.png")


def _condition_label(row: Mapping) -> str:
    cell = row["cell"]
    sig = cell["signal"]
    if cell["panel"] == "replica":
        return "Audit D5 replica" if "audit_d5" in cell["id"] else "Audit D6 replica"
    if cell["panel"] == "integrated":
        signal = "random-walk signal" if sig["kind"] == "random_walk" else f"φ={sig['phi']} signal"
        target = (
            "random-walk log-vol" if cell["regime_name"] == "integrated" else "stationary log-vol"
        )
        return f"{signal}, {target}, n={cell['n']}"
    text = f"h={cell['horizon']}" + (" weekly" if cell["stride"] > 1 else "")
    if cell["panel"] == "regime" or cell["regime_name"] != "stochastic":
        text = cell["regime_name"] + " volatility"
    return text


def conditions(study: Mapping, directory: Path) -> Path:
    base = [
        r
        for r in _rows(study, "persistence_by_size")
        if r["cell"]["signal"]["phi"] == 0.97 and r["cell"]["n"] == 500
    ]
    groups = [
        (
            "Horizon (daily, n = 500)",
            sorted(_rows(study, "horizon") + base, key=lambda r: r["cell"]["horizon"]),
        ),
        ("Weekly sampling (n = 240)", _rows(study, "weekly")),
        ("Volatility regime", base + _rows(study, "regime")),
        ("Audit replicas", _rows(study, "replica")),
        ("Integrated processes", _rows(study, "integrated")),
    ]
    labels = ["rotation_drr", "rotation_full_group", "tts", "block_t", "stationary_bootstrap"]
    remedy = "rotation_differenced"
    fig, axes = plt.subplots(
        len(groups),
        1,
        figsize=(7.6, 8.6),
        sharex=True,
        gridspec_kw={"height_ratios": [len(g[1]) for g in groups]},
    )
    for ax, (title, rows) in zip(axes, groups):
        _alpha(ax, horizontal=False)
        ys = list(range(len(rows)))[::-1]
        shown = labels + ([remedy] if remedy in rows[0]["methods"] else [])
        for i, label in enumerate(shown):
            values = [_rate(r, label) for r in rows]
            ax.errorbar(
                [v[0] for v in values],
                [y + (i - (len(shown) - 1) / 2) * 0.13 for y in ys],
                xerr=[[v[1] for v in values], [v[2] for v in values]],
                color=STYLE[label]["color"],
                marker=STYLE[label]["marker"],
                markersize=5.5,
                linewidth=0,
                elinewidth=1,
                label=STYLE[label]["name"],
            )
        ax.set_yticks(
            ys,
            [
                (
                    _condition_label(r)
                    if r["cell"]["panel"] != "persistence_by_size"
                    else ("h=20 (base)" if "Horizon" in title else "stochastic volatility (base)")
                )
                for r in rows
            ],
        )
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[-1].set_xlabel("False alarms at nominal 5% (%), Wilson 95% intervals; dashed line = 5%")
    _legend(fig, labels + [remedy], ncol=3, y=1.035)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, directory, "conditions.png")


#: Label placement in the trade-off figure: (dx, dy) in points and alignment.
LABEL_OFFSETS = {
    "rotation_drr": (-8, -13, "right"),
    "rotation_exhaustive": (-8, 5, "right"),
    "block_t": (7, 3, "left"),
    "rotation_subgroup": (7, -10, "left"),
    "stationary_bootstrap": (0, -14, "center"),
}


def tradeoff(study: Mapping, directory: Path) -> Path:
    summary = study["summary"]["methods"]
    chosen = study["recommendation"]["method"]
    shown = [m for m in STYLE if m in summary and m != "hac_newey_west"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharex=True)
    for ax, key, title in (
        (axes[0], "mean_power", "Mean detection power over 60 power cells (%)"),
        (axes[1], "mean_size_adjusted_power", "Mean size-adjusted power (%)"),
    ):
        _alpha(ax, horizontal=False)
        for method in shown:
            m = summary[method]
            highlight = method == chosen
            ax.scatter(
                100 * m["max_null_rate"],
                100 * m[key],
                s=60,
                marker=STYLE[method]["marker"],
                color=STYLE[method]["color"] if highlight else "#9c9c9c",
                edgecolor="white",
                linewidth=1.2,
                zorder=3,
            )
            dx, dy, align = LABEL_OFFSETS.get(method, (7, -3, "left"))
            ax.annotate(
                STYLE[method]["name"] + (" ← recommended" if highlight else ""),
                (100 * m["max_null_rate"], 100 * m[key]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=align,
                fontsize=8,
                color=TEXT if highlight else MUTED,
                fontweight="bold" if highlight else "normal",
            )
        ax.set_xlabel("Worst false-alarm rate over 33 stationary null cells (%)")
        ax.set_title(title, loc="left")
    hac = summary["hac_newey_west"]
    fig.text(
        0.01,
        -0.04,
        f"Off scale: Newey–West HAC, worst {100 * hac['max_null_rate']:.0f}% and mean power "
        f"{100 * hac['mean_power']:.0f}%. Size-adjusted power is context only; the recommendation "
        "uses raw power among tests that hold their size.",
        color=MUTED,
        fontsize=8,
    )
    fig.tight_layout()
    return _save(fig, directory, "tradeoff.png")


def power_curves(study: Mapping, directory: Path) -> Path:
    rows = _rows(study, "power")
    configs: Dict[str, List[Mapping]] = {}
    for r in rows:
        configs.setdefault(r["cell"]["id"].rsplit("/", 1)[0], []).append(r)
    wanted = [
        ("φ=0.97, n=500, h=20 (base)", "ar1(phi=0.97) n=500 h=20 stride=1 stochastic"),
        ("φ=0.5", "ar1(phi=0.5) n=500 h=20 stride=1 stochastic"),
        ("n=125", "ar1(phi=0.97) n=125 h=20 stride=1 stochastic"),
        ("n=1000", "ar1(phi=0.97) n=1000 h=20 stride=1 stochastic"),
        ("h=60 daily", "ar1(phi=0.97) n=500 h=60 stride=1 stochastic"),
        ("h=60 weekly, n=240", "ar1(phi=0.97) n=240 h=60 stride=5 stochastic"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.8), sharey=True)
    for ax, (title, key) in zip(axes.flat, wanted):
        panel = sorted(configs["power/" + key], key=lambda r: r["cell"]["beta"])
        betas = [r["cell"]["beta"] for r in panel]
        for i, label in enumerate(MAIN):
            _series(ax, range(len(betas)), panel, label, (i - 2.5) * 0.05)
        ax.set_xticks(range(len(betas)), [str(b) for b in betas])
        ax.set_title(title, loc="left")
        ax.set_ylim(-3, 103)
    for ax in axes[1]:
        ax.set_xlabel("Effect β (log-vol per signal SD)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Rejections (%)")
    _legend(fig, MAIN, ncol=6, y=1.03)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, directory, "power_curves.png")


def pvalue_calibration(study: Mapping, directory: Path) -> Path:
    replicas = {
        ("D5" if "audit_d5" in r["cell"]["id"] else "D6"): r for r in _rows(study, "replica")
    }
    grid = [t for t in THRESHOLDS if t <= 0.2]
    labels = ["rotation_drr", "rotation_full_group", "rotation_subgroup", "tts", "block_t"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, (name, row) in zip(axes, sorted(replicas.items())):
        ax.plot([0, 20], [0, 20], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        for label in labels:
            ax.plot(
                [100 * t for t in grid],
                [100 * rejection(row, label, t)["rate"] for t in grid],
                color=STYLE[label]["color"],
                linewidth=1.5,
                drawstyle="steps-post",
                label=STYLE[label]["name"],
            )
        ax.set_title(f"Audit {name} replica ({row['trials']:,} trials)", loc="left")
        ax.set_xlabel("Nominal level u (%)")
        ax.set_xlim(0, 20)
        ax.set_ylim(0, 30)
    axes[0].set_ylabel("Share of p-values ≤ u (%)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.text(
        0.01,
        -0.03,
        "Dashed: perfect calibration. Curves above it reject too often.",
        color=MUTED,
        fontsize=8,
    )
    fig.tight_layout()
    return _save(fig, directory, "pvalue_calibration.png")


def plot_all(study: Mapping, directory: Path) -> List[Path]:
    return [
        size_by_persistence(study, directory),
        mechanisms(study, directory),
        few_offsets(study, directory),
        conditions(study, directory),
        tradeoff(study, directory),
        power_curves(study, directory),
        pvalue_calibration(study, directory),
    ]


if __name__ == "__main__":
    artifact = json.loads(
        (ROOT / "results" / "expected" / "null_calibration_study.json").read_text(encoding="utf-8")
    )
    for written in plot_all(artifact, ROOT / "docs" / "assets" / "null-calibration"):
        print(written)
