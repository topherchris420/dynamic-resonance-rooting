"""Seeded synthetic fixtures for DRR's competing-explanation diagnostics.

These are deliberately simple data-generating models with known mechanisms,
not empirical claims. Pass only the observations to inference and reserve the
truth metadata for evaluation. No external data or runtime network is needed.
"""

from typing import Any, Dict

import numpy as np

CASES = (
    "direct",
    "reverse",
    "mediated",
    "common_driver",
    "latent_driver",
    "nonlinear",
    "independent",
    "shared_frequency",
    "independent_drift",
)


def _ar1(innovations: np.ndarray, phi: float) -> np.ndarray:
    out = np.empty_like(innovations)
    out[0] = innovations[0]
    for i in range(1, out.size):
        out[i] = phi * out[i - 1] + innovations[i]
    return out


def _lag(series: np.ndarray, lag: int) -> np.ndarray:
    # A discarded burn-in keeps these zeros out of every returned fixture.
    out = np.zeros_like(series)
    out[lag:] = series[:-lag]
    return out


def make_fixture(case: str, n: int = 1024, seed: int = 0, strength: float = 1.0) -> Dict[str, Any]:
    """Return aligned X, Y, optional controls, and independent truth metadata.

    ``strength`` scales the relevant structural coefficient(s), not a
    standardized effect size. Cases without coupling ignore it. All times
    are regular, with one sample per simulation step. For nonlinear and
    latent-driver cases a pairwise directional signal need not be linear or
    directly causal, respectively. The expected lag of a shared driver is the
    apparent pairwise lag, not a graph edge. No causal effect is inferred by
    this code.
    """
    if case not in CASES:
        raise ValueError("Unknown fixture: {!r}; choose from {}".format(case, ", ".join(CASES)))
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 128:
        raise ValueError("n must be an integer of at least 128")
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("strength must be finite and nonnegative")

    rng = np.random.default_rng(seed)
    burn = 128
    count = n + burn
    eps_x, eps_y, eps_z = rng.normal(size=(3, count))
    controls = {}
    lag = None
    direction = None
    coefficient = float(strength)

    if case in ("direct", "reverse"):
        x = _ar1(eps_x, 0.30)
        y = _ar1(0.85 * coefficient * _lag(x, 1) + 0.65 * eps_y, 0.25)
        if case == "reverse":
            x, y = y, x
        direction = "y_to_x" if case == "reverse" else "x_to_y"
        lag = 1
        mechanism = "direct"
    elif case == "mediated":
        x = _ar1(eps_x, 0.15)
        # Three observed mediator states make discrete conditioning possible
        # without leaving most of its continuous effect in coarse-bin noise.
        mediator = np.digitize(_lag(x, 1) + 0.30 * eps_z, [-0.45, 0.45]).astype(float) - 1.0
        y = _ar1(1.00 * coefficient * _lag(mediator, 1) + 0.50 * eps_y, 0.20)
        controls["mediator"] = mediator
        direction, lag, mechanism = "x_to_y", 2, "indirect"
    elif case in ("common_driver", "latent_driver"):
        # An independent driver reaches X one sample before Y. This can
        # create convincing X→Y predictability without an X→Y path.
        driver = rng.integers(-1, 2, size=count).astype(float)
        x = _ar1(1.1 * coefficient * _lag(driver, 1) + 0.40 * eps_x, 0.05)
        y = _ar1(1.1 * coefficient * _lag(driver, 2) + 0.45 * eps_y, 0.20)
        if case == "common_driver":
            controls["driver"] = driver
        lag, mechanism = 1, "shared_driver"
    elif case == "nonlinear":
        x = eps_x
        # Symmetry makes population covariance zero while broad quantile bins
        # retain some source-magnitude information.
        y = _ar1(1.1 * coefficient * (_lag(x, 1) ** 2 - 1.0) + 0.5 * eps_y, 0.15)
        direction, lag, mechanism = "x_to_y", 1, "nonlinear_direct"
    elif case == "independent":
        eps_x[0] /= np.sqrt(1 - 0.72**2)
        eps_y[0] /= np.sqrt(1 - 0.45**2)
        x = _ar1(eps_x, 0.72)
        y = _ar1(eps_y, -0.45)
        mechanism = "independent"
    elif case == "shared_frequency":
        # Two separately initialized oscillators have identical natural
        # frequencies but no shared input or causal influence. Phase locking
        # over this finite window is not evidence of coupling.
        t = np.arange(count, dtype=float)
        phase_x, phase_y = rng.uniform(0.0, 2 * np.pi, size=2)
        x = np.sin(2 * np.pi * t / 24.0 + phase_x) + 0.12 * eps_x
        y = np.sin(2 * np.pi * t / 24.0 + phase_y) + 0.12 * eps_y
        mechanism = "independent_coherent"
    else:
        # Two independent stochastic trends can appear strongly correlated.
        # This is a deliberate violation of stationary surrogate assumptions.
        x = np.cumsum(eps_x)
        y = np.cumsum(eps_y)
        mechanism = "independent_nonstationary"

    off = coefficient == 0 and case in (
        "direct",
        "reverse",
        "mediated",
        "common_driver",
        "latent_driver",
        "nonlinear",
    )
    return {
        "x": x[burn:],
        "y": y[burn:],
        "controls": {name: values[burn:] for name, values in controls.items()},
        "mechanism": "independent" if off else mechanism,
        "expected_direction": direction if not off else None,
        "expected_lag": lag if not off else None,
        "control_lag": 1 if case == "mediated" else 2 if case == "common_driver" else None,
    }


def spring_impulse_trials(
    trials: int = 32, seed: int = 0, coupling: float = 0.6, impulse: float = 1.0
) -> Dict[str, Any]:
    """Simulate matched impulse/control trials on two damped unit masses.

    Dimensionless time step 0.02, onsite stiffness (1.0, 1.3), velocity
    damping 0.2, equal-and-opposite spring forces. Treatment adds ``impulse``
    to X's initial velocity; matching reuses initial state, while readout
    noises are independent across arms. The prespecified outcome is Y
    displacement at dimensionless time 2.0; avoid choosing it after seeing
    any run. This physical model is a simulation, not an empirical experiment.
    """
    if (
        isinstance(trials, (bool, np.bool_))
        or not isinstance(trials, (int, np.integer))
        or trials < 2
    ):
        raise ValueError("trials must be an integer of at least 2")
    if not np.isfinite(coupling) or not 0 <= coupling <= 2:
        raise ValueError("coupling must be finite and in [0, 2]")
    if not np.isfinite(impulse):
        raise ValueError("impulse must be finite")
    rng = np.random.default_rng(seed)
    initial = rng.normal(0, 0.15, (4, trials))
    dt, steps = 0.02, 100

    def simulate(kick: float) -> np.ndarray:
        x, y, vx, vy = initial.copy()
        vx += kick
        for _ in range(steps):
            spring_force = coupling * (x - y)
            vx += dt * (-x - spring_force - 0.2 * vx)
            vy += dt * (-1.3 * y + spring_force - 0.2 * vy)
            x += dt * vx
            y += dt * vy
        return y

    clean_treated, clean_control = simulate(impulse), simulate(0.0)
    # Each imaginary trial has two exchangeable measurement-noise slots.
    # Randomly assign treatment within the pair so the sharp-null paired
    # sign-flip design is explicit instead of implied by the input format.
    noise = rng.normal(0.0, 0.04, (2, trials))
    treated_first = rng.integers(0, 2, size=trials).astype(bool)
    return {
        "treated": clean_treated + np.where(treated_first, noise[0], noise[1]),
        "control": clean_control + np.where(treated_first, noise[1], noise[0]),
        "coupling": float(coupling),
        "impulse": float(impulse),
        "sample_time": dt * steps,
        "noiseless_mean_difference": float(np.mean(clean_treated - clean_control)),
    }
