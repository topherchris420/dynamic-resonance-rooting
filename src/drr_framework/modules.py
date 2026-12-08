import logging
from typing import Dict, List, Optional, Tuple, cast

import numpy as np
from ._spectral import rfft, rfftfreq, find_peaks, hilbert, welch
from .whitening import WhitenedTargets, whiten_targets

logger = logging.getLogger(__name__)

try:
    from sklearn.cluster import KMeans

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    KMeans = None
    logger.info("sklearn not available; clustering will use fallback mode")

try:
    from pyinform import transfer_entropy

    PYINFORM_AVAILABLE = True
except ImportError:
    PYINFORM_AVAILABLE = False
    logger.info("pyinform not available; transfer entropy analysis will use fallback mode")


_EPS = np.finfo(float).eps

#: Identifier of the resonance-depth definition. ``v2`` estimates the target
#: frequency to sub-bin precision and makes temporal persistence invariant to
#: the time unit. Any change to a depth score for a fixed input bumps it.
DEPTH_METHOD_VERSION = "drr_composite_v2"

#: Surrogate nulls accepted by :meth:`RootingAnalyzer.analyze`, each named for
#: the assumption it makes about a series.
SURROGATE_METHODS = ("circular_shift", "phase_randomization", "permutation")

#: Rooting statistics accepted by :meth:`RootingAnalyzer.analyze`.
ROOTING_METHODS = ("lagged_correlation", "transfer_entropy", "whitened_correlation")


def phase_randomized_surrogate(data: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Phase-randomized surrogate of each column of ``data``.

    Each column keeps the magnitude of its real FFT exactly, so its periodogram
    and sample autocorrelation at every lag are unchanged, and receives
    independent uniform phases. The zero-frequency and Nyquist bins are kept
    as they are so the result is real and the column mean is preserved.
    Independent phases per column destroy any alignment between columns, which
    is the null of no lead-lag relationship under a stationary linear Gaussian
    model.
    """
    data = np.asarray(data, dtype=float)
    squeeze = data.ndim == 1
    if squeeze:
        data = data[:, None]
    n_samples = data.shape[0]
    spectrum = np.fft.rfft(data, axis=0)
    phases = rng.uniform(0.0, 2.0 * np.pi, spectrum.shape)
    randomized = np.abs(spectrum) * np.exp(1j * phases)
    randomized[0] = spectrum[0]
    if n_samples % 2 == 0:
        randomized[-1] = spectrum[-1]
    surrogate = np.fft.irfft(randomized, n=n_samples, axis=0)
    return surrogate[:, 0] if squeeze else surrogate


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _interpolate_peak(freqs: np.ndarray, power: np.ndarray, peak: int) -> float:
    """Return a sub-bin frequency estimate for the spectral peak at ``peak``.

    A parabola through the log power of the peak bin and its two neighbors
    recovers the frequency of a windowed tone to a small fraction of a bin
    (Gaussian interpolation). Without it every downstream score that compares
    phases against the estimate inherits up to half a bin of error, so a clean
    tone scores differently depending only on where it falls on the grid.
    Edge bins and flat or degenerate neighborhoods return the bin center.
    """
    center_freq = float(freqs[peak])
    if peak <= 0 or peak >= len(power) - 1:
        return center_freq
    tiny = np.finfo(float).tiny
    left, center, right = np.log(np.maximum(power[peak - 1 : peak + 2], tiny))
    curvature = left - 2.0 * center + right
    if not np.isfinite(curvature) or curvature >= -_EPS:
        return center_freq
    offset = float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))
    step = float(freqs[peak + 1] - freqs[peak])
    return center_freq + offset * step


def _peak_confidence(values: np.ndarray, noise_floor: float) -> np.ndarray:
    if len(values) == 0:
        return np.array([], dtype=float)
    span = max(float(np.max(values) - noise_floor), _EPS)
    return np.clip((values - noise_floor) / span, 0.0, 1.0)


class MarkovChain:
    """A first-order Markov chain over discrete states."""

    def __init__(self, states: np.ndarray):
        self.states = states
        self.unique_states = np.unique(states)
        self.n_states = len(self.unique_states)
        self.state_map = {state: i for i, state in enumerate(self.unique_states)}

        self.transition_matrix = self._calculate_transition_matrix()
        self.stationary_distribution = self._calculate_stationary_distribution()

    def _calculate_transition_matrix(self) -> np.ndarray:
        mapped = np.array([self.state_map[s] for s in self.states])
        current_indices = mapped[:-1]
        next_indices = mapped[1:]
        matrix = np.zeros((self.n_states, self.n_states))
        np.add.at(matrix, (current_indices, next_indices), 1)

        row_sums = matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        return matrix / row_sums

    def _calculate_stationary_distribution(self) -> np.ndarray:
        try:
            eigenvalues, eigenvectors = np.linalg.eig(self.transition_matrix.T)
            one_eigenvalue_idx = np.isclose(eigenvalues, 1)

            if np.any(one_eigenvalue_idx):
                # Eigenvalue 1 can have multiplicity > 1 (e.g. reducible chains);
                # use a single eigenvector so the distribution keeps shape (n_states,).
                first_idx = int(np.argmax(one_eigenvalue_idx))
                stationary_vector = eigenvectors[:, first_idx].real
                if np.sum(stationary_vector) < 0:
                    stationary_vector = -stationary_vector
                stationary_vector = np.maximum(stationary_vector, 0)
                total = stationary_vector.sum()
                if total > 0:
                    return stationary_vector / total
            return np.ones(self.n_states) / self.n_states
        except np.linalg.LinAlgError:
            return np.ones(self.n_states) / self.n_states


class ResonanceDetector:
    """Detect resonances in a time series."""

    def detect(
        self,
        data: np.ndarray,
        method: str = "fft",
        sampling_rate: float = 100,
        n_clusters: int = 4,
        peak_height_ratio: float = 0.1,
    ) -> dict:
        """Detect dominant resonance structure in one time series.

        Supported methods are ``fft``, ``welch``, ``wavelet``, and ``markov``.
        The ``wavelet`` method uses a Morlet continuous wavelet transform and
        additionally returns a time-frequency ``scalogram`` for nonstationary
        signals.
        """

        data = np.asarray(data, dtype=float)
        if data.size == 0:
            raise ValueError("data must not be empty")
        if not np.all(np.isfinite(data)):
            raise ValueError("data contains non-finite values")

        if method == "fft":
            return self._detect_with_fft(data, sampling_rate, peak_height_ratio)
        if method == "welch":
            return self._detect_with_welch(data, sampling_rate, peak_height_ratio)
        if method == "wavelet":
            return self._detect_with_wavelet(data, sampling_rate, peak_height_ratio)
        if method == "markov":
            return self._detect_with_markov(data, n_clusters)
        raise ValueError(f"Unknown resonance detection method: {method}")

    def _detect_with_fft(
        self, data: np.ndarray, sampling_rate: float, peak_height_ratio: float
    ) -> dict:
        if sampling_rate <= 0:
            raise ValueError("sampling_rate must be positive")
        if not 0 < peak_height_ratio <= 1:
            raise ValueError("peak_height_ratio must be in the interval (0, 1]")

        centered = data - np.mean(data)
        n = len(centered)
        yf = rfft(centered)
        xf = rfftfreq(n, 1 / sampling_rate)
        magnitudes = np.abs(yf)

        max_magnitude = float(np.max(magnitudes)) if magnitudes.size else 0.0
        peaks, _ = find_peaks(magnitudes, height=max_magnitude * peak_height_ratio)
        dominant_freq = xf[peaks]
        peak_magnitudes = magnitudes[peaks]

        if len(peak_magnitudes) > 0:
            order = np.argsort(peak_magnitudes)[::-1]
            dominant_freq = dominant_freq[order]
            peak_magnitudes = peak_magnitudes[order]

        positive_magnitudes = magnitudes[xf > 0]
        noise_floor = float(np.median(positive_magnitudes)) if positive_magnitudes.size else 0.0

        return {
            "method": "fft",
            "dominant_freq": dominant_freq,
            "peak_magnitude": peak_magnitudes,
            "confidence": _peak_confidence(peak_magnitudes, noise_floor),
            "noise_floor": noise_floor,
            "frequency_axis": xf,
            "spectrum": magnitudes,
        }

    def _detect_with_welch(
        self, data: np.ndarray, sampling_rate: float, peak_height_ratio: float
    ) -> dict:
        if sampling_rate <= 0:
            raise ValueError("sampling_rate must be positive")
        if not 0 < peak_height_ratio <= 1:
            raise ValueError("peak_height_ratio must be in the interval (0, 1]")

        centered = data - np.mean(data)
        nperseg = min(256, len(centered))
        if nperseg < 8:
            return self._detect_with_fft(data, sampling_rate, peak_height_ratio)

        freqs, psd = welch(
            centered,
            fs=sampling_rate,
            nperseg=nperseg,
            noverlap=nperseg // 2,
            scaling="density",
        )
        max_power = float(np.max(psd)) if psd.size else 0.0
        peaks, _ = find_peaks(psd, height=max_power * peak_height_ratio)
        peaks = np.array([idx for idx in peaks if freqs[idx] > 0], dtype=int)

        dominant_freq = freqs[peaks]
        peak_power = psd[peaks]
        if len(peak_power) > 0:
            order = np.argsort(peak_power)[::-1]
            dominant_freq = dominant_freq[order]
            peak_power = peak_power[order]

        positive_psd = psd[freqs > 0]
        noise_floor = float(np.median(positive_psd)) if positive_psd.size else 0.0

        return {
            "method": "welch",
            "dominant_freq": dominant_freq,
            "peak_magnitude": peak_power,
            "confidence": _peak_confidence(peak_power, noise_floor),
            "noise_floor": noise_floor,
            "frequency_axis": freqs,
            "spectrum": psd,
        }

    def _detect_with_wavelet(
        self,
        data: np.ndarray,
        sampling_rate: float,
        peak_height_ratio: float,
        n_frequencies: int = 96,
        omega0: float = 6.0,
    ) -> dict:
        """Detect resonances with a Morlet continuous wavelet transform.

        The scalogram is computed by FFT-based convolution against
        L1-normalized analytic Morlet wavelets, so a sinusoid produces the same
        response magnitude at every frequency. The time-averaged scalogram
        (the global wavelet spectrum) is then searched for peaks exactly like
        the FFT/Welch paths, which keeps the return schema consistent. Unlike
        those paths, the full ``scalogram`` is also returned (when small enough
        to hold in memory), exposing when each resonance is active.
        """
        if sampling_rate <= 0:
            raise ValueError("sampling_rate must be positive")
        if not 0 < peak_height_ratio <= 1:
            raise ValueError("peak_height_ratio must be in the interval (0, 1]")

        n = len(data)
        # Require roughly two full cycles of the slowest resolvable frequency.
        min_frequency = 2.0 * sampling_rate / n if n else 0.0
        max_frequency = sampling_rate / 2.0
        if n < 16 or min_frequency >= max_frequency:
            return self._detect_with_fft(data, sampling_rate, peak_height_ratio)

        centered = data - np.mean(data)
        frequencies = np.geomspace(min_frequency, max_frequency, n_frequencies)
        scales = omega0 / (2.0 * np.pi * frequencies)

        angular = 2.0 * np.pi * np.fft.fftfreq(n, d=1.0 / sampling_rate)
        analytic_mask = angular > 0
        data_hat = np.fft.fft(centered)

        keep_scalogram = n * n_frequencies <= 8_000_000
        scalogram = np.empty((n_frequencies, n)) if keep_scalogram else None
        global_spectrum = np.empty(n_frequencies)

        # Chunk over scales so the (chunk, n) wavelet window stays bounded in memory.
        chunk = max(1, 4_000_000 // n)
        for start in range(0, n_frequencies, chunk):
            stop = min(start + chunk, n_frequencies)
            window = np.exp(-0.5 * (scales[start:stop, None] * angular[None, :] - omega0) ** 2)
            window *= analytic_mask[None, :]
            power = np.abs(np.fft.ifft(data_hat[None, :] * window, axis=1)) ** 2
            global_spectrum[start:stop] = power.mean(axis=1)
            if scalogram is not None:
                scalogram[start:stop] = power

        max_power = float(np.max(global_spectrum)) if global_spectrum.size else 0.0
        peaks, _ = find_peaks(global_spectrum, height=max_power * peak_height_ratio)

        dominant_freq = self._refine_wavelet_peaks(frequencies, global_spectrum, peaks)
        peak_power = global_spectrum[peaks]
        if len(peak_power) > 0:
            order = np.argsort(peak_power)[::-1]
            dominant_freq = dominant_freq[order]
            peak_power = peak_power[order]

        noise_floor = float(np.median(global_spectrum)) if global_spectrum.size else 0.0

        return {
            "method": "wavelet",
            "dominant_freq": dominant_freq,
            "peak_magnitude": peak_power,
            "confidence": _peak_confidence(peak_power, noise_floor),
            "noise_floor": noise_floor,
            "frequency_axis": frequencies,
            "spectrum": global_spectrum,
            "scalogram": scalogram,
            "time_axis": np.arange(n) / sampling_rate,
        }

    @staticmethod
    def _refine_wavelet_peaks(
        frequencies: np.ndarray, spectrum: np.ndarray, peaks: np.ndarray
    ) -> np.ndarray:
        """Refine peak frequencies with a parabolic fit in log-frequency space.

        The wavelet frequency grid is geometric, so interior peaks are sharpened
        by fitting a parabola through the peak and its neighbors and shifting the
        estimate by the vertex offset (clamped to half a grid step).
        """
        refined = frequencies[peaks].astype(float)
        if len(peaks) == 0 or len(frequencies) < 2:
            return refined

        log_step = float(np.log(frequencies[1]) - np.log(frequencies[0]))
        for i, peak in enumerate(peaks):
            if peak <= 0 or peak >= len(spectrum) - 1:
                continue
            left, center, right = spectrum[peak - 1], spectrum[peak], spectrum[peak + 1]
            curvature = left - 2.0 * center + right
            if abs(curvature) <= _EPS:
                continue
            offset = float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))
            refined[i] = float(np.exp(np.log(frequencies[peak]) + offset * log_step))
        return refined

    def _detect_with_markov(self, data: np.ndarray, n_clusters: int) -> dict:
        if n_clusters <= 1:
            raise ValueError("n_clusters must be greater than 1")

        if data.ndim == 1:
            data = data.reshape(-1, 1)

        if len(data) < n_clusters:
            raise ValueError("n_clusters cannot exceed number of observations")

        if not SKLEARN_AVAILABLE:
            raise ImportError(
                "sklearn is required for markov resonance detection. "
                "Install it with: pip install scikit-learn"
            )

        kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
        states = kmeans.fit_predict(data)
        mc = MarkovChain(states)
        resonant_states = np.where(np.diag(mc.transition_matrix) > 0.9)[0]

        return {
            "method": "markov",
            "transition_matrix": mc.transition_matrix,
            "stationary_distribution": mc.stationary_distribution,
            "resonant_states": resonant_states,
            "clusters": states,
        }


class RootingAnalyzer:
    """Analyze directed dependencies among system components."""

    def analyze(
        self,
        data: np.ndarray,
        max_lag: int = 1,
        n_surrogates: int = 0,
        random_state: Optional[int] = None,
        alpha: float = 0.05,
        method: str = "lagged_correlation",
        surrogate_method: str = "circular_shift",
        correction: str = "max_statistic",
        whitening_max_order: Optional[int] = None,
    ) -> dict:
        """Estimate directed lead-lag rooting scores among variables.

        ``method`` is one of :data:`ROOTING_METHODS`:

        * ``"lagged_correlation"`` (default) scores each directed pair by the
          largest absolute correlation between the source and the target's
          future over lags ``1..max_lag``.
        * ``"whitened_correlation"`` computes the same score after filtering
          both series with the target's whitening filter: a Burg
          autoregressive filter, order chosen by AIC up to
          ``whitening_max_order`` (default ``floor(10 * log10(n))``, at most
          ``(n - 1) // 4``). The filter turns the target into nearly white
          innovations while keeping any lagged relationship, so the target's
          own rhythm and memory neither hide a lead nor create a reverse one.
          The result adds a ``whitening`` entry with the selected orders and
          filter coefficients. ``results/expected/whitened_rooting_study.json``
          compares the two statistics.
        * ``"transfer_entropy"`` uses ``pyinform`` when it is available and
          otherwise falls back to lagged correlation, reporting the method
          actually used.

        Surrogate inference uses one of three nulls, each resting on a stated
        assumption about the series:

        * ``"circular_shift"`` (default) assumes stationarity. Every series is
          rolled by its own random offset, so each keeps its joint distribution
          except at one seam while the alignment between series is destroyed.
        * ``"phase_randomization"`` assumes a stationary linear Gaussian
          process. Every series keeps its periodogram exactly, hence its
          sample autocorrelation at every lag, and receives new random phases.
        * ``"permutation"`` assumes serial independence. Shuffling time points
          destroys each series' memory, so it is valid only for white noise.

        ``results/expected/dependent_noise_null_study.json`` measures the
        family-wise error of each null under long memory, volatility
        clustering, and a random walk. Raw empirical p-values are always
        reported, alongside max-statistic adjusted p-values for family-wise
        control across all directed edges.
        """

        if data.ndim != 2 or data.shape[1] < 2:
            raise ValueError("Data must be a multivariate time series with at least two variables.")
        if max_lag < 1:
            raise ValueError("max_lag must be at least 1")
        if n_surrogates < 0:
            raise ValueError("n_surrogates must be non-negative")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in the interval (0, 1)")
        if surrogate_method not in SURROGATE_METHODS:
            raise ValueError(
                "surrogate_method must be one of 'circular_shift', 'phase_randomization', "
                "or 'permutation'"
            )
        if correction not in {"max_statistic", "none"}:
            raise ValueError("correction must be 'max_statistic' or 'none'")
        if method not in ROOTING_METHODS:
            raise ValueError(
                "method must be one of 'lagged_correlation', 'transfer_entropy', "
                "or 'whitened_correlation'"
            )

        data = np.asarray(data, dtype=float)
        if not np.all(np.isfinite(data)):
            raise ValueError("data contains non-finite values")

        whitening: Optional[dict] = None
        if method == "whitened_correlation":
            whitened = whiten_targets(data, whitening_max_order)
            self._check_whitened_rows(whitened, max_lag, n_surrogates, surrogate_method)
            scores, effective_lag = self._whitened_correlation_scores(whitened.blocks, max_lag)
            p_values, adjusted_p_values = self._whitened_surrogate_statistics(
                blocks=whitened.blocks,
                observed=scores,
                max_lag=max_lag,
                n_surrogates=n_surrogates,
                random_state=random_state,
                surrogate_method=surrogate_method,
            )
            method_used = "whitened_correlation"
            whitening = whitened.metadata()
        else:
            scores, effective_lag, method_used = self._score_matrix(data, max_lag, method)
            p_values, adjusted_p_values = self._surrogate_statistics(
                data=data,
                observed=scores,
                max_lag=max_lag,
                n_surrogates=n_surrogates,
                random_state=random_state,
                method_used=method_used,
                surrogate_method=surrogate_method,
            )
        edge_threshold = float(np.mean(scores) + np.std(scores))
        candidate_edges = self._candidate_edges(scores, effective_lag, edge_threshold)
        significant_edges = self._significant_edges(
            candidate_edges=candidate_edges,
            p_values=p_values,
            adjusted_p_values=adjusted_p_values,
            alpha=alpha,
            correction=correction,
        )

        result = {
            "method": method_used,
            "score_matrix": scores,
            "transfer_entropy": scores,
            "effective_lag": effective_lag,
            "p_values": p_values,
            "adjusted_p_values": adjusted_p_values,
            "alpha": alpha,
            "edge_threshold": edge_threshold,
            "candidate_edges": candidate_edges,
            "significant_edges": significant_edges,
            "correction": correction,
            "surrogate_method": surrogate_method,
            "n_surrogates": n_surrogates,
            "minimum_attainable_p_value": 1.0 / (n_surrogates + 1.0),
            "inference_available": n_surrogates > 0,
        }
        if whitening is not None:
            result["whitening"] = whitening
        return result

    @staticmethod
    def _check_whitened_rows(
        whitened: WhitenedTargets, max_lag: int, n_surrogates: int, surrogate_method: str
    ) -> None:
        """Fail clearly when the whitening filters leave too few rows."""
        n_variables = whitened.blocks.shape[0]
        needed = max_lag + 2
        if n_surrogates > 0 and surrogate_method == "circular_shift":
            needed = max(needed, n_variables * (max_lag + 1))
        if whitened.rows_used < needed:
            orders = ", ".join(str(order) for order in whitened.orders)
            raise ValueError(
                f"Whitening leaves {whitened.rows_used} rows (filter orders {orders}), but "
                f"this test needs at least {needed}; use fewer lags, a lower "
                "whitening_max_order, or a longer record."
            )

    def _whitened_correlation_scores(
        self, blocks: np.ndarray, max_lag: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Score every source against each target on that target's block."""
        n_variables = blocks.shape[0]
        scores = np.zeros((n_variables, n_variables), dtype=float)
        effective_lag = np.zeros((n_variables, n_variables), dtype=int)
        for target in range(n_variables):
            block_scores, block_lags = self._lagged_correlation_scores(blocks[target], max_lag)
            scores[:, target] = block_scores[:, target]
            effective_lag[:, target] = block_lags[:, target]
        return scores, effective_lag

    def _whitened_surrogate_statistics(
        self,
        blocks: np.ndarray,
        observed: np.ndarray,
        max_lag: int,
        n_surrogates: int,
        random_state: Optional[int],
        surrogate_method: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Surrogate p-values for whitened scores.

        Each surrogate draws one transform per variable and applies it to that
        variable's column in every block, which matches transforming the raw
        series before a circular filter. Scores are computed in batches, and
        the p-value formulas are those of :meth:`_surrogate_statistics`.
        """
        p_values = np.full_like(observed, np.nan, dtype=float)
        adjusted_p_values = np.full_like(observed, np.nan, dtype=float)
        np.fill_diagonal(p_values, 1.0)
        np.fill_diagonal(adjusted_p_values, 1.0)
        if n_surrogates == 0:
            return p_values, adjusted_p_values

        rng = np.random.default_rng(random_state)
        n_variables, n_rows, _ = blocks.shape
        targets = np.arange(n_variables)
        exceedances = np.zeros_like(observed, dtype=float)
        max_exceedances = np.zeros_like(observed, dtype=float)
        off_diagonal = ~np.eye(n_variables, dtype=bool)
        batch = max(1, min(n_surrogates, 4_000_000 // max(1, blocks.size)))
        remaining = n_surrogates
        while remaining:
            size = min(batch, remaining)
            stack = np.stack(
                [
                    self._whitened_surrogate(blocks, max_lag, rng, surrogate_method)
                    for _ in range(size)
                ]
            )
            full = self._stacked_lagged_correlation_scores(
                stack.reshape(size * n_variables, n_rows, n_variables), max_lag
            ).reshape(size, n_variables, n_variables, n_variables)
            # full[b, j, i, l] scores source i against target l on block j; each
            # target is scored on its own block, giving (surrogate, source, target).
            surrogate_scores = full[:, targets, :, targets].transpose(1, 2, 0)
            exceedances += np.sum(surrogate_scores >= observed, axis=0)
            family_max = np.max(surrogate_scores[:, off_diagonal], axis=1)
            max_exceedances += np.sum(family_max[:, None, None] >= observed, axis=0)
            remaining -= size

        p_values = (exceedances + 1.0) / (n_surrogates + 1.0)
        adjusted_p_values = (max_exceedances + 1.0) / (n_surrogates + 1.0)
        np.fill_diagonal(p_values, 1.0)
        np.fill_diagonal(adjusted_p_values, 1.0)
        return p_values, adjusted_p_values

    def _whitened_surrogate(
        self,
        blocks: np.ndarray,
        max_lag: int,
        rng: np.random.Generator,
        surrogate_method: str,
    ) -> np.ndarray:
        """One surrogate of every block, transforming each variable consistently."""
        n_variables, n_rows, _ = blocks.shape
        if surrogate_method == "phase_randomization":
            spectrum = np.fft.rfft(blocks, axis=1)
            rotation = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, (spectrum.shape[1], n_variables)))
            rotation[0] = 1.0
            if n_rows % 2 == 0:
                rotation[-1] = 1.0
            return np.fft.irfft(spectrum * rotation, n=n_rows, axis=1)
        surrogate = np.empty_like(blocks)
        if surrogate_method == "permutation":
            for index in range(n_variables):
                surrogate[:, :, index] = blocks[:, rng.permutation(n_rows), index]
            return surrogate
        offsets = self._circular_shift_offsets(n_rows, n_variables, max_lag + 1, rng)
        for index, shift in enumerate(offsets):
            surrogate[:, :, index] = np.roll(blocks[:, :, index], int(shift), axis=1)
        return surrogate

    def _score_matrix(
        self, data: np.ndarray, max_lag: int, method: str
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        if method == "transfer_entropy" and PYINFORM_AVAILABLE:
            scores, effective_lag = self._transfer_entropy_scores(data, max_lag)
            return scores, effective_lag, "transfer_entropy"
        if method == "transfer_entropy" and not PYINFORM_AVAILABLE:
            logger.info("pyinform unavailable; using lagged correlation rooting")
        scores, effective_lag = self._lagged_correlation_scores(data, max_lag)
        return scores, effective_lag, "lagged_correlation"

    def _lagged_correlation_scores(
        self, data: np.ndarray, max_lag: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_samples, n_variables = data.shape
        scores = np.zeros((n_variables, n_variables), dtype=float)
        effective_lag = np.ones((n_variables, n_variables), dtype=int)
        np.fill_diagonal(effective_lag, 0)

        # One standardized cross-correlation matrix per lag instead of a
        # corrcoef call per (source, target, lag) triple.
        for lag in range(1, max_lag + 1):
            n_pairs = n_samples - lag
            if n_pairs < 2:
                break
            x = data[:-lag]
            y = data[lag:]
            x_std = np.std(x, axis=0)
            y_std = np.std(y, axis=0)
            x_z = (x - np.mean(x, axis=0)) / np.where(x_std > _EPS, x_std, 1.0)
            y_z = (y - np.mean(y, axis=0)) / np.where(y_std > _EPS, y_std, 1.0)
            corr = np.abs(x_z.T @ y_z) / n_pairs
            corr[x_std <= _EPS, :] = 0.0
            corr[:, y_std <= _EPS] = 0.0
            np.fill_diagonal(corr, 0.0)
            improved = corr > scores
            scores[improved] = corr[improved]
            effective_lag[improved] = lag
        return scores, effective_lag

    @staticmethod
    def _stacked_lagged_correlation_scores(stack: np.ndarray, max_lag: int) -> np.ndarray:
        """Max-over-lags absolute correlation for a stack of series.

        ``stack`` has shape ``(n_series_sets, n_samples, n_variables)``. The
        arithmetic mirrors :meth:`_lagged_correlation_scores` for each set.
        """
        n_sets, n_samples, n_variables = stack.shape
        scores = np.zeros((n_sets, n_variables, n_variables), dtype=float)
        diagonal = np.eye(n_variables, dtype=bool)
        for lag in range(1, max_lag + 1):
            n_pairs = n_samples - lag
            if n_pairs < 2:
                break
            x = stack[:, :-lag, :]
            y = stack[:, lag:, :]
            x_std = np.std(x, axis=1, keepdims=True)
            y_std = np.std(y, axis=1, keepdims=True)
            x_z = (x - np.mean(x, axis=1, keepdims=True)) / np.where(x_std > _EPS, x_std, 1.0)
            y_z = (y - np.mean(y, axis=1, keepdims=True)) / np.where(y_std > _EPS, y_std, 1.0)
            corr = np.abs(np.matmul(x_z.transpose(0, 2, 1), y_z)) / n_pairs
            corr *= (x_std[:, 0, :] > _EPS)[:, :, None]
            corr *= (y_std[:, 0, :] > _EPS)[:, None, :]
            corr[:, diagonal] = 0.0
            np.maximum(scores, corr, out=scores)
        return scores

    def _transfer_entropy_scores(
        self, data: np.ndarray, max_lag: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_variables = data.shape[1]
        scores = np.zeros((n_variables, n_variables), dtype=float)
        effective_lag = np.ones((n_variables, n_variables), dtype=int)
        data_discrete = self._discretize_data(data)

        for source in range(n_variables):
            for target in range(n_variables):
                if source == target:
                    continue
                best_score = 0.0
                best_lag = 1
                for lag in range(1, max_lag + 1):
                    try:
                        shifted_source = data_discrete[:-lag, source]
                        shifted_target = data_discrete[lag:, target]
                        score = float(transfer_entropy(shifted_source, shifted_target, k=1))
                    except Exception as exc:
                        logger.warning(
                            "Transfer entropy failed for pair (%s, %s): %s", source, target, exc
                        )
                        score = 0.0
                    if score > best_score:
                        best_score = score
                        best_lag = lag
                scores[source, target] = best_score
                effective_lag[source, target] = best_lag
        return scores, effective_lag

    def _surrogate_statistics(
        self,
        data: np.ndarray,
        observed: np.ndarray,
        max_lag: int,
        n_surrogates: int,
        random_state: Optional[int],
        method_used: str,
        surrogate_method: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        p_values = np.full_like(observed, np.nan, dtype=float)
        adjusted_p_values = np.full_like(observed, np.nan, dtype=float)
        np.fill_diagonal(p_values, 1.0)
        np.fill_diagonal(adjusted_p_values, 1.0)
        if n_surrogates == 0:
            return p_values, adjusted_p_values

        rng = np.random.default_rng(random_state)
        exceedances = np.zeros_like(observed, dtype=float)
        max_exceedances = np.zeros_like(observed, dtype=float)
        off_diagonal = ~np.eye(observed.shape[0], dtype=bool)

        if method_used == "lagged_correlation":
            # Score surrogates in batches: one stacked product per lag instead
            # of a Python-level pass per surrogate. Surrogates are drawn in the
            # same order as the one-at-a-time path, so seeds keep their meaning.
            batch = max(1, min(n_surrogates, 4_000_000 // max(1, data.size)))
            remaining = n_surrogates
            while remaining:
                size = min(batch, remaining)
                stack = np.stack(
                    [
                        self._generate_surrogate(data, max_lag, rng, surrogate_method)
                        for _ in range(size)
                    ]
                )
                surrogate_scores = self._stacked_lagged_correlation_scores(stack, max_lag)
                exceedances += np.sum(surrogate_scores >= observed, axis=0)
                family_max = np.max(surrogate_scores[:, off_diagonal], axis=1)
                max_exceedances += np.sum(family_max[:, None, None] >= observed, axis=0)
                remaining -= size
        else:
            for _ in range(n_surrogates):
                surrogate = self._generate_surrogate(data, max_lag, rng, surrogate_method)
                surrogate_scores, _, _ = self._score_matrix(surrogate, max_lag, method_used)
                exceedances += surrogate_scores >= observed
                family_max = float(np.max(surrogate_scores[off_diagonal]))
                max_exceedances += family_max >= observed

        p_values = (exceedances + 1.0) / (n_surrogates + 1.0)
        adjusted_p_values = (max_exceedances + 1.0) / (n_surrogates + 1.0)
        np.fill_diagonal(p_values, 1.0)
        np.fill_diagonal(adjusted_p_values, 1.0)
        return p_values, adjusted_p_values

    def _generate_surrogate(
        self,
        data: np.ndarray,
        max_lag: int,
        rng: np.random.Generator,
        surrogate_method: str,
    ) -> np.ndarray:
        surrogate = data.copy()
        n_samples, n_variables = surrogate.shape

        if surrogate_method == "permutation":
            for index in range(n_variables):
                surrogate[:, index] = rng.permutation(surrogate[:, index])
            return surrogate
        if surrogate_method == "phase_randomization":
            return phase_randomized_surrogate(surrogate, rng)

        minimum_separation = max_lag + 1
        required_samples = n_variables * minimum_separation
        if n_samples < required_samples:
            raise ValueError(
                "Circular-shift surrogate assignment is impossible; use more "
                "samples, fewer variables, or surrogate_method='permutation'."
            )

        offsets = self._circular_shift_offsets(n_samples, n_variables, minimum_separation, rng)
        for index, shift in enumerate(offsets):
            surrogate[:, index] = np.roll(surrogate[:, index], int(shift))
        return surrogate

    @staticmethod
    def _circular_shift_offsets(
        n_samples: int, n_variables: int, minimum_separation: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Draw one valid shift configuration uniformly at random.

        A configuration anchors series 0 at offset 0 and places every other
        series so that all pairwise circular distances are at least
        ``minimum_separation``. Walking the circle from 0 splits it into
        ``n_variables`` gaps, so a configuration is exactly an ordering of the
        remaining series plus a composition of ``n_samples`` into gaps of at
        least ``minimum_separation``. Drawing the ordering uniformly and the
        composition uniformly (stars and bars) is therefore uniform over every
        valid configuration.

        Uniformity is what makes the surrogate p-values valid. Splitting the
        slack with a multinomial draw instead concentrates every surrogate near
        evenly spaced offsets, so the surrogates are near copies of one
        another, the null is too narrow, and the family-wise error rate on
        independent white noise is about 0.12 at a nominal 0.05.
        """
        slack = n_samples - n_variables * minimum_separation
        bars = np.sort(rng.choice(slack + n_variables - 1, size=n_variables - 1, replace=False))
        edges = np.concatenate(([-1], bars, [slack + n_variables - 1]))
        gaps = minimum_separation + np.diff(edges) - 1
        positions = np.cumsum(gaps[:-1])
        offsets = np.zeros(n_variables, dtype=int)
        offsets[1 + rng.permutation(n_variables - 1)] = positions
        return offsets

    def _candidate_edges(
        self, scores: np.ndarray, effective_lag: np.ndarray, edge_threshold: float
    ) -> List[Dict[str, object]]:
        edges: List[Dict[str, object]] = []
        n_variables = scores.shape[0]
        for source in range(n_variables):
            for target in range(n_variables):
                if source == target:
                    continue
                score = float(scores[source, target])
                if score > edge_threshold:
                    edges.append(
                        {
                            "source": f"dim_{source}",
                            "target": f"dim_{target}",
                            "weight": score,
                            "lag": int(effective_lag[source, target]),
                        }
                    )
        edges.sort(key=lambda edge: float(cast(float, edge["weight"])), reverse=True)
        return edges

    def _significant_edges(
        self,
        candidate_edges: List[Dict[str, object]],
        p_values: np.ndarray,
        adjusted_p_values: np.ndarray,
        alpha: float,
        correction: str,
    ) -> List[Dict[str, object]]:
        edges: List[Dict[str, object]] = []
        for edge in candidate_edges:
            source = int(str(cast(str, edge["source"])).split("_")[1])
            target = int(str(cast(str, edge["target"])).split("_")[1])
            p_value = float(p_values[source, target])
            adjusted_p_value = float(adjusted_p_values[source, target])
            selected_p_value = adjusted_p_value if correction == "max_statistic" else p_value
            if np.isfinite(selected_p_value) and selected_p_value <= alpha:
                edges.append(
                    {
                        "source": edge["source"],
                        "target": edge["target"],
                        "weight": edge["weight"],
                        "p_value": p_value,
                        "adjusted_p_value": adjusted_p_value,
                        "lag": edge["lag"],
                    }
                )
        return edges

    def _discretize_data(self, data: np.ndarray, n_bins: int = 10) -> np.ndarray:
        data_discrete = np.zeros_like(data, dtype=int)

        for i in range(data.shape[1]):
            _, bin_edges = np.histogram(data[:, i], bins=n_bins)
            data_discrete[:, i] = np.digitize(data[:, i], bin_edges[1:-1])

        return data_discrete


class DepthCalculator:
    """Calculate the normalized DRR resonance depth metric."""

    def calculate(
        self,
        data: np.ndarray,
        window_size: int,
        sampling_rate: float = 1.0,
        resonance_frequencies: Optional[np.ndarray] = None,
    ) -> dict:
        """Compute the composite normalized Resonance Depth metric.

        The return payload includes the scalar depth, component scores, a compact
        confidence interval, and the target frequency used for scoring.
        """

        if window_size <= 0:
            raise ValueError("window_size must be a positive integer")
        if sampling_rate <= 0:
            raise ValueError("sampling_rate must be positive")

        data = np.asarray(data, dtype=float)
        finite_mask = np.isfinite(data)
        if not np.all(finite_mask):
            logger.warning(
                "DepthCalculator: %d non-finite values filtered from input", np.sum(~finite_mask)
            )
            data = data[finite_mask]

        if len(data) < window_size:
            return self._empty_result()

        window_data = data[-window_size:]
        rolling_std = float(np.std(window_data, ddof=1)) if len(window_data) > 1 else 0.0
        target_frequency = self._select_target_frequency(
            window_data, sampling_rate, resonance_frequencies
        )

        spectral_concentration = self._spectral_concentration(
            window_data, sampling_rate, target_frequency
        )
        temporal_persistence = self._temporal_persistence(
            data, window_size, sampling_rate, target_frequency
        )
        phase_coherence = self._phase_coherence(window_data, sampling_rate, target_frequency)
        amplitude_stability = self._amplitude_stability(window_data)

        components = {
            "spectral_concentration": spectral_concentration,
            "temporal_persistence": temporal_persistence,
            "phase_coherence": phase_coherence,
            "amplitude_stability": amplitude_stability,
        }
        resonance_depth = _clip01(
            0.35 * spectral_concentration
            + 0.25 * temporal_persistence
            + 0.25 * phase_coherence
            + 0.15 * amplitude_stability
        )
        confidence_interval = self._confidence_interval(resonance_depth, len(window_data))

        return {
            "method": DEPTH_METHOD_VERSION,
            "resonance_depth": resonance_depth,
            "components": components,
            "confidence_interval": confidence_interval,
            "target_frequency_hz": target_frequency,
            "legacy_rolling_std": rolling_std,
        }

    def _empty_result(self) -> dict:
        return {
            "method": DEPTH_METHOD_VERSION,
            "resonance_depth": 0.0,
            "components": {
                "spectral_concentration": 0.0,
                "temporal_persistence": 0.0,
                "phase_coherence": 0.0,
                "amplitude_stability": 0.0,
            },
            "confidence_interval": (0.0, 0.0),
            "target_frequency_hz": 0.0,
            "legacy_rolling_std": 0.0,
        }

    def _select_target_frequency(
        self,
        data: np.ndarray,
        sampling_rate: float,
        resonance_frequencies: Optional[np.ndarray],
    ) -> float:
        if resonance_frequencies is not None:
            freqs = np.asarray(resonance_frequencies, dtype=float)
            freqs = freqs[np.isfinite(freqs) & (freqs > 0)]
            if freqs.size:
                return float(freqs[0])

        nperseg = min(256, len(data))
        if nperseg < 8:
            return 0.0
        freqs, psd = welch(data - np.mean(data), fs=sampling_rate, nperseg=nperseg)
        positive = np.flatnonzero(freqs > 0)
        if positive.size == 0:
            return 0.0
        peak = int(positive[np.argmax(psd[positive])])
        return max(_interpolate_peak(freqs, psd, peak), 0.0)

    def _spectral_concentration(
        self, data: np.ndarray, sampling_rate: float, target_frequency: float
    ) -> float:
        nperseg = min(256, len(data))
        if nperseg < 8:
            return 0.0
        freqs, psd = welch(data - np.mean(data), fs=sampling_rate, nperseg=nperseg)
        positive = freqs > 0
        total_power = float(np.sum(psd[positive]))
        if total_power <= _EPS:
            return 0.0

        if target_frequency <= 0:
            return _clip01(float(np.max(psd[positive]) / total_power))

        nearest = int(np.argmin(np.abs(freqs - target_frequency)))
        band = np.arange(max(0, nearest - 1), min(len(psd), nearest + 2))
        resonant_power = float(np.sum(psd[band]))
        return _clip01(resonant_power / total_power)

    def _temporal_persistence(
        self, data: np.ndarray, window_size: int, sampling_rate: float, target_frequency: float
    ) -> float:
        if target_frequency <= 0:
            return 0.0

        segment_size = min(window_size, max(32, len(data) // 4))
        if len(data) < segment_size:
            return 0.0

        scores = []
        # One frequency bin of the segment spectrum. The tolerance is expressed
        # in the same units as the sampling rate, so the score is unchanged when
        # the series is relabeled from, say, Hz to cycles per month.
        tolerance = sampling_rate / min(256, segment_size)
        for start in range(0, len(data) - segment_size + 1, segment_size):
            segment = data[start : start + segment_size]
            freq = self._select_target_frequency(segment, sampling_rate, None)
            if freq <= 0:
                continue
            scores.append(np.exp(-(((freq - target_frequency) / tolerance) ** 2)))
        if not scores:
            return 0.0
        return _clip01(float(np.mean(scores)))

    def _phase_coherence(
        self, data: np.ndarray, sampling_rate: float, target_frequency: float
    ) -> float:
        if target_frequency <= 0 or len(data) < 4:
            return 0.0
        analytic = hilbert(data - np.mean(data))
        phase = np.unwrap(np.angle(analytic))
        expected = 2 * np.pi * target_frequency * np.arange(len(data)) / sampling_rate
        residual = phase - expected
        coherence = abs(np.mean(np.exp(1j * residual)))
        return _clip01(float(coherence))

    def _amplitude_stability(self, data: np.ndarray) -> float:
        if len(data) < 4:
            return 0.0
        amplitude = np.abs(hilbert(data - np.mean(data)))
        mean_amp = float(np.mean(amplitude))
        if mean_amp <= _EPS:
            return 0.0
        return _clip01(1.0 - float(np.std(amplitude) / mean_amp))

    def _confidence_interval(self, resonance_depth: float, n_samples: int) -> Tuple[float, float]:
        effective_n = max(4, n_samples // 32)
        half_width = 1.96 * np.sqrt(
            max(resonance_depth * (1.0 - resonance_depth), 0.0) / effective_n
        )
        half_width = float(np.clip(half_width, 0.02, 0.25))
        return (_clip01(resonance_depth - half_width), _clip01(resonance_depth + half_width))


class AnomalyDetector:
    """Detect anomalies based on resonance depth."""

    def __init__(self, threshold: float):
        self.threshold = threshold

    def detect(self, resonance_depth: float) -> bool:
        return resonance_depth > self.threshold

    def reset_history(self) -> None:
        """Reset detector history.

        The current threshold detector is stateless, so this method is a stable
        compatibility hook for future streaming anomaly detectors.
        """

        return None
