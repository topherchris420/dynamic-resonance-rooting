"""DRR on a live stream of evenly spaced samples.

Recording a sample and analyzing the window are separate steps.
:meth:`RealTimeDRR.update` sees every sample and only stores it, which takes
constant time. :meth:`RealTimeDRR.analyze` and :meth:`RealTimeDRR.lead_lag` run
when a result is wanted, and use the same batch analyzers as recorded data, so
live and historical results cannot differ.
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from .modules import AnomalyDetector, DepthCalculator, ResonanceDetector
from .rooting import RootingAnalyzer

logger = logging.getLogger(__name__)


class RealTimeDRR:
    """
    Performs real-time DRR analysis on streaming data.

    Samples are kept in a ring buffer that is allocated once.
    """

    def __init__(
        self,
        window_size: int,
        n_variables: int = 1,
        threshold: float = 0.5,
        analysis_interval: int = 1,
        sampling_rate: float = 100.0,
    ):
        """
        Initializes the real-time DRR analyzer.

        Args:
            window_size (int): The size of the sliding window.
            n_variables (int): The number of variables in the time series.
            threshold (float): The anomaly detection threshold.
            analysis_interval (int): With :meth:`process_data_point`, run the
                full analysis every N-th point once the window is full. The
                default of 1 analyzes every point. To choose the moment
                yourself, call :meth:`update` and :meth:`analyze` instead.
            sampling_rate (float): Samples per second. Every reported frequency
                is in Hz at this rate.
        """
        if window_size <= 0:
            raise ValueError("window_size must be a positive integer")
        if n_variables <= 0:
            raise ValueError("n_variables must be a positive integer")
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if analysis_interval <= 0:
            raise ValueError("analysis_interval must be a positive integer")
        if not (np.isfinite(sampling_rate) and sampling_rate > 0):
            raise ValueError("sampling_rate must be positive and finite")

        self.window_size = window_size
        self.n_variables = n_variables
        self.analysis_interval = analysis_interval
        self.sampling_rate = float(sampling_rate)
        self._buffer = np.empty((window_size, n_variables), dtype=np.float64)
        self._count = 0  # total points inserted
        self.resonance_detector = ResonanceDetector()
        self.depth_calculator = DepthCalculator()
        self.anomaly_detector = AnomalyDetector(threshold)
        self.rooting_analyzer = RootingAnalyzer()

    def update(self, data_point: np.ndarray) -> None:
        """
        Records one sample without analyzing anything.

        Args:
            data_point: The new data point, shape (n_variables,) or scalar.

        Raises:
            ValueError: If the shape is wrong or a value is not finite. The
                window is left as it was. DRR assumes evenly spaced samples and
                never fills one in, so after a missing sample either supply a
                value you can justify or call :meth:`reset`.
        """
        if np.isscalar(data_point):
            if self.n_variables != 1:
                raise ValueError(f"Expected {self.n_variables} variables, got scalar value")
            data_point = np.array([data_point], dtype=np.float64)
        else:
            data_point = np.asarray(data_point, dtype=np.float64)
            if data_point.shape != (self.n_variables,):
                raise ValueError(
                    f"data_point must have shape ({self.n_variables},), got {data_point.shape}"
                )
        if not np.isfinite(data_point).all():
            raise ValueError(f"data_point must be finite, got {data_point.tolist()}")

        self._buffer[self._count % self.window_size] = data_point
        self._count += 1

    def process_data_point(self, data_point: np.ndarray) -> Optional[List[Dict[str, Any]]]:
        """
        Records one sample, then analyzes if the interval calls for it.

        Args:
            data_point: The new data point, as for :meth:`update`.

        Returns:
            The result of :meth:`analyze` once the window is full and the point
            lands on the configured ``analysis_interval``, otherwise ``None``.
        """
        self.update(data_point)
        if (self._count - self.window_size) % self.analysis_interval == 0:
            return self.analyze()
        return None

    def analyze(self) -> Optional[List[Dict[str, Any]]]:
        """
        Analyzes the current window.

        Returns:
            A list with one result dict per variable (resonances, depth, anomaly
            flag), or ``None`` until the window is full.
        """
        window = self._full_window()
        if window is None:
            return None

        results = []
        for i in range(self.n_variables):
            series = window[:, i]
            try:
                resonances = self.resonance_detector.detect(
                    series, sampling_rate=self.sampling_rate
                )
                depth = self.depth_calculator.calculate(
                    series, self.window_size, sampling_rate=self.sampling_rate
                )
                anomaly = self.anomaly_detector.detect(depth["resonance_depth"])
                results.append({"resonances": resonances, "depth": depth, "anomaly": anomaly})
            except Exception as e:
                logger.warning("Error processing variable %s: %s", i, e)
                results.append(
                    {
                        "resonances": {"dominant_freq": np.array([])},
                        "depth": {"resonance_depth": 0.0},
                        "anomaly": False,
                        "error": str(e),
                    }
                )
        return results

    def lead_lag(self, **options: Any) -> Optional[Dict[str, Any]]:
        """
        Finds which variables lead which in the current window.

        Args:
            **options: Passed to :meth:`drr_framework.RootingAnalyzer.analyze`,
                such as ``max_lag``, ``n_surrogates`` and ``random_state``.
                Significance needs ``n_surrogates`` above 0. Testing many
                overlapping windows is many tests; the correction covers the
                edges of one window, not the number of windows.

        Returns:
            The analyzer's result, or ``None`` until the window is full.
        """
        window = self._full_window()
        if window is None:
            return None
        return self.rooting_analyzer.analyze(window, **options)

    def reset(self) -> None:
        """Reset the data window and detector history."""
        self._count = 0
        self.anomaly_detector.reset_history()

    def get_window_data(self) -> Optional[np.ndarray]:
        """Get current window data as numpy array"""
        if self._count == 0:
            return None
        if self._count <= self.window_size:
            return self._buffer[: self._count].copy()
        # The next slot to write holds the oldest sample.
        return np.roll(self._buffer, -(self._count % self.window_size), axis=0)

    def _full_window(self) -> Optional[np.ndarray]:
        return self.get_window_data() if self._count >= self.window_size else None
