//! DRR's lead-lag score, kept up to date one sample at a time.
//!
//! `RootingAnalyzer` in the Python package scores "does `x` lead `y`" as the
//! largest absolute correlation between `x[t]` and `y[t + lag]` over lags
//! `1..=max_lag`, taken over a window. Recomputing that costs
//! `window * max_lag` operations per sample. This node keeps running sums, so a
//! sample and an evaluation each cost about `max_lag`.

use crate::market::Clock;
use crate::{state, value, Eval, EventKind, Graph, Handle, Inputs, Ring};

/// Below this share of the largest sum of squares seen since the last rebuild, a
/// variance may be mostly rounding error, so it is recomputed from the window.
const TRUSTED_SHARE: f64 = 1e-4;

/// How strongly `x` leads `y`, over a sliding window of evenly spaced samples.
pub struct LeadLag {
    max_lag: usize,
    interval_ns: u64,
    x: Ring,
    y: Ring,
    /// Subtracted from every sample, so large price levels do not cost precision.
    origin: (f64, f64),
    sum_x: f64,
    sum_y: f64,
    sum_xx: f64,
    sum_yy: f64,
    /// `sum_xy[l - 1]` is the sum of `x[t] * y[t + l]` over the window.
    sum_xy: Box<[f64]>,
    peak_xx: f64,
    peak_yy: f64,
    last_ts: Option<u64>,
    restarts: u64,
}

impl LeadLag {
    /// # Panics
    /// If `max_lag` is zero or leaves fewer than two pairs in the window.
    pub fn new(window: usize, max_lag: usize, interval_ns: u64) -> Self {
        assert!(max_lag >= 1, "max_lag must be at least 1");
        assert!(
            window >= max_lag + 2,
            "window must exceed max_lag by at least 2"
        );
        LeadLag {
            max_lag,
            interval_ns,
            x: Ring::new(window),
            y: Ring::new(window),
            origin: (0.0, 0.0),
            sum_x: 0.0,
            sum_y: 0.0,
            sum_xx: 0.0,
            sum_yy: 0.0,
            sum_xy: vec![0.0; max_lag].into(),
            peak_xx: 0.0,
            peak_yy: 0.0,
            last_ts: None,
            restarts: 0,
        }
    }

    /// Times the window was emptied because a sample was missing or unusable.
    pub fn restarts(&self) -> u64 {
        self.restarts
    }

    /// Adds the sample taken at `ts`.
    ///
    /// A lag counted in samples means nothing across a gap, and DRR never fills
    /// or drops rows. So a late, early or non-finite sample starts a new window.
    pub fn sample(&mut self, ts: u64, x: f64, y: f64) {
        let on_time = self
            .last_ts
            .is_none_or(|last| ts == last + self.interval_ns);
        let usable = x.is_finite() && y.is_finite();
        if !(on_time && usable) && !self.x.is_empty() {
            self.x.clear();
            self.y.clear();
            self.restarts += 1;
        }
        self.last_ts = Some(ts);
        if usable {
            self.push(x, y);
        }
    }

    fn push(&mut self, x: f64, y: f64) {
        if self.x.is_empty() {
            self.origin = (x, y);
            self.zero_sums();
        }
        let n = self.x.len();
        if self.x.is_full() {
            let (x0, y0) = self.pair(0);
            for lag in 1..=self.max_lag {
                self.sum_xy[lag - 1] -= x0 * self.pair(lag).1;
            }
            self.sum_x -= x0;
            self.sum_y -= y0;
            self.sum_xx -= x0 * x0;
            self.sum_yy -= y0 * y0;
        }
        let (dx, dy) = (x - self.origin.0, y - self.origin.1);
        for lag in 1..=self.max_lag.min(n) {
            self.sum_xy[lag - 1] += self.pair(n - lag).0 * dy;
        }
        self.sum_x += dx;
        self.sum_y += dy;
        self.sum_xx += dx * dx;
        self.sum_yy += dy * dy;
        self.peak_xx = self.peak_xx.max(self.sum_xx);
        self.peak_yy = self.peak_yy.max(self.sum_yy);
        self.x.push(x);
        self.y.push(y);
        // One full recount per lap keeps rounding error bounded and moves the
        // origin with the price. Spread over the lap it costs `max_lag` a sample.
        if self.x.is_full() && self.x.at_start() {
            self.rebuild();
        }
    }

    /// Sample `i` of the window, relative to the origin.
    #[inline]
    fn pair(&self, i: usize) -> (f64, f64) {
        (self.x.get(i) - self.origin.0, self.y.get(i) - self.origin.1)
    }

    fn zero_sums(&mut self) {
        self.sum_x = 0.0;
        self.sum_y = 0.0;
        self.sum_xx = 0.0;
        self.sum_yy = 0.0;
        self.sum_xy.fill(0.0);
        self.peak_xx = 0.0;
        self.peak_yy = 0.0;
    }

    fn rebuild(&mut self) {
        self.zero_sums();
        self.origin = (self.x.get(0), self.y.get(0));
        for t in 0..self.x.len() {
            let (x, y) = self.pair(t);
            self.sum_x += x;
            self.sum_y += y;
            self.sum_xx += x * x;
            self.sum_yy += y * y;
            for lag in 1..=self.max_lag.min(t) {
                self.sum_xy[lag - 1] += self.pair(t - lag).0 * y;
            }
        }
        self.peak_xx = self.sum_xx;
        self.peak_yy = self.sum_yy;
    }

    /// The score and the lag it was found at. `None` until the window is full.
    pub fn best(&self) -> Option<(f64, usize)> {
        if !self.x.is_full() {
            return None;
        }
        let n = self.x.len();
        let mut best = (0.0, 1);
        // Pairs at lag `l` use every x but the last `l` and every y but the first.
        let (mut sx, mut sxx, mut sy, mut syy) = (self.sum_x, self.sum_xx, self.sum_y, self.sum_yy);
        for lag in 1..=self.max_lag {
            let x = self.pair(n - lag).0;
            let y = self.pair(lag - 1).1;
            sx -= x;
            sxx -= x * x;
            sy -= y;
            syy -= y * y;
            let m = (n - lag) as f64;
            let spread_x = sxx - sx * sx / m;
            let spread_y = syy - sy * sy / m;
            let trusted =
                spread_x > TRUSTED_SHARE * self.peak_xx && spread_y > TRUSTED_SHARE * self.peak_yy;
            let score = if trusted {
                (self.sum_xy[lag - 1] - sx * sy / m).abs() / (spread_x * spread_y).sqrt()
            } else {
                self.score_from_window(lag)
            };
            if score > best.0 {
                best = (score, lag);
            }
        }
        Some(best)
    }

    /// The batch formula, for windows where running sums cannot be trusted.
    fn score_from_window(&self, lag: usize) -> f64 {
        let m = self.x.len() - lag;
        // Measured from each segment's first value, a flat segment is exactly 0.
        // Measured from anywhere else, its rounded mean leaves a tiny spread, and
        // two flat series then look perfectly correlated.
        let (x0, y0) = (self.x.get(0), self.y.get(lag));
        let pairs = || (0..m).map(|t| (self.x.get(t) - x0, self.y.get(t + lag) - y0));
        let (sum_x, sum_y) = pairs().fold((0.0, 0.0), |s, (x, y)| (s.0 + x, s.1 + y));
        let (mean_x, mean_y) = (sum_x / m as f64, sum_y / m as f64);
        let (mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0);
        for (x, y) in pairs() {
            xx += (x - mean_x) * (x - mean_x);
            yy += (y - mean_y) * (y - mean_y);
            xy += (x - mean_x) * (y - mean_y);
        }
        // Same rule as the Python scorer: a flat series has no correlation.
        let deviation = |sum: f64| (sum / m as f64).sqrt();
        if deviation(xx) <= f64::EPSILON || deviation(yy) <= f64::EPSILON {
            return 0.0;
        }
        xy.abs() / (xx * yy).sqrt()
    }
}

impl Handle<Clock> for LeadLag {
    fn reads(&self) -> usize {
        2
    }
    fn handle(&mut self, clock: &Clock, inputs: Inputs<'_>) {
        self.sample(clock.ts, inputs.value(0), inputs.value(1));
    }
}
impl Eval for LeadLag {
    fn eval(&self, _: Inputs<'_>) -> f64 {
        self.best().map_or(f64::NAN, |(score, _)| score)
    }
}

/// The lag, in samples, at which a [`LeadLag`] found its score.
pub struct BestLag;
impl Eval for BestLag {
    fn reads(&self) -> usize {
        1
    }
    fn eval(&self, inputs: Inputs<'_>) -> f64 {
        inputs
            .state::<LeadLag>(0)
            .best()
            .map_or(f64::NAN, |(_, lag)| lag as f64)
    }
}

/// Window settings shared by every pair in a model.
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub samples: usize,
    pub max_lag: usize,
    pub interval_ns: u64,
}

/// Adds the score and lag for "`x` leads `y`", sampled on each clock event.
pub fn lead_lag(
    g: &mut Graph,
    clock: EventKind<Clock>,
    window: Window,
    x: &str,
    y: &str,
) -> [String; 2] {
    let score = format!("lead of {x} over {y}");
    let lag = format!("lag of {score}");
    if !g.has_node(&score) {
        g.node(
            &score,
            LeadLag::new(window.samples, window.max_lag, window.interval_ns),
        )
        .on(clock, [value(x), value(y)])
        .eval([]);
        g.node(&lag, BestLag).eval([state::<LeadLag>(&score)]);
    }
    [score, lag]
}
