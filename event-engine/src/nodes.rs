//! Nodes that work with any event, and functions that combine them.
//!
//! The functions name each node after what it computes. Asking for the same
//! computation twice therefore returns the node that already exists.

use crate::{value, Eval, EventKind, Graph, Handle, Inputs, Ring};

/// `a - b`. Stateless, so it has no handler.
pub struct Diff;
impl Eval for Diff {
    fn reads(&self) -> usize {
        2
    }
    #[inline]
    fn eval(&self, inputs: Inputs<'_>) -> f64 {
        inputs.value(0) - inputs.value(1)
    }
}

/// Mean of one input over the last `n` events it was subscribed to.
///
/// Until `n` events have arrived it is the mean of those that have, and it is
/// NaN before the first. An unavailable (non-finite) input is counted in
/// `skipped` and leaves the history alone: added to the running sum, it would
/// make every later value NaN.
pub struct RollingMean {
    history: Ring,
    sum: f64,
    skipped: u64,
}
impl RollingMean {
    pub fn new(n: usize) -> Self {
        RollingMean {
            history: Ring::new(n),
            sum: 0.0,
            skipped: 0,
        }
    }
    pub fn skipped(&self) -> u64 {
        self.skipped
    }
    pub fn history(&self) -> &Ring {
        &self.history
    }

    #[inline]
    pub fn push(&mut self, x: f64) {
        if !x.is_finite() {
            self.skipped += 1;
            return;
        }
        self.sum += x - self.history.push(x).unwrap_or(0.0);
        // Adding and subtracting leaves rounding error behind. Summing afresh
        // once per lap stops it from building up over a long session.
        if self.history.at_start() {
            self.sum = self.history.iter().sum();
        }
    }
    #[inline]
    pub fn mean(&self) -> f64 {
        if self.history.is_empty() {
            f64::NAN
        } else {
            self.sum / self.history.len() as f64
        }
    }
}
impl<P> Handle<P> for RollingMean {
    fn reads(&self) -> usize {
        1
    }
    #[inline]
    fn handle(&mut self, _: &P, inputs: Inputs<'_>) {
        self.push(inputs.value(0));
    }
}
impl Eval for RollingMean {
    #[inline]
    fn eval(&self, _: Inputs<'_>) -> f64 {
        self.mean()
    }
}

/// How much an input moved between the last two events it was subscribed to.
pub struct Change {
    previous: f64,
    current: f64,
}
impl<P> Handle<P> for Change {
    fn reads(&self) -> usize {
        1
    }
    #[inline]
    fn handle(&mut self, _: &P, inputs: Inputs<'_>) {
        self.previous = std::mem::replace(&mut self.current, inputs.value(0));
    }
}
impl Eval for Change {
    #[inline]
    fn eval(&self, _: Inputs<'_>) -> f64 {
        self.current - self.previous
    }
}

/// Adds `a - b` and returns its name.
pub fn diff(g: &mut Graph, a: &str, b: &str) -> String {
    let name = format!("({a} - {b})");
    if !g.has_node(&name) {
        g.node(&name, Diff).eval([value(a), value(b)]);
    }
    name
}

/// Adds the mean of `input` over the last `n` events of a kind.
pub fn mean_over_last<P: 'static>(
    g: &mut Graph,
    event: EventKind<P>,
    n: usize,
    input: &str,
) -> String {
    let name = format!("mean of {input} over last {n} {}s", g.event_name(event));
    if !g.has_node(&name) {
        g.node(&name, RollingMean::new(n))
            .on(event, [value(input)])
            .eval([]);
    }
    name
}

/// Adds the move in `input` from one event of a kind to the next.
pub fn change<P: 'static>(g: &mut Graph, event: EventKind<P>, input: &str) -> String {
    let name = format!("change in {input} per {}", g.event_name(event));
    if !g.has_node(&name) {
        g.node(
            &name,
            Change {
                previous: f64::NAN,
                current: f64::NAN,
            },
        )
        .on(event, [value(input)])
        .eval([]);
    }
    name
}
