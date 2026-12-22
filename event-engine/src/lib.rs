//! An event-driven feature engine whose per-event plans are compiled at startup.
//!
//! This is an independent, clean-room implementation of ideas described in Jane
//! Street's public article on Flex Model. It contains none of their code, and it
//! is not Flex Model. `EVIDENCE.md` lists which behavior is documented by the
//! article and which is a decision made here.
//!
//! * A **node** owns state. It has a handler for each event it subscribes to
//!   ([`Handle`]) and, optionally, an eval function ([`Eval`]).
//! * Handlers see **every** event. Evals run only when a handler or a feature
//!   request needs the value.
//! * [`Graph::build`] checks the graph and compiles one ordered list of steps per
//!   event kind and per feature vector. Nothing about the graph changes afterwards.
//! * The engine knows event **names** only. Payload types belong to whoever
//!   defines them, so new events need no change here.
#![forbid(unsafe_code)]

mod engine;
mod graph;
pub mod lead_lag;
pub mod market;
pub mod naive;
pub mod nodes;
pub mod replay;
mod ring;
pub mod session;

pub use engine::{Engine, Inputs};
pub use graph::{state, value, Action, BuildError, EventKind, Graph, NodeBuilder, Read, VectorId};
pub use ring::Ring;

/// Updates a node's state when an event of payload type `P` arrives.
///
/// Runs once for every event the node subscribed to, including events that
/// carry the same values as the one before.
pub trait Handle<P>: 'static {
    /// How many reads this handler expects. Checked when the graph is built.
    fn reads(&self) -> usize {
        0
    }
    fn handle(&mut self, event: &P, inputs: Inputs<'_>);
}

/// Computes a node's value from its state and inputs.
///
/// It takes `&self`: evaluating cannot record history, so running it more or
/// less often never changes a result. Return `f64::NAN` for "not available".
pub trait Eval: 'static {
    /// How many reads this eval expects. Checked when the graph is built.
    fn reads(&self) -> usize {
        0
    }
    fn eval(&self, inputs: Inputs<'_>) -> f64;
}
