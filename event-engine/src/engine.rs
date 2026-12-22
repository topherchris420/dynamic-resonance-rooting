//! Running compiled plans. Nothing in this file allocates after startup.

use std::any::{type_name, Any};
use std::fmt::Write;

use crate::graph::{Action, EventKind, VectorId};

pub(crate) type EvalFn = fn(&dyn Any, Inputs<'_>) -> f64;
pub(crate) type HandleFn = fn(&mut dyn Any, &dyn Any, Inputs<'_>);

/// A resolved read: which node, and whether its value or its state.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Slot {
    Value(usize),
    State(usize),
}
impl Slot {
    pub(crate) fn node(&self) -> usize {
        match *self {
            Slot::Value(i) | Slot::State(i) => i,
        }
    }
    pub(crate) fn value(&self) -> Option<usize> {
        match *self {
            Slot::Value(i) => Some(i),
            Slot::State(_) => None,
        }
    }
    pub(crate) fn map(&self, f: impl Fn(usize) -> usize) -> Slot {
        match *self {
            Slot::Value(i) => Slot::Value(f(i)),
            Slot::State(i) => Slot::State(f(i)),
        }
    }
}

pub(crate) enum Run {
    Eval(EvalFn),
    Handle(HandleFn),
}

pub(crate) struct Step {
    pub(crate) node: usize,
    pub(crate) run: Run,
    pub(crate) reads: Box<[Slot]>,
}
pub(crate) type Plan = Box<[Step]>;

pub(crate) struct Vector {
    pub(crate) name: String,
    pub(crate) plan: Plan,
    pub(crate) slots: Box<[usize]>,
    pub(crate) out: Box<[f64]>,
}

/// The declared reads of the step being run, by position.
///
/// A node can reach nothing else, so it cannot use a value the planner did not
/// know it needed.
#[derive(Clone, Copy)]
pub struct Inputs<'a> {
    nodes: &'a [Box<dyn Any>],
    values: &'a [f64],
    reads: &'a [Slot],
}
impl<'a> Inputs<'a> {
    /// The value of read `i`, evaluated earlier in this same plan.
    #[inline]
    pub fn value(&self, i: usize) -> f64 {
        match self.reads[i] {
            Slot::Value(node) => self.values[node],
            Slot::State(_) => panic!("read {i} was declared with state(), not value()"),
        }
    }

    /// The state of read `i`, after any handler it has for this event.
    #[inline]
    pub fn state<T: 'static>(&self, i: usize) -> &'a T {
        match self.reads[i] {
            Slot::State(node) => self.nodes[node]
                .downcast_ref()
                .unwrap_or_else(|| panic!("read {i} was not declared as {}", type_name::<T>())),
            Slot::Value(_) => panic!("read {i} was declared with value(), not state()"),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.reads.len()
    }
    pub fn is_empty(&self) -> bool {
        self.reads.is_empty()
    }
}

/// A compiled graph, ready for events.
pub struct Engine {
    pub(crate) graph: u64,
    pub(crate) names: Box<[String]>,
    pub(crate) nodes: Box<[Box<dyn Any>]>,
    pub(crate) values: Box<[f64]>,
    pub(crate) events: Box<[String]>,
    pub(crate) plans: Box<[Plan]>,
    pub(crate) vectors: Box<[Vector]>,
    pub(crate) pruned: Vec<String>,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.describe())
    }
}

impl Engine {
    /// Runs everything subscribed to this event, in plan order.
    #[inline]
    pub fn dispatch<P: 'static>(&mut self, kind: EventKind<P>, event: &P) {
        assert_eq!(kind.graph, self.graph, "event kind from another graph");
        run(
            &self.plans[kind.index],
            &mut self.nodes,
            &mut self.values,
            event,
        );
    }

    /// Evaluates a feature vector now. The slice is reused by the next request.
    #[inline]
    pub fn request(&mut self, vector: VectorId) -> &[f64] {
        assert_eq!(vector.graph, self.graph, "vector from another graph");
        let vector = &mut self.vectors[vector.index];
        run(&vector.plan, &mut self.nodes, &mut self.values, &());
        for (out, &slot) in vector.out.iter_mut().zip(&*vector.slots) {
            *out = self.values[slot];
        }
        &vector.out
    }

    /// The steps run for an event, as (node, action).
    pub fn plan<P>(&self, kind: EventKind<P>) -> Vec<(&str, Action)> {
        assert_eq!(kind.graph, self.graph, "event kind from another graph");
        self.steps(&self.plans[kind.index])
    }

    /// The steps run for a feature request, as (node, action).
    pub fn request_plan(&self, vector: VectorId) -> Vec<(&str, Action)> {
        assert_eq!(vector.graph, self.graph, "vector from another graph");
        self.steps(&self.vectors[vector.index].plan)
    }

    fn steps(&self, plan: &Plan) -> Vec<(&str, Action)> {
        let action = |step: &Step| match step.run {
            Run::Eval(_) => Action::Eval,
            Run::Handle(_) => Action::Handle,
        };
        plan.iter()
            .map(|step| (self.names[step.node].as_str(), action(step)))
            .collect()
    }

    /// Nodes dropped because no feature vector or sink depends on them.
    pub fn pruned(&self) -> &[String] {
        &self.pruned
    }

    /// Looks inside a node, for tests and for reading results out of a sink.
    pub fn node<T: 'static>(&self, name: &str) -> Option<&T> {
        let i = self.names.iter().position(|n| n == name)?;
        self.nodes[i].downcast_ref()
    }

    /// Every plan as text.
    pub fn describe(&self) -> String {
        let events = self
            .events
            .iter()
            .zip(&*self.plans)
            .map(|(n, p)| (format!("on {n}"), p));
        let vectors = self
            .vectors
            .iter()
            .map(|v| (format!("on request for {}", v.name), &v.plan));
        let width = self.names.iter().map(String::len).max().unwrap_or(0);
        let mut text = String::new();
        for (title, plan) in events.chain(vectors) {
            writeln!(text, "{title}:").unwrap();
            for (name, action) in self.steps(plan) {
                writeln!(text, "  {name:width$}  {action}").unwrap();
            }
            if plan.is_empty() {
                writeln!(text, "  (nothing)").unwrap();
            }
        }
        text
    }
}

fn run(plan: &[Step], nodes: &mut [Box<dyn Any>], values: &mut [f64], event: &dyn Any) {
    for step in plan {
        // Reads always point below the node being run, so the split is enough
        // to hand out `&mut` to one node and `&` to everything it may read.
        let (below, rest) = nodes.split_at_mut(step.node);
        let inputs = Inputs {
            nodes: below,
            values,
            reads: &step.reads,
        };
        match step.run {
            Run::Eval(eval) => values[step.node] = eval(rest[0].as_ref(), inputs),
            Run::Handle(handle) => handle(rest[0].as_mut(), event, inputs),
        }
    }
}
