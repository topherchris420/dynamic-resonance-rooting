//! Declaring nodes and events, checking them, and planning.

use std::any::{type_name, Any, TypeId};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fmt;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::engine::{Engine, EvalFn, HandleFn, Inputs, Plan, Run, Slot, Step, Vector};
use crate::{Eval, Handle};

static NEXT_GRAPH: AtomicU64 = AtomicU64::new(0);

/// Names an event kind whose payload is `P`. Obtained from [`Graph::event`].
pub struct EventKind<P> {
    pub(crate) index: usize,
    pub(crate) graph: u64,
    payload: PhantomData<fn(&P)>,
}
impl<P> Clone for EventKind<P> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<P> Copy for EventKind<P> {}

/// Names a feature vector. Obtained from [`Graph::vector`].
#[derive(Clone, Copy, Debug)]
pub struct VectorId {
    pub(crate) index: usize,
    pub(crate) graph: u64,
}

/// What a step in a plan does to its node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Eval,
    Handle,
}
impl fmt::Display for Action {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Action::Eval => "eval",
            Action::Handle => "handle",
        })
    }
}

/// One declared dependency. Make it with [`value`] or [`state`].
#[derive(Clone, Debug)]
pub struct Read {
    node: String,
    state: Option<(TypeId, &'static str)>,
}

/// Read a node's evaluated value. The planner evaluates it first.
pub fn value(node: impl Into<String>) -> Read {
    Read {
        node: node.into(),
        state: None,
    }
}

/// Read a node's state directly, without an eval step.
pub fn state<T: 'static>(node: impl Into<String>) -> Read {
    Read {
        node: node.into(),
        state: Some((TypeId::of::<T>(), type_name::<T>())),
    }
}

/// Why a graph was rejected. Every variant is found before the first event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BuildError {
    DuplicateNode(String),
    DuplicateVector(String),
    DuplicateHandler {
        node: String,
        event: String,
    },
    /// One event name declared with two payload types.
    EventPayloadMismatch {
        event: String,
        first: &'static str,
        second: &'static str,
    },
    /// An event kind that came from a different graph.
    ForeignEvent {
        node: String,
    },
    UnknownRead {
        reader: String,
        missing: String,
    },
    /// A value read of a node that has no eval function.
    NoValue {
        reader: String,
        node: String,
    },
    WrongState {
        reader: String,
        node: String,
        expected: &'static str,
        found: &'static str,
    },
    WrongReadCount {
        node: String,
        action: &'static str,
        expected: usize,
        declared: usize,
    },
    /// Each name reads the next; the first is repeated at the end.
    Cycle(Vec<String>),
}
impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use BuildError::*;
        match self {
            DuplicateNode(n) => write!(f, "node `{n}` is defined twice"),
            DuplicateVector(n) => write!(f, "feature vector `{n}` is defined twice"),
            DuplicateHandler { node, event } => {
                write!(f, "node `{node}` has two handlers for `{event}`")
            }
            EventPayloadMismatch {
                event,
                first,
                second,
            } => {
                write!(
                    f,
                    "event `{event}` is declared with payloads {first} and {second}"
                )
            }
            ForeignEvent { node } => {
                write!(
                    f,
                    "node `{node}` subscribes to an event kind from another graph"
                )
            }
            UnknownRead { reader, missing } => {
                write!(f, "`{reader}` reads `{missing}`, which is not defined")
            }
            NoValue { reader, node } => {
                write!(
                    f,
                    "`{reader}` reads the value of `{node}`, which has no eval function"
                )
            }
            WrongState {
                reader,
                node,
                expected,
                found,
            } => {
                write!(
                    f,
                    "`{reader}` reads `{node}` as {expected}, but it is {found}"
                )
            }
            WrongReadCount {
                node,
                action,
                expected,
                declared,
            } => {
                write!(
                    f,
                    "{action} of `{node}` expects {expected} reads, {declared} declared"
                )
            }
            Cycle(path) => write!(f, "dependency cycle: {}", path.join(" -> ")),
        }
    }
}
impl std::error::Error for BuildError {}

struct Declared<F> {
    reads: Vec<Read>,
    expected: usize,
    run: F,
}

struct NodeSpec {
    name: String,
    state: Box<dyn Any>,
    type_id: TypeId,
    type_name: &'static str,
    eval: Option<Declared<EvalFn>>,
    handlers: Vec<(usize, Declared<HandleFn>)>,
    sink: bool,
}

struct EventSpec {
    name: String,
    payload: TypeId,
    payload_name: &'static str,
}

/// A graph under construction. Everything here happens at startup.
pub struct Graph {
    id: u64,
    nodes: Vec<NodeSpec>,
    events: Vec<EventSpec>,
    vectors: Vec<(String, Vec<String>)>,
    /// First mistake made while declaring; reported by `build`.
    problem: Option<BuildError>,
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

impl Graph {
    pub fn new() -> Self {
        Graph {
            id: NEXT_GRAPH.fetch_add(1, Ordering::Relaxed),
            nodes: vec![],
            events: vec![],
            vectors: vec![],
            problem: None,
        }
    }

    fn report(&mut self, error: BuildError) {
        self.problem.get_or_insert(error);
    }

    /// Declares an event kind, or finds it if the name is already declared.
    pub fn event<P: 'static>(&mut self, name: impl Into<String>) -> EventKind<P> {
        let name = name.into();
        let index = match self.events.iter().position(|e| e.name == name) {
            Some(index) => {
                let known = &self.events[index];
                if known.payload != TypeId::of::<P>() {
                    let first = known.payload_name;
                    let second = type_name::<P>();
                    self.report(BuildError::EventPayloadMismatch {
                        event: name,
                        first,
                        second,
                    });
                }
                index
            }
            None => {
                self.events.push(EventSpec {
                    name,
                    payload: TypeId::of::<P>(),
                    payload_name: type_name::<P>(),
                });
                self.events.len() - 1
            }
        };
        EventKind {
            index,
            graph: self.id,
            payload: PhantomData,
        }
    }

    pub fn event_name<P>(&self, kind: EventKind<P>) -> &str {
        assert_eq!(kind.graph, self.id, "event kind from another graph");
        &self.events[kind.index].name
    }

    /// Adds a node. Subscribe it with [`NodeBuilder::on`] and give it a value
    /// with [`NodeBuilder::eval`].
    pub fn node<N: 'static>(&mut self, name: impl Into<String>, node: N) -> NodeBuilder<'_, N> {
        let name = name.into();
        if self.has_node(&name) {
            self.report(BuildError::DuplicateNode(name.clone()));
        }
        self.nodes.push(NodeSpec {
            name,
            state: Box::new(node),
            type_id: TypeId::of::<N>(),
            type_name: type_name::<N>(),
            eval: None,
            handlers: vec![],
            sink: false,
        });
        NodeBuilder {
            graph: self,
            node: PhantomData,
        }
    }

    /// Lets composable feature functions reuse a node that already exists.
    pub fn has_node(&self, name: &str) -> bool {
        self.nodes.iter().any(|n| n.name == name)
    }

    /// Declares a set of values that a consumer can ask for in one request.
    pub fn vector<S: Into<String>>(
        &mut self,
        name: impl Into<String>,
        outputs: impl IntoIterator<Item = S>,
    ) -> VectorId {
        let name = name.into();
        if self.vectors.iter().any(|(n, _)| *n == name) {
            self.report(BuildError::DuplicateVector(name.clone()));
        }
        self.vectors
            .push((name, outputs.into_iter().map(Into::into).collect()));
        VectorId {
            index: self.vectors.len() - 1,
            graph: self.id,
        }
    }

    /// Validates the graph and compiles its plans.
    pub fn build(self) -> Result<Engine, BuildError> {
        self.compile(false)
    }

    /// A baseline, not a mode to use: after the handlers of each event, evaluate
    /// every value in the graph. Results match [`Graph::build`]; only the amount
    /// of work differs.
    pub fn build_evaluating_everything(self) -> Result<Engine, BuildError> {
        self.compile(true)
    }

    fn compile(self, everything: bool) -> Result<Engine, BuildError> {
        if let Some(problem) = self.problem {
            return Err(problem);
        }
        let index: HashMap<&str, usize> = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.name.as_str(), i))
            .collect();

        // Resolve names to node numbers, checking each declaration.
        let resolve = |reader: &str, read: &Read| -> Result<Slot, BuildError> {
            let &i = index
                .get(read.node.as_str())
                .ok_or_else(|| BuildError::UnknownRead {
                    reader: reader.into(),
                    missing: read.node.clone(),
                })?;
            let target = &self.nodes[i];
            match read.state {
                Some((id, expected)) if id != target.type_id => Err(BuildError::WrongState {
                    reader: reader.into(),
                    node: read.node.clone(),
                    expected,
                    found: target.type_name,
                }),
                Some(_) => Ok(Slot::State(i)),
                None if target.eval.is_none() => Err(BuildError::NoValue {
                    reader: reader.into(),
                    node: read.node.clone(),
                }),
                None => Ok(Slot::Value(i)),
            }
        };
        let resolve_all = |node: &str, action, reads: &[Read], expected: usize| {
            if reads.len() != expected {
                return Err(BuildError::WrongReadCount {
                    node: node.into(),
                    action,
                    expected,
                    declared: reads.len(),
                });
            }
            reads
                .iter()
                .map(|r| resolve(node, r))
                .collect::<Result<Vec<Slot>, _>>()
        };
        let mut evals: Vec<Option<(EvalFn, Vec<Slot>)>> = vec![];
        let mut handlers: Vec<Vec<(usize, HandleFn, Vec<Slot>)>> = vec![];
        for n in &self.nodes {
            evals.push(match &n.eval {
                Some(d) => Some((d.run, resolve_all(&n.name, "eval", &d.reads, d.expected)?)),
                None => None,
            });
            let mut resolved = vec![];
            for (event, d) in &n.handlers {
                let slots = resolve_all(&n.name, "handler", &d.reads, d.expected)?;
                resolved.push((*event, d.run, slots));
            }
            handlers.push(resolved);
        }
        let mut vectors = vec![];
        for (name, outputs) in &self.vectors {
            let slots: Vec<Slot> = outputs
                .iter()
                .map(|output| resolve(name, &value(output.as_str())))
                .collect::<Result<_, _>>()?;
            vectors.push((
                name.clone(),
                slots.iter().map(|s| s.node()).collect::<Vec<_>>(),
            ));
        }

        let depends: Vec<Vec<usize>> = (0..self.nodes.len())
            .map(|i| {
                let from_eval = evals[i].iter().flat_map(|(_, slots)| slots);
                let from_handlers = handlers[i].iter().flat_map(|(_, _, slots)| slots);
                from_eval.chain(from_handlers).map(|s| s.node()).collect()
            })
            .collect();
        let order = topological_order(&depends).map_err(|cycle| {
            BuildError::Cycle(cycle.iter().map(|&i| self.nodes[i].name.clone()).collect())
        })?;

        // Keep only what a feature vector or a sink can reach.
        let mut live = vec![everything; self.nodes.len()];
        let mut stack: Vec<usize> = vectors
            .iter()
            .flat_map(|(_, outputs)| outputs.clone())
            .collect();
        stack.extend((0..self.nodes.len()).filter(|&i| self.nodes[i].sink));
        while let Some(i) = stack.pop() {
            if !std::mem::replace(&mut live[i], true) {
                stack.extend(&depends[i]);
            }
        }

        // Nodes are stored in dependency order, so everything a node may read
        // sits below it. The executor relies on this to borrow safely.
        let mut rank = vec![0; order.len()];
        for (r, &i) in order.iter().enumerate() {
            rank[i] = r;
        }
        let place = |slots: &[Slot]| {
            slots
                .iter()
                .map(|s| s.map(|i| rank[i]))
                .collect::<Box<[_]>>()
        };

        // Walk nodes in dependency order. A node handles the event first and is
        // evaluated second, so every read sees the state after this event.
        let plan = |event: Option<usize>, outputs: &[usize]| -> Plan {
            let handler = |i: usize| {
                handlers[i]
                    .iter()
                    .find(|(e, _, _)| live[i] && Some(*e) == event)
            };
            let mut needed = vec![everything; order.len()];
            let mut stack = outputs.to_vec();
            for i in 0..order.len() {
                if let Some((_, _, slots)) = handler(i) {
                    stack.extend(slots.iter().filter_map(Slot::value));
                }
            }
            while let Some(i) = stack.pop() {
                if !std::mem::replace(&mut needed[i], true) {
                    let (_, slots) = evals[i].as_ref().expect("value reads were checked");
                    stack.extend(slots.iter().filter_map(Slot::value));
                }
            }
            let mut steps = vec![];
            for (node, &i) in order.iter().enumerate() {
                if let Some((_, run, slots)) = handler(i) {
                    steps.push(Step {
                        node,
                        run: Run::Handle(*run),
                        reads: place(slots),
                    });
                }
                if let (true, Some((run, slots))) = (needed[i], &evals[i]) {
                    steps.push(Step {
                        node,
                        run: Run::Eval(*run),
                        reads: place(slots),
                    });
                }
            }
            steps.into_boxed_slice()
        };
        let plans: Box<[Plan]> = (0..self.events.len()).map(|e| plan(Some(e), &[])).collect();
        let vectors: Box<[Vector]> = vectors
            .iter()
            .map(|(name, outputs)| Vector {
                name: name.clone(),
                plan: plan(None, outputs),
                slots: outputs.iter().map(|&i| rank[i]).collect(),
                out: vec![f64::NAN; outputs.len()].into(),
            })
            .collect();

        let pruned = order.iter().filter(|&&i| !live[i]);
        let pruned = pruned.map(|&i| self.nodes[i].name.clone()).collect();
        let mut specs: Vec<Option<NodeSpec>> = self.nodes.into_iter().map(Some).collect();
        let (names, nodes): (Vec<String>, Vec<Box<dyn Any>>) = order
            .iter()
            .map(|&i| specs[i].take().expect("each node is placed once"))
            .map(|spec| (spec.name, spec.state))
            .unzip();
        Ok(Engine {
            graph: self.id,
            values: vec![f64::NAN; nodes.len()].into(),
            names: names.into(),
            nodes: nodes.into(),
            events: self.events.into_iter().map(|e| e.name).collect(),
            plans,
            vectors,
            pruned,
        })
    }
}

/// Kahn's algorithm, taking the earliest-declared ready node each time so the
/// order depends only on how the graph was written. On failure returns a cycle.
fn topological_order(depends: &[Vec<usize>]) -> Result<Vec<usize>, Vec<usize>> {
    let mut readers = vec![vec![]; depends.len()];
    let mut waiting: Vec<usize> = depends.iter().map(Vec::len).collect();
    for (i, on) in depends.iter().enumerate() {
        for &d in on {
            readers[d].push(i);
        }
    }
    let mut ready: BinaryHeap<Reverse<usize>> = (0..depends.len())
        .filter(|&i| waiting[i] == 0)
        .map(Reverse)
        .collect();
    let mut order = Vec::with_capacity(depends.len());
    while let Some(Reverse(i)) = ready.pop() {
        order.push(i);
        for &r in &readers[i] {
            waiting[r] -= 1;
            if waiting[r] == 0 {
                ready.push(Reverse(r));
            }
        }
    }
    let Some(start) = waiting.iter().position(|&w| w > 0) else {
        return Ok(order);
    };
    // Every unplaced node reads another unplaced node, so this walk must repeat.
    let mut path = vec![start];
    loop {
        let last = path[path.len() - 1];
        let next = *depends[last]
            .iter()
            .find(|&&d| waiting[d] > 0)
            .expect("stuck node");
        path.push(next);
        if let Some(first) = path[..path.len() - 1].iter().position(|&i| i == next) {
            return Err(path.split_off(first));
        }
    }
}

/// Finishes declaring the node just added by [`Graph::node`].
pub struct NodeBuilder<'g, N> {
    graph: &'g mut Graph,
    node: PhantomData<N>,
}

impl<N: 'static> NodeBuilder<'_, N> {
    fn spec(&mut self) -> &mut NodeSpec {
        self.graph.nodes.last_mut().expect("Graph::node pushed it")
    }

    /// Subscribes to an event kind, naming what the handler reads.
    pub fn on<P: 'static>(
        mut self,
        kind: EventKind<P>,
        reads: impl IntoIterator<Item = Read>,
    ) -> Self
    where
        N: Handle<P>,
    {
        fn run<P: 'static, N: Handle<P>>(node: &mut dyn Any, event: &dyn Any, inputs: Inputs<'_>) {
            let node = node
                .downcast_mut::<N>()
                .expect("node type is fixed at build");
            let event = event
                .downcast_ref::<P>()
                .expect("payload type is fixed by EventKind");
            node.handle(event, inputs);
        }
        let name = self.spec().name.clone();
        if kind.graph != self.graph.id {
            self.graph.report(BuildError::ForeignEvent { node: name });
            return self;
        }
        if self
            .spec()
            .handlers
            .iter()
            .any(|(event, _)| *event == kind.index)
        {
            let event = self.graph.events[kind.index].name.clone();
            self.graph
                .report(BuildError::DuplicateHandler { node: name, event });
            return self;
        }
        let spec = self.spec();
        let node = spec.state.downcast_ref::<N>().expect("just added");
        let expected = Handle::<P>::reads(node);
        let reads = reads.into_iter().collect();
        spec.handlers.push((
            kind.index,
            Declared {
                reads,
                expected,
                run: run::<P, N>,
            },
        ));
        self
    }

    /// Gives the node a value, naming what the eval function reads.
    pub fn eval(mut self, reads: impl IntoIterator<Item = Read>) -> Self
    where
        N: Eval,
    {
        fn run<N: Eval>(node: &dyn Any, inputs: Inputs<'_>) -> f64 {
            node.downcast_ref::<N>()
                .expect("node type is fixed at build")
                .eval(inputs)
        }
        let spec = self.spec();
        let expected = spec.state.downcast_ref::<N>().expect("just added").reads();
        spec.eval = Some(Declared {
            reads: reads.into_iter().collect(),
            expected,
            run: run::<N>,
        });
        self
    }

    /// Keeps the node even if no feature vector reads it, because its handler is
    /// the point: trading logic, for example.
    pub fn sink(mut self) -> Self {
        self.spec().sink = true;
        self
    }
}
