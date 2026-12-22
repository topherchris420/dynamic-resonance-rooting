//! Mistakes in a graph are reported by `build`, before any event arrives.

use event_plan::market::{Book, BookUpdate, Mid, Trade};
use event_plan::nodes::{Diff, RollingMean};
use event_plan::replay::Rng;
use event_plan::{state, value, Action, BuildError, Eval, Graph, Handle, Inputs};

/// Reads any number of values and adds them.
struct Sum(usize);
impl Eval for Sum {
    fn reads(&self) -> usize {
        self.0
    }
    fn eval(&self, i: Inputs<'_>) -> f64 {
        (0..i.len()).map(|k| i.value(k)).sum()
    }
}
/// Handles a `u64` event and remembers what it read.
struct Sink(usize, f64);
impl Handle<u64> for Sink {
    fn reads(&self) -> usize {
        self.0
    }
    fn handle(&mut self, _: &u64, i: Inputs<'_>) {
        self.1 = (0..i.len()).map(|k| i.value(k)).sum();
    }
}
impl Eval for Sink {
    fn eval(&self, _: Inputs<'_>) -> f64 {
        self.1
    }
}

fn error(declare: impl FnOnce(&mut Graph)) -> BuildError {
    let mut g = Graph::new();
    declare(&mut g);
    g.build().expect_err("the graph should be rejected")
}

#[test]
fn cycles_are_rejected_and_named() {
    let e = error(|g| {
        g.node("root", Sum(0)).eval([]);
        g.node("a", Sum(2)).eval([value("root"), value("b")]);
        g.node("b", Sum(1)).eval([value("c")]);
        g.node("c", Sum(1)).eval([value("a")]);
        g.vector("v", ["a"]);
    });
    assert_eq!(
        e,
        BuildError::Cycle(["a", "b", "c", "a"].map(String::from).to_vec())
    );
    assert_eq!(e.to_string(), "dependency cycle: a -> b -> c -> a");

    let itself = error(|g| {
        g.node("a", Sum(1)).eval([value("a")]);
    });
    assert_eq!(itself, BuildError::Cycle(vec!["a".into(), "a".into()]));

    // Through a handler as well as an eval, and even if nothing uses the nodes.
    let mixed = error(|g| {
        let tick = g.event::<u64>("tick");
        g.node("h", Sink(1, 0.0)).on(tick, [value("e")]).eval([]);
        g.node("e", Sum(1)).eval([value("h")]);
    });
    assert_eq!(
        mixed,
        BuildError::Cycle(vec!["h".into(), "e".into(), "h".into()])
    );
}

#[test]
fn a_shared_dependency_is_not_a_cycle() {
    let mut g = Graph::new();
    g.node("top", Sum(2)).eval([value("left"), value("right")]);
    g.node("left", Sum(1)).eval([value("base")]);
    g.node("right", Sum(1)).eval([value("base")]);
    g.node("base", Sum(0)).eval([]);
    let v = g.vector("v", ["top", "base"]);
    let engine = g.build().unwrap();
    // The shared node is evaluated once, before both of its readers.
    let plan = ["base", "left", "right", "top"].map(|n| (n, Action::Eval));
    assert_eq!(engine.request_plan(v), plan);
}

#[test]
fn every_other_mistake_is_named_too() {
    use BuildError::*;
    let unknown = error(|g| {
        g.node("a", Sum(1)).eval([value("nope")]);
    });
    assert_eq!(
        unknown,
        UnknownRead {
            reader: "a".into(),
            missing: "nope".into()
        }
    );

    let unknown_output = error(|g| {
        g.vector("v", ["nope"]);
    });
    assert_eq!(
        unknown_output,
        UnknownRead {
            reader: "v".into(),
            missing: "nope".into()
        }
    );

    let twice = error(|g| {
        g.node("a", Sum(0)).eval([]);
        g.node("a", Sum(0)).eval([]);
    });
    assert_eq!(twice, DuplicateNode("a".into()));

    let vectors = error(|g| {
        g.vector("v", [""; 0]);
        g.vector("v", [""; 0]);
    });
    assert_eq!(vectors, DuplicateVector("v".into()));

    let handlers = error(|g| {
        let tick = g.event::<u64>("tick");
        g.node("a", Sink(0, 0.0)).on(tick, []).on(tick, []);
    });
    assert_eq!(
        handlers,
        DuplicateHandler {
            node: "a".into(),
            event: "tick".into()
        }
    );

    let no_value = error(|g| {
        let updates = g.event::<BookUpdate>("book");
        g.node("book", Book::new(0, 8)).on(updates, []);
        g.node("d", Sum(1)).eval([value("book")]);
    });
    assert_eq!(
        no_value,
        NoValue {
            reader: "d".into(),
            node: "book".into()
        }
    );

    let wrong_state = error(|g| {
        g.node("notbook", Sum(0)).eval([]);
        g.node("mid", Mid).eval([state::<Book>("notbook")]);
    });
    assert!(matches!(wrong_state, WrongState { ref node, .. } if node == "notbook"));

    let count = error(|g| {
        g.node("a", Sum(0)).eval([]);
        g.node("d", Diff).eval([value("a")]);
    });
    let expected = WrongReadCount {
        node: "d".into(),
        action: "eval",
        expected: 2,
        declared: 1,
    };
    assert_eq!(count, expected);

    let count = error(|g| {
        let tick = g.event::<u64>("tick");
        g.node("m", RollingMean::new(3)).on(tick, []);
    });
    assert!(matches!(
        count,
        WrongReadCount {
            action: "handler",
            expected: 1,
            declared: 0,
            ..
        }
    ));

    let payload = error(|g| {
        g.event::<u64>("tick");
        g.event::<Trade>("tick");
    });
    assert!(matches!(payload, EventPayloadMismatch { ref event, .. } if event == "tick"));

    let foreign = error(|g| {
        let other = Graph::new().event::<u64>("tick");
        g.node("a", Sink(0, 0.0)).on(other, []);
    });
    assert_eq!(foreign, ForeignEvent { node: "a".into() });
}

#[test]
fn declaring_an_event_again_finds_the_same_kind() {
    let mut g = Graph::new();
    let first = g.event::<u64>("tick");
    let again = g.event::<u64>("tick");
    g.node("a", Sink(0, 0.0)).on(first, []).sink();
    let engine = g.build().unwrap();
    assert_eq!(engine.plan(again), [("a", Action::Handle)]);
}

#[test]
#[should_panic(expected = "declared with state(), not value()")]
fn a_state_read_cannot_be_used_as_a_value() {
    // Its slot was never evaluated, so using it would be a silent stale read.
    struct Wrong;
    impl Eval for Wrong {
        fn reads(&self) -> usize {
            1
        }
        fn eval(&self, i: Inputs<'_>) -> f64 {
            i.value(0)
        }
    }
    let mut g = Graph::new();
    g.node("a", Sum(0)).eval([]);
    g.node("w", Wrong).eval([state::<Sum>("a")]);
    let v = g.vector("v", ["w"]);
    g.build().unwrap().request(v);
}

/// Checks the planner's rules on graphs nobody chose.
#[test]
fn random_plans_are_ordered_minimal_and_free_of_repeats() {
    let mut rng = Rng::new(7);
    for _ in 0..300 {
        let n = 2 + rng.below(12) as usize;
        // Declare in a shuffled order; reads always go to a lower number.
        let mut declared: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            declared.swap(i, rng.below(i as u64 + 1) as usize);
        }
        let reads: Vec<Vec<usize>> = (0..n)
            .map(|i| (0..i).filter(|_| rng.below(3) == 0).collect())
            .collect();
        // Odd nodes read in their handler, even nodes in their eval.
        let handles = |i: usize| i % 2 == 1;
        let name = |i: usize| format!("n{i}");

        let mut g = Graph::new();
        let tick = g.event::<u64>("tick");
        for &i in &declared {
            let on = || reads[i].iter().map(|&r| value(name(r)));
            if handles(i) {
                g.node(name(i), Sink(reads[i].len(), 0.0))
                    .on(tick, on())
                    .eval([]);
            } else {
                g.node(name(i), Sum(reads[i].len())).eval(on());
            }
        }
        let output = rng.below(n as u64) as usize;
        let v = g.vector("v", [name(output)]);
        let engine = g.build().unwrap();

        let number = |node: &str| node[1..].parse::<usize>().unwrap();
        let plan = |steps: Vec<(&str, Action)>| -> Vec<(usize, Action)> {
            steps
                .into_iter()
                .map(|(node, action)| (number(node), action))
                .collect()
        };
        let event = plan(engine.plan(tick));
        let request = plan(engine.request_plan(v));
        for steps in [&event, &request] {
            for (at, step) in steps.iter().enumerate() {
                let (node, action) = *step;
                assert!(!steps[..at].contains(step), "repeated step");
                let reads_now = handles(node) == (action == Action::Handle);
                for &r in reads[node].iter().filter(|_| reads_now) {
                    assert!(steps[..at].contains(&(r, Action::Eval)), "read before eval");
                }
                if action == Action::Eval {
                    let used = |&(m, a): &(usize, Action)| {
                        handles(m) == (a == Action::Handle) && reads[m].contains(&node)
                    };
                    let asked_for = std::ptr::eq(steps, &request) && node == output;
                    assert!(
                        asked_for || steps[at + 1..].iter().any(used),
                        "unneeded eval"
                    );
                    let handled = !steps[at..].contains(&(node, Action::Handle));
                    assert!(handled, "evaluated before handling the event");
                }
            }
        }
        assert!(
            request.iter().all(|&(_, a)| a == Action::Eval),
            "a request changed state"
        );

        // Exactly the handlers the output depends on, directly or not.
        let mut live = vec![output];
        let mut at = 0;
        while at < live.len() {
            let new: Vec<usize> = reads[live[at]]
                .iter()
                .copied()
                .filter(|r| !live.contains(r))
                .collect();
            live.extend(new);
            at += 1;
        }
        let mut expected: Vec<usize> = live.iter().copied().filter(|&i| handles(i)).collect();
        let mut handled: Vec<usize> = event
            .iter()
            .filter(|s| s.1 == Action::Handle)
            .map(|s| s.0)
            .collect();
        expected.sort();
        handled.sort();
        assert_eq!(handled, expected);
        assert_eq!(engine.pruned().len(), n - live.len());
    }
}
