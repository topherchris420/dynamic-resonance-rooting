//! The plan published in the article, and the order of work inside it.
//!
//! These tests treat the engine as an outside user would: nodes are defined
//! here, not in the crate.

use std::cell::RefCell;
use std::rc::Rc;

use event_plan::{state, value, Action, Eval, Graph, Handle, Inputs};

type Log = Rc<RefCell<Vec<String>>>;

struct BookUpdate {
    bid: f64,
    ask: f64,
}
struct Trade {
    price: f64,
}

struct Book {
    bid: f64,
    ask: f64,
    log: Log,
}
impl Handle<BookUpdate> for Book {
    fn handle(&mut self, event: &BookUpdate, _: Inputs<'_>) {
        self.bid = event.bid;
        self.ask = event.ask;
        self.log.borrow_mut().push("book handle".into());
    }
}

struct Mid(Log);
impl Eval for Mid {
    fn reads(&self) -> usize {
        1
    }
    fn eval(&self, inputs: Inputs<'_>) -> f64 {
        let book = inputs.state::<Book>(0);
        let mid = (book.bid + book.ask) / 2.0;
        self.0.borrow_mut().push(format!("mid eval {mid}"));
        mid
    }
}

/// Keeps every difference it is given, so the test can see exactly what arrived.
struct TradeVsMid {
    diffs: Vec<f64>,
    log: Log,
}
impl Handle<Trade> for TradeVsMid {
    fn reads(&self) -> usize {
        1
    }
    fn handle(&mut self, trade: &Trade, inputs: Inputs<'_>) {
        let diff = trade.price - inputs.value(0);
        self.diffs.push(diff);
        self.log
            .borrow_mut()
            .push(format!("recent_trade_vs_mid handle {diff}"));
    }
}
impl Eval for TradeVsMid {
    fn eval(&self, _: Inputs<'_>) -> f64 {
        self.log
            .borrow_mut()
            .push("recent_trade_vs_mid eval".into());
        self.diffs.iter().sum::<f64>() / self.diffs.len() as f64
    }
}

#[test]
fn plan_matches_the_published_example() {
    let log = Log::default();
    let mut g = Graph::new();
    let book_update = g.event::<BookUpdate>("an order book update");
    let trade = g.event::<Trade>("a trade");
    g.node(
        "book",
        Book {
            bid: 0.0,
            ask: 0.0,
            log: log.clone(),
        },
    )
    .on(book_update, []);
    g.node("mid", Mid(log.clone()))
        .eval([state::<Book>("book")]);
    g.node(
        "recent_trade_vs_mid",
        TradeVsMid {
            diffs: vec![],
            log: log.clone(),
        },
    )
    .on(trade, [value("mid")])
    .eval([]);
    let model = g.vector("model", ["recent_trade_vs_mid"]);
    let mut engine = g.build().unwrap();

    use Action::{Eval as E, Handle as H};
    assert_eq!(engine.plan(book_update), [("book", H)]);
    assert_eq!(engine.plan(trade), [("mid", E), ("recent_trade_vs_mid", H)]);
    assert_eq!(engine.request_plan(model), [("recent_trade_vs_mid", E)]);

    // The same thing, watched while it runs.
    engine.dispatch(
        book_update,
        &BookUpdate {
            bid: 100.0,
            ask: 102.0,
        },
    );
    engine.dispatch(trade, &Trade { price: 100.0 });
    engine.dispatch(trade, &Trade { price: 100.0 });
    engine.dispatch(
        book_update,
        &BookUpdate {
            bid: 99.0,
            ask: 101.0,
        },
    );
    engine.dispatch(trade, &Trade { price: 101.0 });
    assert_eq!(engine.request(model), [-1.0 / 3.0]);
    assert_eq!(
        *log.borrow(),
        [
            "book handle",
            "mid eval 101",
            "recent_trade_vs_mid handle -1",
            // An identical trade is a second event: the mid is recomputed and
            // the difference is pushed again.
            "mid eval 101",
            "recent_trade_vs_mid handle -1",
            "book handle",
            "mid eval 100",
            "recent_trade_vs_mid handle 1",
            "recent_trade_vs_mid eval",
        ]
    );
}

#[test]
fn a_node_handles_the_event_before_it_is_evaluated_for_a_reader() {
    // `last` handles the trade and is also read by `watcher` on the same trade,
    // so the reader must see this trade's price, not the previous one.
    struct Last(f64);
    impl Handle<Trade> for Last {
        fn handle(&mut self, t: &Trade, _: Inputs<'_>) {
            self.0 = t.price;
        }
    }
    impl Eval for Last {
        fn eval(&self, _: Inputs<'_>) -> f64 {
            self.0
        }
    }
    struct Watcher(Rc<RefCell<Vec<f64>>>);
    impl Handle<Trade> for Watcher {
        fn reads(&self) -> usize {
            1
        }
        fn handle(&mut self, _: &Trade, i: Inputs<'_>) {
            self.0.borrow_mut().push(i.value(0));
        }
    }
    let seen = Rc::new(RefCell::new(vec![]));
    let mut g = Graph::new();
    let trade = g.event::<Trade>("trade");
    // Registered reader first: registration order must not matter.
    g.node("watcher", Watcher(seen.clone()))
        .on(trade, [value("last")])
        .sink();
    g.node("last", Last(f64::NAN)).on(trade, []).eval([]);
    let mut engine = g.build().unwrap();
    assert_eq!(
        engine.plan(trade),
        [
            ("last", Action::Handle),
            ("last", Action::Eval),
            ("watcher", Action::Handle)
        ]
    );
    for price in [100.0, 100.0, 101.0] {
        engine.dispatch(trade, &Trade { price });
    }
    assert_eq!(*seen.borrow(), [100.0, 100.0, 101.0]);
}
