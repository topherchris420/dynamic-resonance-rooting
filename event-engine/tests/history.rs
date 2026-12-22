//! Repeated events, event order, wraparound and stale inputs.

use event_plan::market::{
    book, fresh_only, mid, trade_price, Book, BookUpdate, Clock, Side, Trade,
};
use event_plan::naive::RecomputeEverything;
use event_plan::nodes::{diff, mean_over_last, RollingMean};
use event_plan::replay::Rng;
use event_plan::VectorId;
use event_plan::{state, value, Action, Engine, Eval, EventKind, Graph, Handle, Inputs, Ring};

struct Model {
    engine: Engine,
    updates: EventKind<BookUpdate>,
    trades: EventKind<Trade>,
    clock: EventKind<Clock>,
    vector: VectorId,
}
fn quote(ts: u64, side: Side, price: i64, quantity: u64) -> BookUpdate {
    BookUpdate {
        ts,
        side,
        price,
        quantity,
    }
}
impl Model {
    /// "Trade price minus mid, averaged over the last n trades" for each n.
    fn new(lengths: &[usize], max_age_ns: Option<u64>) -> Self {
        let mut g = Graph::new();
        let updates = g.event::<BookUpdate>("book update");
        let trades = g.event::<Trade>("trade");
        let clock = g.event::<Clock>("clock");
        let book = book(&mut g, updates, 0, 256);
        let mut mid = mid(&mut g, &book);
        if let Some(age) = max_age_ns {
            mid = fresh_only(&mut g, updates, trades, clock, age, &mid);
        }
        let price = trade_price(&mut g, trades);
        let input = diff(&mut g, &price, &mid);
        let means: Vec<String> = lengths
            .iter()
            .map(|&n| mean_over_last(&mut g, trades, n, &input))
            .collect();
        let vector = g.vector("model", means);
        Model {
            engine: g.build().unwrap(),
            updates,
            trades,
            clock,
            vector,
        }
    }
    fn quote(&mut self, ts: u64, bid: i64, ask: i64) {
        self.engine
            .dispatch(self.updates, &quote(ts, Side::Bid, bid, 5));
        self.engine
            .dispatch(self.updates, &quote(ts, Side::Ask, ask, 5));
    }
    fn trade(&mut self, ts: u64, price: i64) {
        self.engine.dispatch(
            self.trades,
            &Trade {
                ts,
                price,
                quantity: 1,
            },
        );
    }
    fn first(&mut self) -> f64 {
        self.engine.request(self.vector)[0]
    }
}

#[test]
fn identical_trades_each_enter_the_history() {
    let mut m = Model::new(&[10], None);
    m.quote(0, 99, 101);
    for price in [100, 100, 101] {
        m.trade(1, price);
    }
    // 0, 0 and 1. Losing the repeat would give 1/2; keeping only the last, 1.
    assert_eq!(m.first(), 1.0 / 3.0);

    // A long run of identical trades must push older history out.
    m.trade(2, 120);
    for _ in 0..10 {
        m.trade(3, 100);
    }
    assert_eq!(m.first(), 0.0);
}

/// A minimal current-value variable with the two optimizations the article
/// describes for Incremental: equal writes are cut off, and writes between
/// stabilizations are coalesced. It is a model of those rules, not Incremental.
#[test]
fn cutoffs_and_coalescing_lose_the_history_that_handlers_keep() {
    fn buffered(trades: &[i64], stabilize_every: usize) -> Vec<i64> {
        let (mut seen, mut buffer) = (None, vec![]);
        for (i, &price) in trades.iter().enumerate() {
            // Writes that are not followed by a stabilization are overwritten.
            if (i + 1) % stabilize_every == 0 && seen != Some(price) {
                seen = Some(price);
                buffer.push(price);
            }
        }
        buffer
    }
    let trades = [100, 100, 101];
    assert_eq!(buffered(&trades, 1), [100, 101], "cutoff drops the repeat");
    assert_eq!(
        buffered(&trades, 3),
        [101],
        "coalescing keeps only the last"
    );

    let mut m = Model::new(&[10], None);
    m.quote(0, 0, 0);
    trades.iter().for_each(|&price| m.trade(1, price));
    assert_eq!(m.first(), 301.0 / 3.0, "a handler sees all three");
}

#[test]
fn the_mid_is_the_one_at_each_trade() {
    let mut m = Model::new(&[10], None);
    m.quote(0, 99, 101);
    m.trade(1, 101); // mid 100: +1
    m.engine.dispatch(m.updates, &quote(2, Side::Bid, 100, 5)); // mid 100.5
    m.trade(3, 101); // +0.5
    assert_eq!(m.first(), 0.75);

    // Same events, with the quote arriving after both trades: a different answer.
    let mut m = Model::new(&[10], None);
    m.quote(0, 99, 101);
    m.trade(1, 101);
    m.trade(3, 101);
    m.engine.dispatch(m.updates, &quote(2, Side::Bid, 100, 5));
    assert_eq!(m.first(), 1.0);
}

#[test]
fn a_reader_never_sees_a_value_left_over_from_an_earlier_event() {
    let mut m = Model::new(&[1], None);
    m.quote(0, 99, 101);
    m.trade(1, 100);
    assert_eq!(m.first(), 0.0);
    // The mid moves to 105 on book updates, whose plan does not evaluate it.
    // Its last computed value is still 100, and the next trade must not use it.
    for (side, price, quantity) in [
        (Side::Bid, 99, 0),
        (Side::Ask, 101, 0),
        (Side::Bid, 104, 5),
        (Side::Ask, 106, 5),
    ] {
        m.engine
            .dispatch(m.updates, &quote(2, side, price, quantity));
    }
    assert!(m
        .engine
        .plan(m.updates)
        .iter()
        .all(|(_, action)| *action == Action::Handle));
    m.trade(3, 105);
    assert_eq!(m.first(), 0.0);
}

#[test]
fn an_unavailable_input_does_not_poison_later_values() {
    let mut m = Model::new(&[2], None);
    m.trade(0, 100); // no book yet, so no mid
    assert!(m.first().is_nan());
    m.quote(1, 99, 101);
    m.trade(2, 102);
    m.engine.dispatch(m.updates, &quote(3, Side::Ask, 101, 0)); // the ask side empties
    m.trade(4, 500);
    assert_eq!(m.first(), 2.0);
    m.engine.dispatch(m.updates, &quote(5, Side::Ask, 101, 5));
    m.trade(6, 100);
    assert_eq!(m.first(), 1.0);
}

#[test]
fn a_quiet_feed_makes_its_values_unavailable() {
    let mut m = Model::new(&[4], Some(100));
    m.quote(1_000, 99, 101);
    m.trade(1_100, 103); // exactly 100 ns old: still fresh
    m.trade(1_101, 110); // too old: not recorded
    assert_eq!(m.first(), 3.0);
    m.engine.dispatch(m.clock, &Clock { ts: 5_000 });
    m.engine
        .dispatch(m.updates, &quote(5_001, Side::Bid, 99, 6)); // the feed is back
    m.trade(5_002, 101);
    assert_eq!(m.first(), 2.0);
}

#[test]
fn ring_overwrites_the_oldest_and_keeps_order() {
    for capacity in 1..6 {
        let mut ring = Ring::new(capacity);
        for i in 0..23 {
            let evicted = ring.push(i as f64);
            assert_eq!(evicted, (i >= capacity).then(|| (i - capacity) as f64));
            let kept: Vec<f64> = ((i + 1).saturating_sub(capacity)..=i)
                .map(|v| v as f64)
                .collect();
            assert_eq!(ring.iter().collect::<Vec<_>>(), kept);
            assert_eq!(ring.at_start(), (i + 1) % capacity == 0);
        }
        ring.clear();
        assert!(ring.is_empty());
        ring.push(1.0);
        assert_eq!(ring.iter().collect::<Vec<_>>(), [1.0]);
    }
}

#[test]
fn a_running_sum_does_not_drift() {
    // Values of very different size are the worst case for add-and-subtract.
    let mut mean = RollingMean::new(7);
    let mut naive_sum = 0.0;
    let mut rng = Rng::new(3);
    let mut last = vec![];
    for i in 0..1_000_000u64 {
        let x = rng.below(1000) as f64 / 7.0 * if i % 1000 < 3 { 1e9 } else { 1.0 };
        naive_sum += x;
        last.push(x);
        if last.len() > 7 {
            naive_sum -= last.remove(0);
        }
        mean.push(x);
    }
    let exact = last.iter().sum::<f64>() / 7.0;
    assert!(
        (mean.mean() - exact).abs() < 1e-6,
        "{} vs {exact}",
        mean.mean()
    );
    // The same sum without the per-lap recount is visibly wrong by now.
    assert!((naive_sum / 7.0 - exact).abs() > 1e-6);
}

#[test]
fn engine_matches_a_full_recompute_on_random_streams() {
    let lengths = [1, 2, 3, 10, 64];
    for seed in 0..40 {
        let mut rng = Rng::new(seed);
        let mut m = Model::new(&lengths, None);
        let mut naive = RecomputeEverything::new(Book::new(0, 256), &lengths);
        for ts in 0..2_000 {
            if rng.below(3) > 0 {
                let side = if rng.below(2) == 0 {
                    Side::Bid
                } else {
                    Side::Ask
                };
                let price = 100 + rng.below(12) as i64 + 6 * i64::from(side == Side::Ask);
                let update = quote(ts, side, price, rng.below(3));
                m.engine.dispatch(m.updates, &update);
                naive.on_book_update(&update);
            } else {
                let trade = Trade {
                    ts,
                    price: 105 + rng.below(3) as i64,
                    quantity: 1,
                };
                m.engine.dispatch(m.trades, &trade);
                naive.on_trade(&trade);
            }
            let (got, want) = (m.engine.request(m.vector), &naive.features);
            for (g, w) in got.iter().zip(want.iter()) {
                assert!(
                    (g - w).abs() < 1e-9 || (g.is_nan() && w.is_nan()),
                    "seed {seed}: {g} {w}"
                );
            }
        }
    }
}

#[test]
fn book_best_prices_match_a_full_scan() {
    let mut rng = Rng::new(11);
    let mut book = Book::new(-8, 16);
    let mut levels = [[0u64; 16]; 2];
    for _ in 0..20_000 {
        let i = rng.below(16) as usize;
        let side = rng.below(2) as usize;
        let quantity = rng.below(3);
        levels[side][i] = quantity;
        let sides = [Side::Bid, Side::Ask];
        book.apply(&quote(0, sides[side], i as i64 - 8, quantity));
        let level = |i: usize, side: usize| (i as i64 - 8, levels[side][i]);
        assert_eq!(
            book.bid(),
            levels[0].iter().rposition(|&q| q > 0).map(|i| level(i, 0))
        );
        assert_eq!(
            book.ask(),
            levels[1].iter().position(|&q| q > 0).map(|i| level(i, 1))
        );
    }
    assert_eq!(book.out_of_range(), 0);
    book.apply(&quote(0, Side::Bid, 8, 1));
    book.apply(&quote(0, Side::Bid, -9, 1));
    assert_eq!(book.out_of_range(), 2);
}

/// A new kind of event, defined entirely outside the crate. Existing nodes and
/// the plans for existing events are untouched.
#[test]
fn a_new_event_needs_no_change_to_the_engine() {
    struct FairValue(f64); // say, a message from another process
    struct Fair(f64);
    impl Handle<FairValue> for Fair {
        fn handle(&mut self, message: &FairValue, _: Inputs<'_>) {
            self.0 = message.0;
        }
    }
    impl Eval for Fair {
        fn eval(&self, _: Inputs<'_>) -> f64 {
            self.0
        }
    }
    /// The trade logic is one more node that declares what it reads.
    struct Trader(Vec<(f64, f64)>);
    impl Handle<Trade> for Trader {
        fn reads(&self) -> usize {
            2
        }
        fn handle(&mut self, _: &Trade, i: Inputs<'_>) {
            self.0.push((i.value(0), i.value(1)));
        }
    }
    let build = |extended: bool| {
        let mut g = Graph::new();
        let updates = g.event::<BookUpdate>("book update");
        let trades = g.event::<Trade>("trade");
        g.node("book", Book::new(0, 256)).on(updates, []);
        g.node("mid", event_plan::market::Mid)
            .eval([state::<Book>("book")]);
        g.node("mean", RollingMean::new(3))
            .on(trades, [value("mid")])
            .eval([]);
        g.vector("model", ["mean"]);
        let messages = extended.then(|| {
            let messages = g.event::<FairValue>("fair value message");
            g.node("fair", Fair(f64::NAN)).on(messages, []).eval([]);
            g.node("trader", Trader(vec![]))
                .on(trades, [value("fair"), value("mean")])
                .sink();
            messages
        });
        (g.build().unwrap(), updates, trades, messages)
    };
    let (plain, updates, _, _) = build(false);
    let before: Vec<String> = plain
        .plan(updates)
        .iter()
        .map(|s| s.0.to_string())
        .collect();
    let (mut engine, updates, trades, messages) = build(true);
    let after: Vec<&str> = engine.plan(updates).iter().map(|s| s.0).collect();
    assert_eq!(after, before);

    use Action::{Eval as E, Handle as H};
    let expected = [
        ("mid", E),
        ("mean", H),
        ("mean", E),
        ("fair", E),
        ("trader", H),
    ];
    assert_eq!(engine.plan(trades), expected);
    engine.dispatch(updates, &quote(0, Side::Bid, 10, 1));
    engine.dispatch(updates, &quote(0, Side::Ask, 12, 1));
    engine.dispatch(messages.unwrap(), &FairValue(11.5));
    engine.dispatch(
        trades,
        &Trade {
            ts: 1,
            price: 11,
            quantity: 1,
        },
    );
    assert_eq!(engine.node::<Trader>("trader").unwrap().0, [(11.5, 11.0)]);
}

#[test]
fn unused_nodes_cost_nothing() {
    let mut g = Graph::new();
    let updates = g.event::<BookUpdate>("book update");
    let trades = g.event::<Trade>("trade");
    let book = book(&mut g, updates, 0, 16);
    let mid = mid(&mut g, &book);
    mean_over_last(&mut g, trades, 10, &mid);
    let v = g.vector("model", [&mid]);
    let engine = g.build().unwrap();
    assert_eq!(engine.plan(trades), []);
    assert_eq!(engine.pruned().len(), 1);
    assert_eq!(engine.request_plan(v), [(mid.as_str(), Action::Eval)]);
}
