//! Planned engine against recomputing everything. Prints Markdown tables.
//!
//!     taskset -c 2 cargo bench
//!
//! Every engine sees the same events and must give the same answers; the run
//! stops if they differ. Rounds are interleaved so slow drift in the machine
//! hits every engine, and each number is the median over rounds.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use event_plan::lead_lag::LeadLag;
use event_plan::market::{book, mid, trade_price, Book, BookUpdate, Side, Trade};
use event_plan::naive::RecomputeEverything;
use event_plan::nodes::{diff, RollingMean};
use event_plan::replay::Rng;
use event_plan::{value, Engine, EventKind, Graph, VectorId};

static CALLS: AtomicU64 = AtomicU64::new(0);
struct Counting;
// SAFETY: every call is passed unchanged to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        CALLS.fetch_add(1, Relaxed);
        System.dealloc(at, layout)
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;

const ROUNDS: usize = 7;
const COUNTS: [usize; 4] = [1, 10, 100, 1000];
const LEVELS: usize = 512;

#[derive(Clone, Copy)]
enum Event {
    Book(BookUpdate),
    Trade(Trade),
    Request,
}

/// 80% book updates, 15% trades (half at an unchanged price), 5% requests.
fn events(n: usize) -> Vec<Event> {
    let mut rng = Rng::new(42);
    let mut price = 256;
    (0..n)
        .map(|i| match rng.below(20) {
            0..=15 => {
                let side = if rng.below(2) == 0 {
                    Side::Bid
                } else {
                    Side::Ask
                };
                let away = 1 + rng.below(12) as i64;
                Event::Book(BookUpdate {
                    ts: i as u64,
                    side,
                    price: if side == Side::Bid {
                        256 - away
                    } else {
                        256 + away
                    },
                    quantity: rng.below(4),
                })
            }
            16..=18 => {
                if rng.below(2) == 0 {
                    price = 254 + rng.below(5) as i64;
                }
                Event::Trade(Trade {
                    ts: i as u64,
                    price,
                    quantity: 1,
                })
            }
            _ => Event::Request,
        })
        .collect()
}

fn lengths(features: usize) -> Vec<usize> {
    (0..features).map(|i| [10, 20, 50, 100][i % 4]).collect()
}

trait Contender {
    fn feed(&mut self, event: &Event);
    fn answers(&mut self) -> Vec<f64>;
}

struct Planned {
    engine: Engine,
    updates: EventKind<BookUpdate>,
    trades: EventKind<Trade>,
    vector: VectorId,
}
impl Planned {
    fn new(features: usize, evaluate_everything: bool) -> Self {
        let mut g = Graph::new();
        let updates = g.event::<BookUpdate>("book update");
        let trades = g.event::<Trade>("trade");
        let book = book(&mut g, updates, 0, LEVELS);
        let mid = mid(&mut g, &book);
        let price = trade_price(&mut g, trades);
        let input = diff(&mut g, &price, &mid);
        let names: Vec<String> = (0..features).map(|i| format!("feature {i}")).collect();
        for (name, n) in names.iter().zip(lengths(features)) {
            g.node(name, RollingMean::new(n))
                .on(trades, [value(&input)])
                .eval([]);
        }
        let vector = g.vector("model", names);
        let built = if evaluate_everything {
            g.build_evaluating_everything()
        } else {
            g.build()
        };
        Planned {
            engine: built.unwrap(),
            updates,
            trades,
            vector,
        }
    }
}
impl Contender for Planned {
    #[inline]
    fn feed(&mut self, event: &Event) {
        match event {
            Event::Book(e) => self.engine.dispatch(self.updates, e),
            Event::Trade(e) => self.engine.dispatch(self.trades, e),
            Event::Request => {
                black_box(self.engine.request(self.vector));
            }
        }
    }
    fn answers(&mut self) -> Vec<f64> {
        self.engine.request(self.vector).to_vec()
    }
}

impl Contender for RecomputeEverything {
    #[inline]
    fn feed(&mut self, event: &Event) {
        match event {
            Event::Book(e) => self.on_book_update(e),
            Event::Trade(e) => self.on_trade(e),
            Event::Request => {
                black_box(self.on_request());
            }
        }
    }
    fn answers(&mut self) -> Vec<f64> {
        self.on_request().to_vec()
    }
}

/// The one-feature model written out by hand, with no graph and no plan.
struct ByHand(Book, RollingMean);
impl Contender for ByHand {
    #[inline]
    fn feed(&mut self, event: &Event) {
        match event {
            Event::Book(e) => self.0.apply(e),
            Event::Trade(e) => self.1.push(e.price as f64 - self.0.mid()),
            Event::Request => {
                black_box(self.1.mean());
            }
        }
    }
    fn answers(&mut self) -> Vec<f64> {
        vec![self.1.mean()]
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Nanoseconds per event, timing the whole stream at once.
fn per_event(c: &mut impl Contender, events: &[Event]) -> f64 {
    let start = Instant::now();
    for event in events {
        c.feed(black_box(event));
    }
    start.elapsed().as_nanos() as f64 / events.len() as f64
}

/// p50, p95, p99 and worst, timing each event on its own.
fn latencies(c: &mut impl Contender, events: &[Event], samples: &mut Vec<u64>) -> [f64; 4] {
    samples.clear();
    for event in events {
        let start = Instant::now();
        c.feed(black_box(event));
        samples.push(start.elapsed().as_nanos() as u64);
    }
    samples.sort_unstable();
    let at = |q: f64| samples[((samples.len() - 1) as f64 * q) as usize] as f64;
    [at(0.50), at(0.95), at(0.99), at(1.0)]
}

struct Row {
    engine: &'static str,
    features: usize,
    events: usize,
    mixed: Vec<f64>,
    by_kind: [Vec<f64>; 3],
    tail: [Vec<f64>; 4],
    allocations: u64,
}

/// Runs one contender for a round and records what it measured.
type Round<'a> = Box<dyn FnMut(&mut Row, &mut Vec<u64>) + 'a>;

struct Runner<'a> {
    row: Row,
    round: Round<'a>,
}

fn runner<'a, C: Contender + 'a>(
    engine: &'static str,
    features: usize,
    mut contender: C,
    all: &'a [Event],
    expected: &mut Option<Vec<f64>>,
) -> Runner<'a> {
    // Size the run by the clock: slow engines get fewer events, never fewer
    // than 10,000, so p99 always rests on at least 100 samples per round.
    let warm = &all[..10_000];
    let cost = per_event(&mut contender, warm);
    let n = ((60e6 / cost) as usize).clamp(10_000, all.len());
    let answers = contender.answers();
    let expected = expected.get_or_insert_with(|| answers.clone());
    for (a, b) in answers.iter().zip(expected.iter()) {
        assert!(
            (a - b).abs() < 1e-9,
            "{engine} with {features} features gives {a}, not {b}"
        );
    }

    let events = &all[..n];
    let kind = |k: usize| -> Vec<Event> {
        let matches = |e: &&Event| match e {
            Event::Book(_) => k == 0,
            Event::Trade(_) => k == 1,
            Event::Request => k == 2,
        };
        events.iter().filter(matches).copied().collect()
    };
    let kinds = [kind(0), kind(1), kind(2)];
    let row = Row {
        engine,
        features,
        events: n,
        mixed: vec![],
        by_kind: Default::default(),
        tail: Default::default(),
        allocations: 0,
    };
    let round = Box::new(move |row: &mut Row, samples: &mut Vec<u64>| {
        let before = CALLS.load(Relaxed);
        let mixed = per_event(&mut contender, events);
        let by_kind = [0, 1, 2].map(|k| per_event(&mut contender, &kinds[k]));
        let tail = latencies(&mut contender, events, samples);
        row.allocations += CALLS.load(Relaxed) - before;
        row.mixed.push(mixed);
        (0..3).for_each(|k| row.by_kind[k].push(by_kind[k]));
        (0..4).for_each(|q| row.tail[q].push(tail[q]));
    });
    Runner { row, round }
}

fn features() {
    let all = events(1_000_000);
    let mut samples = Vec::with_capacity(all.len());
    let mut rows = vec![];
    for count in COUNTS {
        let mut expected = None;
        let e = &mut expected;
        let naive = RecomputeEverything::new(Book::new(0, LEVELS), &lengths(count));
        let mut runners = vec![
            runner("planned", count, Planned::new(count, false), &all, e),
            runner(
                "same engine, evaluate all",
                count,
                Planned::new(count, true),
                &all,
                e,
            ),
            runner("recompute from history", count, naive, &all, e),
        ];
        if count == 1 {
            let by_hand = ByHand(Book::new(0, LEVELS), RollingMean::new(10));
            runners.push(runner("written by hand", count, by_hand, &all, e));
        }
        for _ in 0..ROUNDS {
            for r in &mut runners {
                (r.round)(&mut r.row, &mut samples);
            }
        }
        rows.extend(runners.into_iter().map(|r| r.row));
    }

    println!("### Throughput and allocations\n");
    println!("| Features | Engine | ns/event | events/s | vs planned | allocator calls | events per round |");
    println!("| ---: | --- | ---: | ---: | ---: | ---: | ---: |");
    let mut planned = 0.0;
    for r in &rows {
        let ns = median(r.mixed.clone());
        if r.engine == "planned" {
            planned = ns;
        }
        println!(
            "| {} | {} | {ns:.1} | {:.2} M | {:.2}x | {} | {} |",
            r.features,
            r.engine,
            1e3 / ns,
            ns / planned,
            r.allocations,
            r.events
        );
    }
    println!("\n### Cost by event kind (ns, timed in bulk)\n");
    println!("| Features | Engine | book update | trade | feature request |");
    println!("| ---: | --- | ---: | ---: | ---: |");
    for r in &rows {
        let [b, t, q] = [0, 1, 2].map(|k| median(r.by_kind[k].clone()));
        println!(
            "| {} | {} | {b:.1} | {t:.1} | {q:.1} |",
            r.features, r.engine
        );
    }
    println!("\n### Latency per event (ns, includes the timer)\n");
    println!("| Features | Engine | p50 | p95 | p99 | worst |");
    println!("| ---: | --- | ---: | ---: | ---: | ---: |");
    for r in &rows {
        let [a, b, c, d] = [0, 1, 2, 3].map(|q| median(r.tail[q].clone()));
        println!(
            "| {} | {} | {a:.0} | {b:.0} | {c:.0} | {d:.0} |",
            r.features, r.engine
        );
    }
}

/// The batch definition of DRR's score, recomputed from the whole window.
fn rescan(x: &[f64], y: &[f64], max_lag: usize) -> f64 {
    let mut best = 0.0f64;
    for lag in 1..=max_lag {
        let (x, y) = (&x[..x.len() - lag], &y[lag..]);
        let n = x.len() as f64;
        let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
        let (mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0);
        for (a, b) in x.iter().zip(y) {
            xx += (a - mx) * (a - mx);
            yy += (b - my) * (b - my);
            xy += (a - mx) * (b - my);
        }
        best = best.max(xy.abs() / (xx * yy).sqrt());
    }
    best
}

fn lead_lag() {
    let mut rng = Rng::new(9);
    let mut noise = || (rng.below(2001) as f64 - 1000.0) / 1000.0;
    let x: Vec<f64> = (0..60_000).map(|_| noise()).collect();
    let y: Vec<f64> = (0..x.len())
        .map(|t| 0.8 * x[t.saturating_sub(3)] + 0.6 * noise())
        .collect();
    println!("\n### DRR lead-lag score, one new sample and one score (5 lags)\n");
    println!("| Window | running sums, ns | full rescan, ns | ratio | largest difference |");
    println!("| ---: | ---: | ---: | ---: | ---: |");
    for window in [64, 256, 1024, 4096] {
        let (mut fast, mut slow, mut gap) = (vec![], vec![], 0.0f64);
        for _ in 0..ROUNDS {
            let mut node = LeadLag::new(window, 5, 1);
            (0..window).for_each(|t| node.sample(t as u64, x[t], y[t]));
            let start = Instant::now();
            for t in window..x.len() {
                node.sample(t as u64, x[t], y[t]);
                black_box(node.best());
            }
            fast.push(start.elapsed().as_nanos() as f64 / (x.len() - window) as f64);
            let ends: Vec<usize> = (window..x.len()).step_by(101).collect();
            let start = Instant::now();
            for &end in &ends {
                black_box(rescan(&x[end - window..end], &y[end - window..end], 5));
            }
            slow.push(start.elapsed().as_nanos() as f64 / ends.len() as f64);
        }
        let mut node = LeadLag::new(window, 5, 1);
        for t in 0..x.len() {
            node.sample(t as u64, x[t], y[t]);
            if let (true, Some((score, _))) = (t % 101 == 0, node.best()) {
                let from = t + 1 - window;
                gap = gap.max((score - rescan(&x[from..=t], &y[from..=t], 5)).abs());
            }
        }
        let (fast, slow) = (median(fast), median(slow));
        println!(
            "| {window} | {fast:.0} | {slow:.0} | {:.0}x | {gap:.0e} |",
            slow / fast
        );
    }
}

fn main() {
    // `cargo test --benches` runs this too; there is nothing to test here.
    if std::env::args().any(|a| a == "--test") {
        return;
    }
    let started = Instant::now();
    let mut empty: Vec<u64> = (0..100_000)
        .map(|_| Instant::now().elapsed().as_nanos() as u64)
        .collect();
    empty.sort_unstable();
    println!(
        "Timer cost: p50 {} ns, p99 {} ns.\n",
        empty[50_000], empty[99_000]
    );
    features();
    lead_lag();
    let took: Duration = started.elapsed();
    eprintln!("\nfinished in {:.0} s", took.as_secs_f64());
}
