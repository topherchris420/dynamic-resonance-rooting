//! Example events and nodes for a price-level order book.
//!
//! This module is a user of the engine, not part of it: the planner has no idea
//! what any of these events mean.

use crate::{state, value, Eval, EventKind, Graph, Handle, Inputs};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Bid,
    Ask,
}

/// The quantity now resting at one price. Zero removes the level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BookUpdate {
    pub ts: u64,
    pub side: Side,
    /// In ticks.
    pub price: i64,
    pub quantity: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trade {
    pub ts: u64,
    pub price: i64,
    pub quantity: u64,
}

/// A timer firing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clock {
    pub ts: u64,
}

/// An order book over a fixed range of prices, allocated once.
pub struct Book {
    lowest: i64,
    bids: Box<[u64]>,
    asks: Box<[u64]>,
    best_bid: Option<usize>,
    best_ask: Option<usize>,
    out_of_range: u64,
}
impl Book {
    /// Covers `levels` prices, starting at `lowest`.
    pub fn new(lowest: i64, levels: usize) -> Self {
        let side = || vec![0; levels].into_boxed_slice();
        let (bids, asks) = (side(), side());
        Book {
            lowest,
            bids,
            asks,
            best_bid: None,
            best_ask: None,
            out_of_range: 0,
        }
    }

    #[inline]
    pub fn apply(&mut self, update: &BookUpdate) {
        let at = usize::try_from(update.price - self.lowest)
            .ok()
            .filter(|&i| i < self.bids.len());
        let Some(i) = at else {
            // Counted, not hidden: the book is wrong if this is ever nonzero.
            self.out_of_range += 1;
            return;
        };
        let added = update.quantity > 0;
        match update.side {
            Side::Bid => {
                self.bids[i] = update.quantity;
                if added {
                    self.best_bid = Some(self.best_bid.map_or(i, |best| best.max(i)));
                } else if self.best_bid == Some(i) {
                    self.best_bid = self.bids[..i].iter().rposition(|&q| q > 0);
                }
            }
            Side::Ask => {
                self.asks[i] = update.quantity;
                if added {
                    self.best_ask = Some(self.best_ask.map_or(i, |best| best.min(i)));
                } else if self.best_ask == Some(i) {
                    let above = self.asks[i + 1..].iter().position(|&q| q > 0);
                    self.best_ask = above.map(|up| i + 1 + up);
                }
            }
        }
    }

    /// Best bid as (price, quantity).
    pub fn bid(&self) -> Option<(i64, u64)> {
        self.best_bid
            .map(|i| (self.lowest + i as i64, self.bids[i]))
    }
    /// Best ask as (price, quantity).
    pub fn ask(&self) -> Option<(i64, u64)> {
        self.best_ask
            .map(|i| (self.lowest + i as i64, self.asks[i]))
    }
    /// Halfway between the best prices, or NaN while a side is empty.
    #[inline]
    pub fn mid(&self) -> f64 {
        match (self.best_bid, self.best_ask) {
            (Some(bid), Some(ask)) => self.lowest as f64 + (bid + ask) as f64 / 2.0,
            _ => f64::NAN,
        }
    }
    /// Updates ignored because their price was outside the book's range.
    pub fn out_of_range(&self) -> u64 {
        self.out_of_range
    }
}
impl Handle<BookUpdate> for Book {
    #[inline]
    fn handle(&mut self, event: &BookUpdate, _: Inputs<'_>) {
        self.apply(event);
    }
}

pub struct Mid;
impl Eval for Mid {
    fn reads(&self) -> usize {
        1
    }
    #[inline]
    fn eval(&self, inputs: Inputs<'_>) -> f64 {
        inputs.state::<Book>(0).mid()
    }
}

/// Price of the most recent trade.
pub struct TradePrice(f64);
impl Handle<Trade> for TradePrice {
    #[inline]
    fn handle(&mut self, trade: &Trade, _: Inputs<'_>) {
        self.0 = trade.price as f64;
    }
}
impl Eval for TradePrice {
    #[inline]
    fn eval(&self, _: Inputs<'_>) -> f64 {
        self.0
    }
}

/// Passes a value through while its book is fresh, and is NaN once the book has
/// not changed for longer than `max_age_ns`.
///
/// The planner guarantees that a value reflects every event so far. It cannot
/// know that a feed has gone quiet; that is a question about time, so it is a
/// node that listens to time.
pub struct FreshOnly {
    max_age_ns: u64,
    updated: Option<u64>,
    now: u64,
}
impl FreshOnly {
    pub fn new(max_age_ns: u64) -> Self {
        FreshOnly {
            max_age_ns,
            updated: None,
            now: 0,
        }
    }
}
impl Handle<BookUpdate> for FreshOnly {
    fn handle(&mut self, e: &BookUpdate, _: Inputs<'_>) {
        self.updated = Some(e.ts);
        self.now = e.ts;
    }
}
impl Handle<Trade> for FreshOnly {
    fn handle(&mut self, e: &Trade, _: Inputs<'_>) {
        self.now = e.ts;
    }
}
impl Handle<Clock> for FreshOnly {
    fn handle(&mut self, e: &Clock, _: Inputs<'_>) {
        self.now = e.ts;
    }
}
impl Eval for FreshOnly {
    fn reads(&self) -> usize {
        1
    }
    fn eval(&self, inputs: Inputs<'_>) -> f64 {
        match self.updated {
            Some(at) if self.now.saturating_sub(at) <= self.max_age_ns => inputs.value(0),
            _ => f64::NAN,
        }
    }
}

/// Adds a book fed by `updates`, and returns its name.
pub fn book(g: &mut Graph, updates: EventKind<BookUpdate>, lowest: i64, levels: usize) -> String {
    let name = format!("book from {}s", g.event_name(updates));
    if !g.has_node(&name) {
        g.node(&name, Book::new(lowest, levels)).on(updates, []);
    }
    name
}

pub fn mid(g: &mut Graph, book: &str) -> String {
    let name = format!("mid of {book}");
    if !g.has_node(&name) {
        g.node(&name, Mid).eval([state::<Book>(book)]);
    }
    name
}

pub fn trade_price(g: &mut Graph, trades: EventKind<Trade>) -> String {
    let name = format!("price of last {}", g.event_name(trades));
    if !g.has_node(&name) {
        g.node(&name, TradePrice(f64::NAN)).on(trades, []).eval([]);
    }
    name
}

/// Adds `input`, blanked while the feed behind it is older than `max_age_ns`.
pub fn fresh_only(
    g: &mut Graph,
    updates: EventKind<BookUpdate>,
    trades: EventKind<Trade>,
    clock: EventKind<Clock>,
    max_age_ns: u64,
    input: &str,
) -> String {
    let name = format!("{input} if under {max_age_ns} ns old");
    if !g.has_node(&name) {
        g.node(&name, FreshOnly::new(max_age_ns))
            .on(updates, [])
            .on(trades, [])
            .on(clock, [])
            .eval([value(input)]);
    }
    name
}
