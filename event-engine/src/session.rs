//! A complete model over two venues: the worked example, plus DRR's lead-lag.
//!
//! Recorded and live events go through the same [`Session::feed`], so there is
//! no second implementation that could disagree with the first.

use crate::lead_lag::{lead_lag, Window};
use crate::market::{book, mid, trade_price, BookUpdate, Clock, Trade};
use crate::nodes::{change, diff, mean_over_last};
use crate::replay::{Digest, Record, PRICES};
use crate::{BuildError, Engine, EventKind, Graph, VectorId};

/// Names of the values in the feature vector, in order.
pub const FEATURES: [&str; 6] = [
    "trade_vs_mid_0",
    "trade_vs_mid_1",
    "lead_0_over_1",
    "lag_0_over_1",
    "lead_1_over_0",
    "lag_1_over_0",
];

pub struct Session {
    pub engine: Engine,
    pub books: [EventKind<BookUpdate>; 2],
    pub trades: [EventKind<Trade>; 2],
    pub clock: EventKind<Clock>,
    pub model: VectorId,
}

impl Session {
    pub fn new(window: Window) -> Result<Self, BuildError> {
        let mut g = Graph::new();
        let books = [0, 1].map(|v| g.event::<BookUpdate>(format!("venue {v} book update")));
        let trades = [0, 1].map(|v| g.event::<Trade>(format!("venue {v} trade")));
        let clock = g.event::<Clock>("clock");
        let levels = (PRICES.end - PRICES.start) as usize;

        let mut outputs = vec![];
        let mut moves = vec![];
        for v in [0, 1] {
            let book = book(&mut g, books[v], PRICES.start, levels);
            let mid = mid(&mut g, &book);
            let price = trade_price(&mut g, trades[v]);
            let trade_vs_mid = diff(&mut g, &price, &mid);
            outputs.push(mean_over_last(&mut g, trades[v], 10, &trade_vs_mid));
            moves.push(change(&mut g, clock, &mid));
        }
        outputs.extend(lead_lag(&mut g, clock, window, &moves[0], &moves[1]));
        outputs.extend(lead_lag(&mut g, clock, window, &moves[1], &moves[0]));
        let model = g.vector("the model", outputs);
        Ok(Session {
            engine: g.build()?,
            books,
            trades,
            clock,
            model,
        })
    }

    /// Applies one record. Returns the feature vector if the record asked for it.
    #[inline]
    pub fn feed(&mut self, record: &Record) -> Option<&[f64]> {
        match record {
            Record::Book { venue, update } => self.engine.dispatch(self.books[*venue], update),
            Record::Trade { venue, trade } => self.engine.dispatch(self.trades[*venue], trade),
            Record::Clock(clock) => self.engine.dispatch(self.clock, clock),
            Record::Request => return Some(self.engine.request(self.model)),
        }
        None
    }

    /// Feeds every record and digests every feature vector it produced.
    pub fn replay(&mut self, records: &[Record]) -> Digest {
        let mut digest = Digest::default();
        for record in records {
            if let Some(features) = self.feed(record) {
                digest.add(features);
            }
        }
        digest
    }
}

/// The settings used by the command-line tool and the examples.
pub const WINDOW: Window = Window {
    samples: 256,
    max_lag: 5,
    interval_ns: 1_000_000,
};
