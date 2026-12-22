//! The baseline: keep raw history, and recompute every feature on every event.
//!
//! It shares no planning, no running sums and no engine code with the rest of
//! the crate, which also makes it an independent check on the answers.

use crate::market::{Book, BookUpdate, Trade};
use crate::Ring;

/// "Mean of trade price minus mid over the last n trades", for many `n`.
pub struct RecomputeEverything {
    book: Book,
    /// Price and mid of recent trades. The mid must be stored as it was at the
    /// trade; it cannot be recovered afterwards.
    prices: Ring,
    mids: Ring,
    lengths: Box<[usize]>,
    pub features: Box<[f64]>,
}
impl RecomputeEverything {
    pub fn new(book: Book, lengths: &[usize]) -> Self {
        let longest = lengths.iter().copied().max().expect("at least one feature");
        RecomputeEverything {
            book,
            prices: Ring::new(longest),
            mids: Ring::new(longest),
            lengths: lengths.into(),
            features: vec![f64::NAN; lengths.len()].into(),
        }
    }

    pub fn on_book_update(&mut self, update: &BookUpdate) {
        self.book.apply(update);
        self.recompute();
    }

    pub fn on_trade(&mut self, trade: &Trade) {
        let mid = self.book.mid();
        if mid.is_finite() {
            self.prices.push(trade.price as f64);
            self.mids.push(mid);
        }
        self.recompute();
    }

    pub fn on_request(&mut self) -> &[f64] {
        self.recompute();
        &self.features
    }

    fn recompute(&mut self) {
        let have = self.prices.len();
        for (feature, &n) in self.features.iter_mut().zip(&*self.lengths) {
            let n = n.min(have);
            let sum: f64 = (have - n..have)
                .map(|i| self.prices.get(i) - self.mids.get(i))
                .sum();
            *feature = if n == 0 { f64::NAN } else { sum / n as f64 };
        }
    }
}
