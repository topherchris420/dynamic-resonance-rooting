//! Recorded sessions: a text format, a seeded generator, and an output digest.

use std::fmt;
use std::str::FromStr;

use crate::market::{BookUpdate, Clock, Side, Trade};

/// One line of a recorded session, in arrival order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Record {
    Book {
        venue: usize,
        update: BookUpdate,
    },
    Trade {
        venue: usize,
        trade: Trade,
    },
    Clock(Clock),
    /// The model asked for its feature vector.
    Request,
}

impl fmt::Display for Record {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Record::Book { venue, update: u } => {
                let side = if u.side == Side::Bid { "bid" } else { "ask" };
                write!(f, "book,{venue},{},{side},{},{}", u.ts, u.price, u.quantity)
            }
            Record::Trade { venue, trade: t } => {
                write!(f, "trade,{venue},{},{},{}", t.ts, t.price, t.quantity)
            }
            Record::Clock(c) => write!(f, "clock,{}", c.ts),
            Record::Request => f.write_str("request"),
        }
    }
}

impl FromStr for Record {
    type Err = String;

    fn from_str(line: &str) -> Result<Self, String> {
        fn number<T: FromStr>(field: &str, line: &str) -> Result<T, String> {
            field
                .parse()
                .map_err(|_| format!("bad number `{field}` in `{line}`"))
        }
        let fields: Vec<&str> = line.trim().split(',').collect();
        Ok(match fields[..] {
            ["book", venue, ts, side, price, quantity] => Record::Book {
                venue: number(venue, line)?,
                update: BookUpdate {
                    ts: number(ts, line)?,
                    side: match side {
                        "bid" => Side::Bid,
                        "ask" => Side::Ask,
                        _ => return Err(format!("side must be bid or ask in `{line}`")),
                    },
                    price: number(price, line)?,
                    quantity: number(quantity, line)?,
                },
            },
            ["trade", venue, ts, price, quantity] => Record::Trade {
                venue: number(venue, line)?,
                trade: Trade {
                    ts: number(ts, line)?,
                    price: number(price, line)?,
                    quantity: number(quantity, line)?,
                },
            },
            ["clock", ts] => Record::Clock(Clock {
                ts: number(ts, line)?,
            }),
            ["request"] => Record::Request,
            _ => return Err(format!("unrecognized record `{line}`")),
        })
    }
}

/// Parses a session, skipping blank lines and `#` comments. Errors name the line.
pub fn parse(text: &str) -> Result<Vec<Record>, String> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty() && !line.starts_with('#'))
        .map(|(i, line)| line.parse().map_err(|e| format!("line {}: {e}", i + 1)))
        .collect()
}

/// SplitMix64: small, seedable, and the same on every platform.
#[derive(Clone, Debug)]
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `0..n`, for small `n`.
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// FNV-1a over the exact bits of every output, so any change in any bit shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Digest(u64);
impl Default for Digest {
    fn default() -> Self {
        Digest(0xCBF2_9CE4_8422_2325)
    }
}
impl Digest {
    pub fn add(&mut self, values: &[f64]) {
        for value in values {
            // NaN has many bit patterns; "not available" should have one.
            let bits = if value.is_nan() {
                f64::NAN.to_bits()
            } else {
                value.to_bits()
            };
            for byte in bits.to_le_bytes() {
                self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
    }
}
impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// Settings for [`synthetic`].
#[derive(Clone, Copy, Debug)]
pub struct Synthetic {
    pub seed: u64,
    /// Clock events to generate.
    pub samples: usize,
    pub interval_ns: u64,
    /// Venue 1 repeats venue 0's moves this many samples later.
    pub lag: usize,
    /// Ask for features once every this many samples.
    pub request_every: usize,
}
impl Default for Synthetic {
    fn default() -> Self {
        Synthetic {
            seed: 1,
            samples: 2_000,
            interval_ns: 1_000_000,
            lag: 3,
            request_every: 10,
        }
    }
}

/// Prices the generator stays inside.
pub const PRICES: std::ops::Range<i64> = 0..4096;

/// A made-up session on two venues with a known answer: venue 0 leads venue 1.
///
/// Venue 1 also moves on its own a third of the time, so the lead is real but
/// not perfect. About half the trades repeat the previous trade's price.
pub fn synthetic(config: Synthetic) -> Vec<Record> {
    let mut rng = Rng::new(config.seed);
    let mut records = vec![];
    let mut moves = vec![0i64; config.lag + 1];
    let centre = (PRICES.start + PRICES.end) / 2;
    let mut bid = [centre; 2];
    let mut last_trade = [centre; 2];
    let quote = |venue, ts, side, price, quantity| Record::Book {
        venue,
        update: BookUpdate {
            ts,
            side,
            price,
            quantity,
        },
    };
    for venue in 0..2 {
        records.push(quote(venue, 0, Side::Bid, centre, 10));
        records.push(quote(venue, 0, Side::Ask, centre + 1, 10));
    }
    for sample in 1..=config.samples {
        let end = sample as u64 * config.interval_ns;
        let start = end - config.interval_ns;
        let mut ts = start;
        let mut tick = |rng: &mut Rng| {
            ts += 1 + rng.below(config.interval_ns / 32);
            ts.min(end - 1)
        };
        moves.rotate_right(1);
        // Pull gently towards the centre so the walk stays in range.
        let pull = (centre - bid[0]).signum() * i64::from(rng.below(16) == 0);
        moves[0] = rng.below(5) as i64 - 2 + pull;
        let own = if rng.below(3) == 0 {
            rng.below(3) as i64 - 1
        } else {
            0
        };
        let step = [moves[0], moves[config.lag] + own];
        for venue in 0..2 {
            let to = (bid[venue] + step[venue]).clamp(PRICES.start + 64, PRICES.end - 64);
            if to != bid[venue] {
                let from = std::mem::replace(&mut bid[venue], to);
                records.push(quote(venue, tick(&mut rng), Side::Bid, from, 0));
                records.push(quote(venue, tick(&mut rng), Side::Ask, from + 1, 0));
                records.push(quote(
                    venue,
                    tick(&mut rng),
                    Side::Bid,
                    to,
                    1 + rng.below(50),
                ));
                records.push(quote(
                    venue,
                    tick(&mut rng),
                    Side::Ask,
                    to + 1,
                    1 + rng.below(50),
                ));
            }
            // Activity behind the best prices, which never moves the mid.
            for _ in 0..rng.below(4) {
                let (side, price) = match rng.below(2) {
                    0 => (Side::Bid, bid[venue] - 1 - rng.below(20) as i64),
                    _ => (Side::Ask, bid[venue] + 2 + rng.below(20) as i64),
                };
                let ts = tick(&mut rng);
                records.push(quote(venue, ts, side, price, 1 + rng.below(50)));
                records.push(quote(venue, ts, side, price, 0));
            }
            for _ in 0..rng.below(3) {
                if rng.below(2) == 0 {
                    last_trade[venue] = bid[venue] + rng.below(2) as i64;
                }
                let trade = Trade {
                    ts: tick(&mut rng),
                    price: last_trade[venue],
                    quantity: 1 + rng.below(20),
                };
                records.push(Record::Trade { venue, trade });
            }
        }
        records.push(Record::Clock(Clock { ts: end }));
        if sample % config.request_every == 0 {
            records.push(Record::Request);
        }
    }
    records
}
