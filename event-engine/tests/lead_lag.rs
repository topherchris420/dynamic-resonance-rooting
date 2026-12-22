//! The streaming lead-lag node against DRR's own batch scorer.
//!
//! `fixtures/make_lead_lag.py` wrote the expected numbers with the Python
//! `RootingAnalyzer`.

use std::collections::HashMap;

use event_plan::lead_lag::{LeadLag, Window};
use event_plan::replay::{synthetic, Synthetic};
use event_plan::session::Session;

const WINDOW: usize = 64;
const MAX_LAG: usize = 5;

fn rows(text: &str) -> impl Iterator<Item = (&str, Vec<f64>)> {
    text.lines().skip(1).map(|line| {
        let (case, numbers) = line.split_once(',').unwrap();
        (
            case,
            numbers.split(',').map(|n| n.parse().unwrap()).collect(),
        )
    })
}

#[test]
fn matches_the_python_scorer_on_every_window() {
    let mut expected: HashMap<(&str, usize), Vec<f64>> =
        rows(include_str!("fixtures/lead_lag_scores.csv"))
            .map(|(case, row)| ((case, row[0] as usize), row[1..].to_vec()))
            .collect();
    let mut nodes: HashMap<&str, (LeadLag, LeadLag, u64)> = HashMap::new();
    let mut checked = 0;
    for (case, xy) in rows(include_str!("fixtures/lead_lag_samples.csv")) {
        let node = || LeadLag::new(WINDOW, MAX_LAG, 1);
        let (forward, reverse, n) = nodes.entry(case).or_insert_with(|| (node(), node(), 0));
        *n += 1;
        forward.sample(*n, xy[0], xy[1]);
        reverse.sample(*n, xy[1], xy[0]);
        let Some(want) = expected.remove(&(case, *n as usize)) else {
            assert!(
                forward.best().is_none(),
                "{case}: scored before the window was full"
            );
            continue;
        };
        for (node, want) in [(&*forward, &want[..2]), (&*reverse, &want[2..])] {
            let (score, lag) = node.best().unwrap();
            assert!(
                (score - want[0]).abs() < 1e-9,
                "{case} at {n}: {score} vs {}",
                want[0]
            );
            assert_eq!(lag as f64, want[1], "{case} at {n}");
        }
        checked += 1;
    }
    assert!(
        expected.is_empty(),
        "windows never reached: {}",
        expected.len()
    );
    assert_eq!(checked, 4 * (200 - WINDOW + 1));
}

#[test]
fn a_gap_or_a_missing_value_starts_a_new_window() {
    let feed = |node: &mut LeadLag, from: u64, to: u64| {
        (from..to).for_each(|t| node.sample(t * 10, (t * t % 7) as f64, (t * t % 5) as f64));
    };
    let mut node = LeadLag::new(8, 2, 10);
    feed(&mut node, 0, 8);
    let clean = node.best().unwrap();
    // One sample missing: a lag of one sample would now span two intervals.
    feed(&mut node, 9, 16);
    assert_eq!((node.best(), node.restarts()), (None, 1));
    node.sample(160, f64::NAN, 1.0);
    assert_eq!((node.best(), node.restarts()), (None, 2));
    // Only one window is lost, and nothing from before the gap leaks into it.
    let mut fresh = LeadLag::new(8, 2, 10);
    (0..8).for_each(|t| {
        node.sample(170 + t * 10, (t * t % 7) as f64, (t * t % 5) as f64);
        fresh.sample(t * 10, (t * t % 7) as f64, (t * t % 5) as f64);
    });
    assert_eq!(node.best(), fresh.best());
    assert_eq!(node.best(), Some(clean));
}

#[test]
fn finds_which_venue_leads_from_raw_events() {
    for lag in [1, 3, 5] {
        for seed in 1..=5 {
            let window = Window {
                samples: 512,
                max_lag: 8,
                interval_ns: 1_000_000,
            };
            let mut session = Session::new(window).unwrap();
            session.replay(&synthetic(Synthetic {
                seed,
                lag,
                ..Default::default()
            }));
            let v = session.engine.request(session.model);
            let (forward, found, reverse) = (v[2], v[3], v[4]);
            assert_eq!(found, lag as f64, "seed {seed}");
            assert!(
                forward > 0.7 && reverse < 0.3,
                "seed {seed}: {forward} vs {reverse}"
            );
        }
    }
}
