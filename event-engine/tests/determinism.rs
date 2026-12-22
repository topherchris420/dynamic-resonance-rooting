//! The same events always give the same bits.

use event_plan::replay::{parse, synthetic, Record, Synthetic};
use event_plan::session::{Session, WINDOW};

fn digest(records: &[Record]) -> String {
    Session::new(WINDOW).unwrap().replay(records).to_string()
}

#[test]
fn replays_agree_bit_for_bit() {
    let records = synthetic(Synthetic::default());
    let first = digest(&records);
    assert_eq!(digest(&records), first);
    // Through the text format, as a recorded session would arrive.
    let text: String = records.iter().map(|r| format!("{r}\n")).collect();
    assert_eq!(parse(&text).unwrap(), records);
    assert_eq!(digest(&parse(&text).unwrap()), first);
    // Fixed here so a change in arithmetic or ordering cannot pass unnoticed.
    assert_eq!(first, "f08b97ad7f1e1d0b");
}

#[test]
fn the_digest_notices_reordering() {
    // Ask after every sample; a moved trade leaves a ten-trade history quickly.
    let records = synthetic(Synthetic {
        request_every: 1,
        ..Default::default()
    });
    let trade = records
        .iter()
        .position(|r| matches!(r, Record::Trade { .. }))
        .unwrap();
    let mut moved = records.clone();
    let record = moved.remove(trade);
    moved.insert(0, record); // before the book exists
    assert_ne!(digest(&moved), digest(&records));
}

#[test]
fn asking_for_features_does_not_change_them() {
    let records = synthetic(Synthetic::default());
    let mut quiet = Session::new(WINDOW).unwrap();
    let mut curious = Session::new(WINDOW).unwrap();
    for record in &records {
        let a = quiet.feed(record).map(<[f64]>::to_vec);
        let b = curious.feed(record).map(<[f64]>::to_vec);
        curious.engine.request(curious.model);
        assert_eq!(format!("{a:?}"), format!("{b:?}"));
    }
}

#[test]
fn bad_records_are_reported_with_their_line() {
    let ok = "# comment\n\nclock,5\nrequest\n";
    assert_eq!(parse(ok).unwrap().len(), 2);
    for bad in [
        "clock,x",
        "book,0,1,buy,2,3",
        "trade,0,1,2",
        "nonsense",
        "clock,-1",
    ] {
        let error = parse(&format!("clock,1\n{bad}\n")).unwrap_err();
        assert!(error.starts_with("line 2: "), "{error}");
    }
}
