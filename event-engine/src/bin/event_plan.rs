//! `event-plan`: print plans, walk through the worked example, replay sessions.

use std::error::Error;
use std::io::Write;

use event_plan::market::{book, mid, trade_price, BookUpdate, Side, Trade};
use event_plan::nodes::{diff, mean_over_last};
use event_plan::replay::{parse, synthetic, Record, Synthetic};
use event_plan::session::{Session, FEATURES, WINDOW};
use event_plan::{Action, Graph};

const USAGE: &str = "usage: event-plan <command>
  example                   step through 100, 100, 101 and print what runs
  plan                      print every plan of the two-venue model
  generate [SAMPLES] [SEED] write a synthetic session to stdout
  replay FILE [--features]  replay a session; print a digest, or every vector";

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    match args[..] {
        ["example"] => example(&mut out)?,
        ["plan"] => write!(out, "{}", Session::new(WINDOW)?.engine.describe())?,
        ["generate", ref rest @ ..] if rest.len() <= 2 => {
            let mut config = Synthetic::default();
            if let Some(samples) = rest.first() {
                config.samples = samples.parse()?;
            }
            if let Some(seed) = rest.get(1) {
                config.seed = seed.parse()?;
            }
            for record in synthetic(config) {
                writeln!(out, "{record}")?;
            }
        }
        ["replay", file] => replay(&mut out, file, false)?,
        ["replay", file, "--features"] => replay(&mut out, file, true)?,
        _ => {
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    }
    out.flush()?;
    Ok(())
}

fn replay(out: &mut impl Write, file: &str, features: bool) -> Result<(), Box<dyn Error>> {
    let records = parse(&std::fs::read_to_string(file)?).map_err(|e| format!("{file}: {e}"))?;
    let mut session = Session::new(WINDOW)?;
    if features {
        writeln!(out, "{}", FEATURES.join(","))?;
        for record in &records {
            if let Some(values) = session.feed(record) {
                let row: Vec<String> = values.iter().map(f64::to_string).collect();
                writeln!(out, "{}", row.join(","))?;
            }
        }
        return Ok(());
    }
    let requests = records.iter().filter(|r| **r == Record::Request).count();
    let digest = session.replay(&records);
    writeln!(out, "records  {}", records.len())?;
    writeln!(out, "requests {requests}")?;
    writeln!(out, "digest   {digest}")?;
    for (name, value) in FEATURES.iter().zip(session.engine.request(session.model)) {
        writeln!(out, "{name:15} {value}")?;
    }
    Ok(())
}

fn example(out: &mut impl Write) -> Result<(), Box<dyn Error>> {
    let mut g = Graph::new();
    let updates = g.event::<BookUpdate>("book update");
    let trades = g.event::<Trade>("trade");
    let book = book(&mut g, updates, 0, 256);
    let mid = mid(&mut g, &book);
    let price = trade_price(&mut g, trades);
    let trade_vs_mid = diff(&mut g, &price, &mid);
    let mean = mean_over_last(&mut g, trades, 10, &trade_vs_mid);
    let model = g.vector("the model", [&mean]);
    let mut engine = g.build()?;
    writeln!(out, "{}", engine.describe())?;

    let show = |plan: Vec<(&str, Action)>| {
        let steps: Vec<String> = plan
            .iter()
            .map(|(node, action)| format!("{action} {node}"))
            .collect();
        steps.join("; ")
    };
    let quote = |side, price| BookUpdate {
        ts: 0,
        side,
        price,
        quantity: 5,
    };
    for update in [
        quote(Side::Bid, 100),
        quote(Side::Ask, 102),
        quote(Side::Bid, 90),
    ] {
        engine.dispatch(updates, &update);
        writeln!(
            out,
            "book {:?} {}: {}",
            update.side,
            update.price,
            show(engine.plan(updates))
        )?;
    }
    for price in [100, 100, 101] {
        engine.dispatch(
            trades,
            &Trade {
                ts: 1,
                price,
                quantity: 5,
            },
        );
        writeln!(out, "trade at {price}: {}", show(engine.plan(trades)))?;
    }
    let steps = show(engine.request_plan(model));
    let value = engine.request(model)[0];
    writeln!(
        out,
        "request: {steps}\n  = {value} (three trades against a mid of 101)"
    )?;
    Ok(())
}
