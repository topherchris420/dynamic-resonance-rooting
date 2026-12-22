# event-plan

An event-driven feature engine in Rust. You declare features and what they read.
At startup it works out, for each kind of event, the exact ordered list of steps
to run. After that it only walks those lists.

It is an independent, clean-room build of ideas from Jane Street's public article
[Flex Model: an event-driven feature engineering system](https://blog.janestreet.com/flex-model-an-event-driven-feature-engineering-system/).
**It is not Flex Model, contains no Jane Street code, and is not affiliated with
or endorsed by Jane Street.** No public Flex Model source was found.

```bash
cargo test                       # behavior, determinism, zero allocation
cargo run --release -- example   # the article's example feature, step by step
cargo run --release -- plan      # the plan for a two-venue lead-lag model
taskset -c 2 cargo bench         # about a minute
```

Replay a recorded session and print a digest of every feature it produced:

```bash
cargo run --release -- generate 400 7 > day.txt
cargo run --release -- replay day.txt
```

## Adding a feature or an event

Combine existing nodes where you can:

```rust
let book = book(&mut g, book_updates, 0, 4096);
let mid = mid(&mut g, &book);
let price = trade_price(&mut g, trades);
let trade_vs_mid = diff(&mut g, &price, &mid);
let feature = mean_over_last(&mut g, trades, 10, &trade_vs_mid);
```

Otherwise write a type with `Handle<YourEvent>` and `Eval`, and add it with
`Graph::node`. An event is any Rust type; a new one needs no change to the
engine. `tests/history.rs` adds a timer that way.

## Documents

| | |
| --- | --- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | What is published about Flex Model, the execution order step by step, and how this engine does it |
| [EVIDENCE.md](EVIDENCE.md) | Every claim, classified by the kind of evidence behind it |
| [BENCHMARKS.md](BENCHMARKS.md) | Throughput, latency percentiles, allocations and scaling |
| [REPORT.md](REPORT.md) | Findings, what changed in DRR, and what cannot be verified |

## Licensing

MIT, like the rest of this repository. No third-party code is included, and the
crate has no dependencies. Two MIT-licensed projects were read or run while
preparing it, and neither is redistributed here:
[Incremental](https://github.com/janestreet/incremental) (© 2008–2026 Jane Street
Group, LLC) and [Reverse Engineer Anything](https://github.com/morluto/rea) (©
2026 morluto). The article is quoted briefly and is not reproduced.
