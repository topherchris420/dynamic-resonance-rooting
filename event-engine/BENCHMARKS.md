# Benchmarks

Measured on one pinned core of a shared cloud machine (Intel Xeon 2.10 GHz, 4
virtual cores, rustc 1.97.0). These numbers describe **this** engine. They say
nothing about Flex Model's speed, which the article does not publish.

```bash
taskset -c 2 cargo bench
```

## What the numbers show

- **A book update costs about 27 ns with 1 feature or 1,000.** Nothing reads the
  features then, so they are not in the plan. Recomputing everything takes 137 µs
  at 1,000 features.
- **Overall, planning is 1.6 times faster than recomputing from history at 1
  feature, 16 times at 10, and 50 to 55 times at 100 and 1,000.** Part of that is
  the running sum rather than the plan. The "same engine, evaluate all" rows
  isolate the plan: 1.7 to 3.5 times.
- **p99 at 1,000 features is 21 µs against 170 µs.** The planned engine's p50 is
  78 ns because most events are book updates. Its p95 and p99 are trades, which
  must update all 1,000 histories at about 13 ns each.
- **No allocator calls after startup,** in any engine, over every timed event.
- **The plan itself is not free.** With one feature, code written out by hand is
  2.2 times faster, and for a trade alone recomputing is slightly faster too. The
  gap is one indirect call and type check per step. The article names the same
  overhead and is experimenting with generated straight-line code to remove it.

## Method

- Each run is 80% book updates, 15% trades (about 60% at an unchanged price) and
  5% feature requests, from a fixed seed. Another mix gives other ratios.
- Feature *i* is the mean of trade price minus mid over the last 10, 20, 50 or 100
  trades, in rotation.
- All engines must agree to 1e-9 or the run stops. "Recompute from history" shares
  no engine code. It is a simple baseline, not a tuned one.
- Seven interleaved rounds, median reported. Slow engines get fewer events, never
  fewer than 10,000 a round.
- Percentiles time each event on its own and include the timer, about 28 ns at p50.
  "Worst" is mostly the operating system interrupting the process.
- Not measured: cold caches, several cores, network input, or queueing.

## Results

### Throughput and allocations

| Features | Engine | ns/event | events/s | vs planned | allocator calls | events per round |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | planned | 34.6 | 28.91 M | 1.00x | 0 | 1000000 |
| 1 | same engine, evaluate all | 59.0 | 16.94 M | 1.71x | 0 | 1000000 |
| 1 | recompute from history | 54.3 | 18.41 M | 1.57x | 0 | 1000000 |
| 1 | written by hand | 15.4 | 64.80 M | 0.45x | 0 | 1000000 |
| 10 | planned | 45.0 | 22.23 M | 1.00x | 0 | 1000000 |
| 10 | same engine, evaluate all | 101.2 | 9.88 M | 2.25x | 0 | 439840 |
| 10 | recompute from history | 706.6 | 1.42 M | 15.70x | 0 | 58576 |
| 100 | planned | 268.0 | 3.73 M | 1.00x | 0 | 219182 |
| 100 | same engine, evaluate all | 890.1 | 1.12 M | 3.32x | 0 | 67561 |
| 100 | recompute from history | 13354.1 | 0.07 M | 49.83x | 0 | 10000 |
| 1000 | planned | 2488.6 | 0.40 M | 1.00x | 0 | 25798 |
| 1000 | same engine, evaluate all | 8787.6 | 0.11 M | 3.53x | 0 | 10000 |
| 1000 | recompute from history | 137275.5 | 0.01 M | 55.16x | 0 | 10000 |

### Cost by event kind (ns, timed in bulk)

| Features | Engine | book update | trade | feature request |
| ---: | --- | ---: | ---: | ---: |
| 1 | planned | 28.1 | 52.3 | 18.8 |
| 1 | same engine, evaluate all | 56.9 | 58.5 | 40.3 |
| 1 | recompute from history | 50.2 | 43.5 | 39.4 |
| 1 | written by hand | 13.7 | 8.9 | 6.2 |
| 10 | planned | 26.4 | 143.3 | 74.9 |
| 10 | same engine, evaluate all | 80.3 | 159.6 | 85.5 |
| 10 | recompute from history | 808.9 | 718.5 | 792.1 |
| 100 | planned | 27.1 | 1377.8 | 758.3 |
| 100 | same engine, evaluate all | 689.1 | 1927.8 | 784.4 |
| 100 | recompute from history | 13327.6 | 13236.3 | 12759.1 |
| 1000 | planned | 26.3 | 13009.4 | 7495.7 |
| 1000 | same engine, evaluate all | 6576.5 | 19517.2 | 7187.6 |
| 1000 | recompute from history | 137048.1 | 137375.7 | 131736.3 |

### Latency per event (ns, includes the timer)

| Features | Engine | p50 | p95 | p99 | worst |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | planned | 69 | 110 | 144 | 47048 |
| 1 | same engine, evaluate all | 99 | 128 | 188 | 51539 |
| 1 | recompute from history | 93 | 115 | 147 | 49603 |
| 1 | written by hand | 51 | 71 | 96 | 47383 |
| 10 | planned | 63 | 210 | 322 | 99219 |
| 10 | same engine, evaluate all | 103 | 215 | 330 | 80914 |
| 10 | recompute from history | 678 | 1301 | 1446 | 85383 |
| 100 | planned | 67 | 1298 | 1960 | 42403 |
| 100 | same engine, evaluate all | 728 | 1906 | 2840 | 44747 |
| 100 | recompute from history | 12881 | 15100 | 27127 | 62399 |
| 1000 | planned | 78 | 11970 | 20993 | 106370 |
| 1000 | same engine, evaluate all | 6541 | 19532 | 30033 | 112039 |
| 1000 | recompute from history | 137334 | 158207 | 170272 | 348005 |

### DRR lead-lag score, one new sample and one score (5 lags)

| Window | running sums, ns | full rescan, ns | ratio | largest difference |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 106 | 576 | 5x | 7e-15 |
| 256 | 97 | 2583 | 27x | 2e-14 |
| 1024 | 96 | 11376 | 119x | 4e-14 |
| 4096 | 94 | 47161 | 502x | 4e-14 |
