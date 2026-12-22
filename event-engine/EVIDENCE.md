# Evidence ledger

Every conclusion, and what it rests on.

| Class | Meaning |
| --- | --- |
| **Observed** | Seen directly in a public artifact or a tool's output |
| **Documented** | Stated in Jane Street's article |
| **Reproduced** | Shown by running code **in this repository**. It proves the mechanism behaves this way, not that Flex Model is built this way |
| **Inferred** | Follows from observed or documented facts, but nobody states it |
| **Unknown** | Public sources do not settle it |

**No Flex Model source, binary, configuration or runtime trace was available, so
nothing about the running system is classed as Observed.**

## Sources

| Source | What was used | Identity |
| --- | --- | --- |
| [Flex Model article](https://blog.janestreet.com/flex-model-an-event-driven-feature-engineering-system/) | The full text, dated Oct 13, 2026. The work used a copy supplied by the repository owner, later compared with the live page: the wording is identical | Page fetched 2026-12-22, SHA-256 `de1f5dde9c3a36bd946fb7e0726f8ccc16523c158319262a31c883a783b333a1` |
| [Incremental](https://github.com/janestreet/incremental) (MIT) | Source read, not run | commit `371fc83a75dc691e135d36c6d3cf25aadcbf3acc` |
| OxCaml | **Not examined.** Statements about it come from the article only | |
| [Reverse Engineer Anything](https://github.com/morluto/rea) (MIT) | npm package `rea-agents` 7.2.0, run as a local MCP server | repository read at commit `a3da1aea1a9efd6a36a3e32bf1662e5321aae74a` |

## Inventory

| Artifact | Kind | Is it Flex Model? |
| --- | --- | --- |
| Three-line composition snippet | Code in the article | Illustration; introduced as "roughly like this" |
| `recent_prices_average` | Code in the article | No. Shows Incremental misused on purpose |
| `Recent_trade_vs_mid` module | Code in the article | Illustration; introduced as "something like this", and marked simplified |
| Early engine function with comment | Code in the article | An excerpt "lightly edited", from the engine since replaced |
| Three-event plan | Text in the article | An example of the planner's output, not code |
| Incremental | Public repository | No. A separate library Flex Model chose not to use |
| `/static/js/main.js` (240 KB) and three inline scripts | Website code | No. jQuery, menus, site search, cookie consent and analytics |
| `main.css`, `grid.css`, fonts, logos | Website code | No |
| `featimg.png` | Header illustration | No. Pipes linking an order book, a wheel and a column of numbers over Hong Kong; it carries no technical claim |
| Flex Model source or binary | | None linked from the article or its scripts |

## Ledger

### Observed

| ID | Finding | Where |
| --- | --- | --- |
| O1 | The article prints a plan for its example: book update → `book` handle; trade → `mid` eval, `recent_trade_vs_mid` handle; request → `recent_trade_vs_mid` eval | Plan example in the article |
| O2 | The sample handler takes the trade price and the mid, updates a sum, overwrites one array slot and advances an index modulo the length. The sample eval divides the sum by the array length | `Recent_trade_vs_mid` in the article |
| O3 | The early engine handled then evaluated each feature in turn, in three fixed groups, before the trade logic | Early engine excerpt in the article |
| O4 | Incremental's default cutoff is physical equality | `src/node.ml:505` |
| O5 | Incremental applies the cutoff when a node's new value is stored, before telling its dependents | `src/state.ml:984` |
| O6 | Setting an Incremental variable twice before stabilizing overwrites the value and queues the node once | `src/state.ml:1276` |
| O7 | Incremental can change its graph while running, so it checks for cycles when an edge is added | `src/adjust_heights_heap.ml:142` |
| O8 | Incremental's `src` directory contains neither `zero_alloc` nor `float#`. The article's use of them is about Flex Model and must not be read as describing Incremental | Text search |

### Documented

Quotations are from the article.

| ID | Claim | Quotation |
| --- | --- | --- |
| D1 | It turns events into feature vectors | “a feature engineering framework that turns market events into vectors of numbers” |
| D2 | Hundreds or thousands of features, often updated on every event | “Many of them need to be updated on every event.” |
| D3 | Handler updates state; eval computes the value when needed | “The handler runs when an event arrives, and updates a node’s state.” |
| D4 | Handlers see every event; evals need not | “handlers have to see every event to keep the state right, eval functions don’t” |
| D5 | Stateless nodes have only an eval | “stateless features like mid need only an eval function” |
| D6 | The graph is fixed while running, in exchange for history | “It gives up the ability to change the graph while it’s running” |
| D7 | One handler per event kind, plus declared reads | “Now a feature has one handler for each event it cares about.” |
| D8 | The planner does not interpret events | “doesn’t need to know what an event represents” |
| D9 | Event kind selects handlers; reads decide order | “anything a feature reads has to be computed first” |
| D10 | Plans hold only what is needed | “the plan only contains what’s actually needed” |
| D11 | No cutoffs, on purpose | “without considering any cutoffs” |
| D12 | History is a buffer held as the feature's state | “That buffer is the feature’s state.” |
| D13 | Features are built by composing nodes | “researchers mostly combine existing nodes” |
| D14 | Trade logic is an ordinary feature | “the trade logic is now just another feature that declares what it reads” |
| D15 | Startup-only allocation, checked by compiler and tests | “tests fail if the hot path allocates” |
| D16 | Plan runs as closures; generated code is an experiment | “the plan runs as an array of closures, so each step is an indirect call” |
| D17 | Nothing is evaluated on a book update | “No values are needed yet, and no other handlers care.” |
| D18 | Cutoffs and coalescing lose trades in a naive Incremental version | “the second trade would never make it into the buffer” |
| D19 | That is a misuse of Incremental, not a defect in it | “this isn’t how Incremental is meant to be used” |
| D20 | Live and historical runs share feature code | “The same feature code ran live and in historical mode” |
| D21 | Most values are floats, and early versions supported only floats | “early versions supported nothing else” |
| D22 | Unboxed floats helped tail latency in one replay | “Tail latency dropped about 25% in one of our test replays” |

D20 is written about the early engine. That it still holds is likely, but the
article does not repeat it for the rebuilt one.

### Reproduced

| ID | Result | How |
| --- | --- | --- |
| R1 | A planner using only subscriptions and declared reads produces the published plan exactly | `plan_matches_the_published_example` |
| R2 | Identical consecutive trades each enter the history | `identical_trades_each_enter_the_history` |
| R3 | For trades 100, 100, 101 a cutoff keeps 100, 101 and coalescing keeps 101. This is a small Rust model of rules O4 to O6, **not a run of Incremental** | `cutoffs_and_coalescing_lose_the_history_that_handlers_keep` |
| R4 | The mid used is the one at each trade | `the_mid_is_the_one_at_each_trade` |
| R5 | A new event kind needs no engine change | `a_new_event_needs_no_change_to_the_engine` |
| R6 | A ring overwrites its oldest entry and stays in order after wrapping | `ring_overwrites_the_oldest_and_keeps_order` |
| R7 | Cycles are rejected and named | `cycles_are_rejected_and_named` |
| R8 | Stale and missing inputs become "not available" without corrupting later values | `a_quiet_feed_makes_its_values_unavailable`, `an_unavailable_input_does_not_poison_later_values` |
| R9 | Replays agree bit for bit, reordering is detected, and extra requests change nothing | `replays_agree_bit_for_bit`, `the_digest_notices_reordering`, `asking_for_features_does_not_change_them` |
| R10 | Random graphs give ordered plans with no missing, extra or repeated steps | `random_plans_are_ordered_minimal_and_free_of_repeats` |
| R11 | The engine agrees with an independent recompute-everything version on random streams | `engine_matches_a_full_recompute_on_random_streams` |
| R12 | No allocator calls after startup | `all_allocation_happens_at_startup`, and R13 |
| R13 | In the release binary, no allocator function is reachable from the event path | REA disassembly, below |
| R14 | Work on a book update does not grow with the number of features that ignore it | [BENCHMARKS.md](BENCHMARKS.md) |

Ten deliberate faults were put into copies of the engine, one at a time: wrong
step order, dropped transitive reads, no pruning of evals, a cutoff on repeated
values, a sum that never subtracts, no per-lap rebuild, a late wrap, no
staleness, an unnoticed gap, and one allocation per event. The tests caught all
ten.

### Inferred

| ID | Inference | Basis |
| --- | --- | --- |
| I1 | The planner treats a handler's reads and an eval's reads differently | `mid` is evaluated before the handler but absent from the request plan (O1), which prints only what is needed (D10) |
| I2 | A request changes no feature state | Evals compute from state (D3), and the sample eval only reads (O2) |
| I3 | A node's state can be read without an eval step | `mid` needs the book, and the trade plan has no step for `book` (O1) |
| I4 | Dependencies must form an acyclic graph | An order that computes reads first (D9) exists only then |
| I5 | Within one event a node handles before it is evaluated for readers | The early engine did so (O3). Not shown for the rebuilt one |
| I6 | The mid used for a trade reflects book updates delivered before that trade, not after | Handlers run as events arrive (D3) and no event in the example is deferred |

### Unknown

| ID | Open question |
| --- | --- |
| U1 | Actual latency, throughput and hardware. Only a relative figure is published (D22) |
| U2 | What happens when a graph has a cycle, a missing name or a duplicate |
| U3 | The order of steps that do not depend on each other |
| U4 | Whether a value read by several nodes is evaluated once per plan |
| U5 | How a part-filled buffer behaves. The sample says it ignores this |
| U6 | How stale or missing inputs are represented |
| U7 | Whether running sums are ever corrected for rounding |
| U8 | Whether a handler can emit further events, and in what order they run |
| U9 | How simultaneous events from different feeds are ordered |
| U10 | The configuration format, the registration interface and real type signatures |
| U11 | How values that are not floats are stored today |
| U12 | Threads, process layout and memory placement |
| U13 | How orders are sent by "trade logic as a feature" |
| U14 | How much cutoffs would cost. The article gives a reason (D11), not a measurement, and it was not tested here |
| U15 | Whether generated straight-line plans are in use, and what they gain |

## What REA contributed

REA was **not** registered as an MCP server in this session. The published
package was installed in a temporary directory and its server started over
standard input and output. It reported version 7.2.0 and 288 tools. No
disassembler backend such as Ghidra was configured, so its GNU `objdump` tool was
used.

No public Flex Model binary was found, so REA was used on **this**
engine's release build (SHA-256
`e220a269248243cc72f6a66e6e18d5348d8c0791bd87fd5ec5477cf613e2b78f`):

| Tool | Result | Evidence ID |
| --- | --- | --- |
| `inspect_rust_binary` | rustc commit `2d8144b7`, matching the installed compiler | `ev_0838eb8c87dc…` |
| `inspect_elf_dependencies` | Links only `libgcc_s`, `libc` and the loader | `ev_d1139034cd74…` |
| `inspect_with_objdump` on the executor | One indirect call per step in the loop | `ev_ff23d76f40b1…` |
| `inspect_with_objdump` on every handler and eval | No direct call to an allocator | 14 records |

A script followed every direct call from those 15 functions. It reached 19
functions and one library routine, `memset`. None allocates. Calls that only lead
to a panic were left out, since a panic ends the run. The script used `nm` and
`readelf` to resolve names, so this result is REA's disassembly plus that step.

REA's website tools were run on the live article in a local browser:

| Tool | Result | Evidence ID |
| --- | --- | --- |
| `inspect_web_page` | Captured the page and its scripts | `ev_a1bfcab0e5d4…` |
| `analyze_web_bundle` | All 4 scripts parsed: no routes and no confirmed endpoints. REA marks this analysis partial | `ev_7174b3ac676c…` |

Two outside hosts stayed blocked, Google Tag Manager and a web-font service, so
their files were not examined.
