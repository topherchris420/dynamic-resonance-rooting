# Architecture

Part 1 describes Flex Model as far as Jane Street's article publishes it. Part 2
walks through its execution order. Part 3 describes the engine in this
directory, which is an independent implementation. Tags like [D4] point to the
row in [EVIDENCE.md](EVIDENCE.md) that supports a statement.

## 1. What is published about Flex Model

**Purpose.** It turns a stream of market events into vectors of numbers for
models [D1]. Models can use hundreds or thousands of features, and many need
updating on every event [D2].

**Two halves per feature.** A *handler* runs when an event arrives and updates
the feature's state. An *eval* function runs when someone needs the value and
computes it from inputs and state [D3]. Handlers must see every event; evals need
not [D4]. A stateless feature such as the mid has only an eval [D5].

**Fixed graph.** The graph cannot change while it runs. That is the price paid
for keeping history inside it [D6].

**Subscriptions.** A feature has one handler for each kind of event it cares
about, and declares which values it reads [D7]. The planner matches event names
only and does not know what an event represents, so new kinds can be added
outside the core [D8].

**Planner.** At startup it produces, for each event kind, an ordered list of
evals and handlers. The event kind decides which handlers are in the list. The
values they read decide the order [D9]. Only what is needed goes in [D10].

**No cutoffs.** The plan runs in order with no "did this change?" checks [D11].

**History.** The example feature keeps its last N differences in a fixed array
that it overwrites in a circle, with a running sum beside it [D12].

**Composition.** Features are built from nodes, and nodes combine [D13]. Trade
logic is just another feature that declares what it reads [D14].

**Memory.** Allocation happens at startup. The event path reads and writes
preallocated memory, enforced by compiler annotations and tests [D15].

**Execution.** The plan is an array of closures, one indirect call per step.
Generating one straight-line function is described as an experiment [D16].

## 2. Execution order, step by step

The article publishes this plan for "average of trade price minus mid over the
last 10 trades" [O1]:

| When | Steps |
| --- | --- |
| order book update | `book` handle |
| trade | `mid` eval, then `recent_trade_vs_mid` handle |
| the model asks for features | `recent_trade_vs_mid` eval |

`event-plan example` runs the same feature on the events below. The last column
is the feature's state afterwards.

| # | Event | Steps run | Pushed | Differences held |
| ---: | --- | --- | ---: | --- |
| 1 | bid 100 appears | book handle | | |
| 2 | ask 102 appears | book handle | | |
| 3 | bid 90 appears, mid still 101 | book handle | | |
| 4 | trade at 100 | mid eval → 101, feature handle | −1 | −1 |
| 5 | trade at 100 again | mid eval → 101, feature handle | −1 | −1, −1 |
| 6 | trade at 101 | mid eval → 101, feature handle | 0 | −1, −1, 0 |
| 7 | model asks | feature eval → −2/3 | | −1, −1, 0 |

### Order book update

*Evaluated before the handler: nothing.* `book`'s handler needs only the event.
The mid may well have moved, but nobody reads it now, so it is not computed. Book
updates usually far outnumber trades, so this is where the plan saves most. The
article says so directly: no values are needed yet, and no other handlers
care [D17].

### Trade, including a repeated identical trade

*Evaluated before the handler: `mid`.* The feature's handler reads it. It has to
be evaluated now, because the feature wants the mid **at this trade**, and the
next book update destroys it.

A second trade at 100 is a second event carrying the same value. The plan has no
place where the two are compared, so the same two steps run and −1 is pushed
twice. A system built around current values can lose the second trade in two ways,
and the article describes both [D18]:

| Prices 100, 100, 101 | History |
| --- | --- |
| Handler sees every event | 100, 100, 101 |
| Cutoff: an unchanged input stops the update | 100, 101 |
| Coalescing: recompute once, after all three | 101 |

`cutoffs_and_coalescing_lose_the_history_that_handlers_keep` runs all three. The
two losing rows use a small Rust model of those rules, not Incremental itself
[R3].

### Feature request

*Evaluated: only `recent_trade_vs_mid`,* the average of what is already held. The
mid is **not** evaluated, even though this feature's handler reads it. So a
handler's reads and an eval's reads must be separate sets, at least in effect
[I1]. A request changes no state [I2].

### Why this order is forced

Two rules give every published plan: a handler is in a plan only if its node
subscribes to that event, and anything it reads is brought up to date just before
it. The article leaves open the order of steps that do not depend on each other
[U3].

## 3. The engine in this directory

```
declare nodes ──► Graph::build ──► Engine
                  check names, types, cycles     one step list per event kind
                  sort by dependency             one step list per feature vector
                  drop what nobody uses          state and values, preallocated
                  compile the step lists
```

| Concept | Here |
| --- | --- |
| Event kind | `EventKind<P>`: a name plus a payload type the engine never inspects |
| Handler, eval | `Handle<P>::handle(&mut self, …)`, `Eval::eval(&self, …)` |
| Registry | `Graph`: unique names; reads are given by name |
| Plan | `Box<[Step]>`; a step is a function pointer, a node and its read slots |
| History | `Ring`, a fixed array; `RollingMean` adds the running sum |
| Replay | `session::Session` with a text record format and a digest |

`eval` takes `&self`, so an eval cannot record history unless its author goes out
of their way with interior mutability. Computing a value more or less often
therefore does not change results.

### Decisions the article does not settle

Each of these was made here. None is a claim about Flex Model.

| Question | Choice here | Why |
| --- | --- | --- |
| Handler reads and eval reads | Declared separately | The published plans need it [I1] |
| Reading a node with no eval, like `book` | `state(…)`: orders the steps, runs no eval | The published trade plan reads `book` with no step for it [I3] |
| A node both handles an event and is read during it | Handle first, then eval | Readers see the state after the event |
| A value read twice in one plan | Evaluated once | Evals are pure |
| Unrelated steps | Declaration order | Deterministic |
| Cycles | Rejected at build, with the path in the error | An order must exist |
| Unused nodes | Dropped, and listed by `Engine::pruned` | They should cost nothing |
| Part-filled history | Average what is there; no value when empty | The article's sample says it ignores this case |
| Missing or stale input | NaN means "not available"; a history skips it | One bad value must not poison a running sum |
| Rounding in running sums | Re-add the buffer once per lap | Keeps error bounded over a long session |
| Handlers that emit events | Not supported | Not described |

### Order inside one plan

Nodes are stored in dependency order, so everything a node reads sits at a lower
index. The executor relies on it: `split_at_mut` hands a handler its own node
mutably and everything below it immutably, and the crate forbids `unsafe`.

For each node in that order, the planner emits the handler if the node subscribes
to this event, then the eval if something in this plan reads the value. A value is
never left over from an earlier event: whatever reads it causes it to be
evaluated in the same plan.

### Lead–lag node

`lead_lag` is DRR's rooting score (largest absolute correlation over lags 1…L) as
a feature. The batch scorer rescans the window for each score. The node keeps
running sums, so each sample costs O(L) whatever the window. It restarts the
window at a gap in time or an unavailable sample, because a lag counted in samples
means nothing across a gap. Running sums lose precision when a series goes almost
quiet after large moves; the node notices and rescans. It gives scores, not
significance; for that use the Python package.
