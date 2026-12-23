# Shared circuit breaker, on two real pods

[`app/gateway/breaker_cluster.py`](../app/gateway/breaker_cluster.py) keeps the API replicas'
circuit breakers in agreement through Redis. Its unit tests run every replica in one process
against fakeredis; this is the same behaviour checked on the kind cluster, with two API pods and
the real Redis, by [`breaker_check.py`](breaker_check.py). It found one thing the unit tests could
not, which is now fixed.

**Setup.** kind on Podman, one node, 2 API pods (the HPA's minimum), the defaults: a circuit opens
after 3 failures, cools down for 30 s, replicas re-read the shared state at most once a second, and
a probe claim lasts 5 s. `mock-primary` is made to fail every call with fault injection
(`PUT /v1/admin/faults/mock-primary`), so the `mock` route falls back to `mock-secondary`. The
harness runs in the worker pod and sends each request to a chosen pod by IP, with the semantic
cache bypassed so every request reaches a provider. Evidence per pod: the attempts each response
reports, `GET /v1/admin/providers`, and the breaker counters in `/metrics`. The admin view is not
read during the probe window, because reading it syncs the pod and can claim the probe.

## What it showed

| | before the fix | after the fix | sharing off |
|---|---|---|---|
| 3 failures, on pods A, B, A | both pods open, 29 s of cooldown left | same | **neither opens**: A counts 2, B counts 1 |
| A's own 3rd failure | | | only A opens; B still calls `mock-primary` |
| 75 s of traffic, fault on (182 requests) | only pod B probes, once per cooldown (39.0 s, 70.7 s); A skips all 91 | only pod A probes (38.1 s, 69.0 s); B skips all 93 | |
| fault cleared | B's probe succeeds 16.7 s later; **A then probes too**, 0.4 s after | B's probe succeeds 15.7 s later; **A adopts the closed circuit**, 0.4 s after | |
| probes in total | 4 (one redundant) | 3, one per cooldown | |
| counters, pod A / pod B | claimed 1 / adopted open 1, claimed 3 | adopted closed 1, claimed 2 / adopted open 1, claimed 1 | |

- **Pooling works.** Neither pod saw three failures; together they did, and both skipped
  `mock-primary` from then on. The pod that never opened the circuit adopted it (`adoptions:open`).
- **One probe per cooldown while the provider is down.** The failed probe re-opened the circuit
  before the other pod's next read, so it never even saw the gap: its `probes:yielded` stayed at 0.
- **Recovery waits out the rest of the cooldown** (15–17 s here, since the last probe had just
  failed). That is the design: nothing probes a deployment while its circuit is open.
- **With `NEXUSGATE_BREAKER_SHARED=false` each pod is on its own again**, and the admin view
  reports no shared state.

## The fix

When the winning probe succeeded, the other pod still held the circuit open. A success deletes
the shared keys, and on its own that looks exactly like a cooldown that expired with nobody
probing yet, so the other pod claimed a probe of its own. The module's documentation said the
others "stay open until the next refresh tells them the answer", but nothing in Redis could tell
them. With two pods the cost was one extra probe and 0.4 s. With more it grows: each replica waits
for the one before it to finish probing, serves fallbacks meanwhile, then probes a provider already
known to be back.

Now a success also leaves `breaker:ok:<deployment>` (expiring after one cooldown) and an opening
removes it, so a replica still holding the circuit open adopts it closed instead of probing. A new
opening outranks an earlier success, and a replica idle for longer than a cooldown simply probes
for itself, as before. It still costs one Redis round trip per success. Two unit tests in
[`test_breaker_cluster.py`](../tests/unit/test_breaker_cluster.py) failed before the change; the
cluster run after it shows `adoptions:closed` where the extra probe used to be.

**Not measured here:** more than two replicas, where the fix matters most (the queueing above is
reasoned from the code, not timed), and real providers, whose probes take longer than the mock's.
