"""Circuit state shared across replicas: pooled failures, adopted state, one probe between them."""

import asyncio

import pytest

from app.gateway.breaker_cluster import FAILS, OK, OPEN, PROBE, TRIPPED, ClusterBreakers
from app.gateway.circuit_breaker import RECOVERY_GRACE_SECONDS, BreakerState, CircuitBreaker
from app.gateway.providers import ProviderError
from app.gateway.router import LLMRouter
from app.gateway.schemas import ChatRequest
from app.observability import metrics
from tests.conftest import ScriptedProvider, make_routing

THRESHOLD = 3
COOLDOWN = 30.0


class Clock:
    """One clock for every replica, so a refresh window can be stepped over deliberately."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def tick(self, seconds: float = 1.5) -> None:
        self.now += seconds


class Replica:
    """One API pod: its own in-process breakers, the same Redis as the others."""

    def __init__(self, redis, clock: Clock, provider: ScriptedProvider | None = None):
        self.provider = provider or ScriptedProvider()
        self.cluster = ClusterBreakers(
            redis,
            failure_threshold=THRESHOLD,
            cooldown_seconds=COOLDOWN,
            refresh_seconds=1.0,
            probe_seconds=5.0,
            clock=clock,
        )
        self.router = LLMRouter(
            make_routing(),
            {"fake": self.provider},
            default_timeout=5.0,
            breaker_factory=lambda: CircuitBreaker(THRESHOLD, COOLDOWN, clock=clock),
            sleep=lambda _: asyncio.sleep(0),
            cluster=self.cluster,
        )

    @property
    def primary(self) -> CircuitBreaker:
        return self.router.breakers["primary"]

    async def ask(self, content: str = "hello"):
        return await self.router.complete(
            ChatRequest(model="default", messages=[{"role": "user", "content": content}])
        )


@pytest.fixture
def cluster_of(redis_pair):
    clock = Clock()

    def build(count: int = 2) -> tuple[list[Replica], Clock]:
        return [Replica(redis_pair[0], clock) for _ in range(count)], clock

    return build


async def test_failures_split_across_replicas_still_open_the_circuit(cluster_of):
    """The point of sharing: with one failure each, no replica could ever have opened it alone."""
    (a, b, c), clock = cluster_of(3)
    for replica in (a, b, c):
        replica.provider.always_fail("primary", n=1)

    await a.ask()
    clock.tick()
    await b.ask()
    clock.tick()
    assert [r.provider.calls.count("primary") for r in (a, b)] == [1, 1], "one failure each"
    # Each pod counts what the cluster has seen, not what it has seen: that is the whole mechanism.
    assert b.primary.consecutive_failures == 2
    assert {r.primary.state for r in (a, b)} == {BreakerState.CLOSED}, "still under the threshold"

    await c.ask()  # the third failure anywhere in the cluster

    assert c.primary.state is BreakerState.OPEN
    assert c.provider.calls.count("primary") == 1, "it opened a circuit on one failure of its own"
    clock.tick()
    await a.ask()
    assert a.primary.state is BreakerState.OPEN, "and the others learn it on their next read"


async def test_failures_landing_in_the_same_window_still_add_up(cluster_of):
    """The concurrent case: three pods fail at once, before any of them has re-read the count.

    Each pod's local breaker sees a single failure and stays closed on its own reckoning; the shared
    counter is what notices that the deployment has failed three times.
    """
    (a, b, c), _clock = cluster_of(3)  # the clock never moves here: that is the point
    for replica in (a, b, c):
        await replica.ask()  # a healthy request each: everyone starts from zero
    for replica in (a, b, c):
        replica.provider.always_fail("primary", n=1)

    await a.ask()  # no clock.tick(): all three land inside one refresh window
    await b.ask()
    assert [r.primary.consecutive_failures for r in (a, b)] == [1, 1], "no pod has re-read yet"
    await c.ask()

    assert c.primary.state is BreakerState.OPEN
    assert c.primary.consecutive_failures == THRESHOLD, "opened on the pooled count"


async def test_a_replica_adopts_an_open_circuit_it_never_saw_fail(cluster_of):
    (a, b), clock = cluster_of()
    a.provider.always_fail("primary")
    for _ in range(THRESHOLD):  # a alone trips it
        await a.ask()
        clock.tick()
    assert a.primary.state is BreakerState.OPEN

    await b.ask()  # b has never seen primary fail

    assert b.primary.state is BreakerState.OPEN
    assert b.provider.calls == ["secondary"], "it skipped straight to the fallback"


async def test_a_success_on_one_replica_clears_the_circuit_everywhere(cluster_of, redis_pair):
    (a, b), clock = cluster_of()
    a.provider.always_fail("primary", n=THRESHOLD)
    for _ in range(THRESHOLD):
        await a.ask()
        clock.tick()
    await redis_pair[0].delete(OPEN.format("primary"))  # what the cooldown expiring looks like
    clock.tick()

    await a.ask()  # a probes, and primary answers this time
    assert a.primary.state is BreakerState.CLOSED
    clock.tick()
    await b.ask()

    assert b.primary.state is BreakerState.CLOSED
    assert await redis_pair[0].get(FAILS.format("primary")) is None


async def test_only_one_replica_probes_when_the_cooldown_expires(cluster_of, redis_pair):
    (a, b, c), clock = cluster_of(3)
    a.provider.always_fail("primary")
    for _ in range(THRESHOLD):
        await a.ask()
        clock.tick()
    for replica in (b, c):  # everyone agrees it is open
        await replica.ask()
        clock.tick()
    assert {r.primary.state for r in (a, b, c)} == {BreakerState.OPEN}

    await redis_pair[0].delete(OPEN.format("primary"))  # cooldown over
    clock.tick()
    states = []
    for replica in (b, c):
        await replica.cluster.sync(replica.router.breakers, ["primary"])
        states.append(replica.primary.state)

    assert sorted(s.value for s in states) == ["half_open", "open"], "one probes, one waits"
    assert await redis_pair[0].get(PROBE.format("primary")) == "1"


async def test_a_successful_probe_closes_the_circuit_for_the_others_too(cluster_of, redis_pair):
    """Found on the kind cluster: after the winning probe succeeded, the other pod still held the
    circuit open, saw no open key, and claimed a probe of its own. With more replicas each one
    queued behind the last, serving fallbacks meanwhile, to probe a provider known to be back."""
    (a, b, c), clock = cluster_of(3)
    a.provider.always_fail("primary", n=THRESHOLD)  # then it recovers
    for _ in range(THRESHOLD):
        await a.ask()
        clock.tick()
    for replica in (b, c):
        await replica.ask()
        clock.tick()
    assert {r.primary.state for r in (a, b, c)} == {BreakerState.OPEN}
    await redis_pair[0].delete(OPEN.format("primary"))  # cooldown over
    clock.tick()

    await a.ask()  # a wins the probe, and primary answers
    assert a.primary.state is BreakerState.CLOSED
    clock.tick()
    for replica in (b, c):
        await replica.cluster.sync(replica.router.breakers, ["primary"])

    assert [r.primary.state for r in (b, c)] == [BreakerState.CLOSED] * 2, "told, not re-probed"
    assert await redis_pair[0].get(PROBE.format("primary")) is None, "nobody claimed a probe"
    await b.ask()
    assert b.provider.calls[-1] == "primary"


async def test_a_new_opening_outranks_an_earlier_success(cluster_of, redis_pair):
    """The success marker must not close a circuit that opened again after it."""
    (a, b), clock = cluster_of()
    await a.ask()  # a success: the marker is set
    assert await redis_pair[0].get(OK.format("primary")) == "1"
    a.provider.always_fail("primary")
    for _ in range(THRESHOLD):
        await a.ask()
        clock.tick()

    assert await redis_pair[0].get(OK.format("primary")) is None, "the opening removed it"
    await b.ask()
    assert b.primary.state is BreakerState.OPEN
    await redis_pair[0].delete(OPEN.format("primary"))  # cooldown over, nobody has probed yet
    clock.tick()
    await b.cluster.sync(b.router.breakers, ["primary"])
    assert b.primary.state is BreakerState.HALF_OPEN, "with no success since, b probes"


async def test_a_failed_probe_re_opens_the_circuit_for_everyone(cluster_of, redis_pair):
    (a, b), clock = cluster_of()
    a.provider.always_fail("primary")
    for _ in range(THRESHOLD):
        await a.ask()
        clock.tick()
    await redis_pair[0].delete(OPEN.format("primary"))
    clock.tick()

    await a.ask()  # a claims the probe; primary is still failing

    assert a.primary.state is BreakerState.OPEN
    assert await redis_pair[0].get(OPEN.format("primary")) == "1"
    assert 0 < await redis_pair[0].ttl(OPEN.format("primary")) <= COOLDOWN
    clock.tick()
    await b.ask()
    assert b.primary.state is BreakerState.OPEN


async def test_pooled_failures_expire_so_they_cannot_accumulate_forever(cluster_of, redis_pair):
    (a, _), _ = cluster_of()
    a.provider.always_fail("primary", n=1)

    await a.ask()

    ttl = await redis_pair[0].ttl(FAILS.format("primary"))
    assert 0 < ttl <= 60, "a failure from an idle hour ago must not count toward the threshold"


async def test_the_shared_state_is_read_once_per_refresh_window(cluster_of, redis_pair):
    (a, _), clock = cluster_of()
    reads = 0
    real = redis_pair[0].pipeline

    def counting(*args, **kwargs):
        """Count pipelines that read state; a success writes through one too."""
        pipe = real(*args, **kwargs)
        get, execute, queued = pipe.get, pipe.execute, []

        def counting_get(*a, **kw):
            queued.append("get")
            return get(*a, **kw)

        async def counting_execute(*a, **kw):
            nonlocal reads
            reads += bool(queued)
            return await execute(*a, **kw)

        pipe.get, pipe.execute = counting_get, counting_execute
        return pipe

    redis_pair[0].pipeline = counting

    for _ in range(5):
        await a.ask()  # five requests inside one window
    assert reads == 1, "one pipelined read, not one per request"

    clock.tick()
    await a.ask()
    assert reads == 2


async def test_an_unreachable_redis_leaves_the_local_breakers_in_charge(cluster_of):
    (a, _), clock = cluster_of()

    async def broken(*_args, **_kwargs):
        raise ConnectionError("redis gone")

    a.cluster._redis.pipeline = lambda *_a, **_k: (_ for _ in ()).throw(ConnectionError("gone"))
    a.cluster._redis.set = broken
    a.cluster._redis.delete = broken
    a.provider.always_fail("primary")

    for _ in range(THRESHOLD):  # exactly the behaviour from before any sharing existed
        await a.ask()
        clock.tick()

    assert a.primary.state is BreakerState.OPEN, "it still protects this replica"


async def test_a_deployment_this_replica_has_no_breaker_for_is_skipped(cluster_of):
    (a, _), _ = cluster_of()

    await a.cluster.sync(a.router.breakers, ["primary", "not-here"])  # must not raise

    assert "not-here" not in a.router.breakers


async def test_a_probe_is_taken_rather_than_missed_when_redis_cannot_answer(cluster_of, redis_pair):
    """Recovery must not depend on Redis: better two probes than a circuit that never closes."""
    (a, _), clock = cluster_of()
    a.provider.always_fail("primary")
    for _ in range(THRESHOLD):
        await a.ask()
        clock.tick()
    await redis_pair[0].delete(OPEN.format("primary"))

    async def broken(*_args, **_kwargs):
        raise ConnectionError("redis gone")

    a.cluster._redis.set = broken
    clock.tick()
    await a.cluster.sync(a.router.breakers, ["primary"])

    assert a.primary.state is BreakerState.HALF_OPEN


async def test_the_admin_view_survives_an_unreadable_redis(cluster_of):
    (a, _), _ = cluster_of()

    def broken(*_args, **_kwargs):
        raise ConnectionError("redis gone")

    a.cluster._redis.pipeline = broken

    assert await a.cluster.states(["primary"]) == {}


async def test_the_admin_view_reports_what_the_cluster_holds(cluster_of):
    (a, _), clock = cluster_of()
    a.provider.always_fail("primary")
    for _ in range(THRESHOLD):
        await a.ask()
        clock.tick()

    shared = await a.cluster.states(["primary", "secondary"])

    assert shared["primary"]["open"] is True
    assert 0 < shared["primary"]["cooldown_remaining_s"] <= COOLDOWN
    assert shared["secondary"] == {
        "open": False,
        "cooldown_remaining_s": 0,
        "pooled_failures": 0,
    }


# ------------------------------------------------- the open-circuit gauge, at scrape time


@pytest.fixture
def gauge():
    """The gauge without the series other tests left in it, and a scrape to read it through.

    The registry belongs to the process, so every Replica here writes to the same one. A test that
    needs a pod's own stale value puts it back with `set` first.
    """
    metrics.BREAKER_OPEN.clear()

    async def scrape(replica: Replica, within: float = 2.0) -> dict[str, float]:
        await replica.router.refresh_metrics(within=within)
        return {
            sample.labels["deployment"]: sample.value
            for family in metrics.BREAKER_OPEN.collect()
            for sample in family.samples
        }

    yield scrape
    metrics.BREAKER_OPEN.clear()


async def open_circuit(replica: Replica, clock: Clock) -> None:
    replica.provider.always_fail("primary", n=THRESHOLD)  # then it recovers
    for _ in range(THRESHOLD):
        await replica.ask()
        clock.tick()
    assert replica.primary.state is BreakerState.OPEN


async def test_an_idle_replica_reports_a_recovery_it_took_no_part_in(cluster_of, redis_pair, gauge):
    """Found on the kind cluster: a pod started by the HPA in an outage served one request, got no
    more, and exported 1 for good. The alert was still firing minutes after the recovery."""
    (a, b), clock = cluster_of()
    await open_circuit(b, clock)
    await a.ask()  # a adopts the open circuit, and this is the last request it ever gets
    assert a.primary.state is BreakerState.OPEN
    assert (await gauge(a))["primary"] == 1
    await redis_pair[0].delete(OPEN.format("primary"))  # cooldown over
    clock.tick()

    await b.ask()  # b probes, and primary answers
    assert b.primary.state is BreakerState.CLOSED
    metrics.BREAKER_OPEN.labels("primary").set(1)  # what a's own process still holds

    assert (await gauge(a))["primary"] == 0


async def test_a_scrape_claims_no_probe_and_moves_no_breaker(cluster_of, redis_pair, gauge):
    (a, b), clock = cluster_of()
    await open_circuit(a, clock)
    await redis_pair[0].delete(OPEN.format("primary"))  # cooldown over: a sync would now claim it
    clock.tick()

    await gauge(a)

    assert await redis_pair[0].get(PROBE.format("primary")) is None
    assert a.primary.state is BreakerState.OPEN
    await a.ask()  # the scrape did not use up the refresh window either: a probes at once
    assert a.provider.calls[-1] == "primary"
    assert a.primary.state is BreakerState.CLOSED
    assert b.provider.calls == []


async def test_the_gauge_holds_while_a_probe_is_pending(cluster_of, redis_pair, gauge):
    """The alert waits for two minutes of open circuit. The open key is gone from the end of each
    cooldown until the next probe has failed, which takes 30 s if the provider hangs, so a gauge
    that followed only that key would restart the wait every time and never alert."""
    (a, b), clock = cluster_of()
    await open_circuit(a, clock)
    await redis_pair[0].delete(OPEN.format("primary"))
    clock.tick()
    seen = {}

    async def scraped_while_the_probe_hangs():
        seen["a"], seen["b"] = await gauge(a), await gauge(b)

    a.provider.script("primary", scraped_while_the_probe_hangs)
    await a.ask()

    assert [seen[pod]["primary"] for pod in ("a", "b")] == [1, 1]
    assert (await gauge(b))["primary"] == 0, "and the probe's success ends it"


async def test_a_circuit_nobody_tries_again_stops_counting_as_open(cluster_of, redis_pair, gauge):
    """Without traffic there is no probe, so no success either: the alert must still end."""
    (a, _), clock = cluster_of()
    await open_circuit(a, clock)

    ttl = await redis_pair[0].ttl(TRIPPED.format("primary"))
    assert COOLDOWN < ttl <= COOLDOWN + RECOVERY_GRACE_SECONDS
    await redis_pair[0].delete(OPEN.format("primary"), TRIPPED.format("primary"))  # both expired

    assert (await gauge(a))["primary"] == 0


async def test_an_open_circuit_from_a_replica_without_the_tripped_key_counts(
    cluster_of, redis_pair, gauge
):
    (a, _), _ = cluster_of()
    await a.ask()
    await redis_pair[0].set(OPEN.format("primary"), "1", ex=30)  # a pod still on 0.3.3

    assert (await gauge(a))["primary"] == 1


async def test_a_scrape_adds_no_deployment_this_replica_never_reported(cluster_of, gauge):
    (a, b), clock = cluster_of()
    assert await gauge(a) == {}, "a fresh pod exports nothing"

    await open_circuit(b, clock)

    assert await gauge(a) == {"primary": 1, "secondary": 0}, "and never 'local', which had no call"


@pytest.mark.parametrize("failure", ["refused", "hangs"])
async def test_without_redis_the_gauge_follows_the_local_breaker(cluster_of, gauge, failure):
    (a, _), clock = cluster_of()
    await open_circuit(a, clock)

    class Pipeline:
        def exists(self, *_keys):
            pass

        async def execute(self):
            if failure == "hangs":
                await asyncio.Event().wait()
            raise ConnectionError("redis gone")

    a.cluster._redis.pipeline = lambda **_: Pipeline()

    assert (await gauge(a, within=0.05))["primary"] == 1
    clock.tick(COOLDOWN + RECOVERY_GRACE_SECONDS)
    assert (await gauge(a, within=0.05))["primary"] == 0, "a guess that old is no reason to alert"


async def test_without_sharing_the_gauge_follows_the_local_breaker(cluster_of, gauge):
    (a, _), clock = cluster_of()
    a.router.cluster = None
    await open_circuit(a, clock)
    assert (await gauge(a))["primary"] == 1

    clock.tick(COOLDOWN)
    assert a.primary.state is BreakerState.HALF_OPEN
    assert (await gauge(a))["primary"] == 1, "a finished cooldown is not a recovery"

    await a.ask()
    metrics.BREAKER_OPEN.labels("primary").set(1)
    assert (await gauge(a))["primary"] == 0


async def test_a_client_error_clears_the_pooled_failures(cluster_of, redis_pair):
    # A 400 is the request's fault, not the provider's: it must not leave failures behind that
    # push an otherwise healthy deployment over the threshold later.
    (a, _), _ = cluster_of()
    a.provider.script("primary", ProviderError("blip", retryable=True, status_code=503))
    await a.ask()
    assert await redis_pair[0].get(FAILS.format("primary")) == "1"

    a.provider.script("primary", ProviderError("bad prompt", retryable=False, status_code=400))
    with pytest.raises(Exception, match="bad prompt"):
        await a.ask()

    assert await redis_pair[0].get(FAILS.format("primary")) is None
