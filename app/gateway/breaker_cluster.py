"""Circuit-breaker state shared by every API replica.

The in-process breakers (``app/gateway/circuit_breaker.py``) are still the hot path: the decision to
skip a deployment is a dictionary lookup, not a Redis round-trip. What this adds is agreement. With
two replicas and a failure threshold of 3, a provider failing every other request has each replica
counting 2 failures and neither opening its circuit, while six users get errors. Pooled, the third
failure opens it for everyone.

Five keys per deployment, all of which expire on their own so nothing has to be cleaned up:

    breaker:fails:<dep>   failures counted across replicas, within a window
    breaker:open:<dep>    exists while the circuit is open; its TTL *is* the cooldown
    breaker:probe:<dep>   the right to send the one probe request after a cooldown
    breaker:ok:<dep>      set by a success, removed by an opening: the circuit closed since it
                          last opened, for replicas still holding it open
    breaker:tripped:<dep> set by an opening, removed by a success, and outlives the cooldown: what
                          the open-circuit gauge reports, never read to route a request

Each replica reads the open and failure keys at most once per ``refresh_seconds`` (one pipelined
read covering the whole chain, the same trade as the fault table), and writes only when a request
succeeds or fails.

**When the cooldown expires, one replica probes, not all of them.** Whoever wins ``SET NX`` on the
probe key moves its local breaker to half-open and sends the request; the others stay open until the
next refresh tells them the answer. Without that, every replica would probe a provider that is
probably still down. A failed probe re-opens the circuit (the open key); a successful one leaves the
ok key, and the others close on it. That key matters: a success deletes the other three, which on
its own looks exactly like a cooldown that expired with nobody probing yet, so each replica used to
claim a probe of its own, one after another, while serving fallbacks (found on the kind cluster).

**The gauge reads the tripped key, not just the open key.** ``nexusgate_circuit_open`` is refreshed
when Prometheus scrapes, because a replica that goes idle in an outage gets no request to correct
it, and its stale 1 kept the alert firing after recovery (found on the kind cluster). The open key
alone would break the alert the other way: it is gone from the end of each cooldown until the next
probe has failed, 30 s or more with a provider that hangs, so an alert that waits for two minutes of
open circuit would start over every time.

**Redis is never in the way of a request.** Every call here is best-effort: if Redis cannot be
reached the local breakers keep their own counts and timers, which is exactly how the gateway
behaved before any of this existed — per-replica circuit breaking, no sharing.
"""

import asyncio
import logging
import time
from collections.abc import Callable, Iterable, Mapping

from redis.asyncio import Redis

from app.gateway.circuit_breaker import RECOVERY_GRACE_SECONDS, BreakerState, CircuitBreaker
from app.observability import metrics

log = logging.getLogger(__name__)

FAILS = "breaker:fails:{}"
OPEN = "breaker:open:{}"
PROBE = "breaker:probe:{}"
OK = "breaker:ok:{}"
TRIPPED = "breaker:tripped:{}"


class ClusterBreakers:
    def __init__(
        self,
        redis: Redis,
        *,
        failure_threshold: int,
        cooldown_seconds: float,
        failure_window_seconds: float = 60.0,
        refresh_seconds: float = 1.0,
        probe_seconds: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._redis = redis
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self.failure_window_seconds = failure_window_seconds
        self._refresh = refresh_seconds
        self._probe_seconds = probe_seconds
        self._clock = clock
        self._synced_at = float("-inf")

    # ------------------------------------------------------------------ reading

    async def sync(self, breakers: Mapping[str, CircuitBreaker], names: Iterable[str]) -> None:
        """Bring these deployments' local breakers in line with what the cluster knows."""
        now = self._clock()
        if now - self._synced_at < self._refresh:
            return
        self._synced_at = now
        names = list(names)
        try:
            pipe = self._redis.pipeline(transaction=False)
            for name in names:
                pipe.get(OPEN.format(name))
                pipe.get(FAILS.format(name))
                pipe.get(OK.format(name))
            results = await pipe.execute()
        except Exception:
            # Keep the local state and its own timers: per-replica breaking, as before.
            log.warning("could not read shared breaker state; using local only", exc_info=True)
            return

        rows = zip(names, results[::3], results[1::3], results[2::3], strict=True)
        for name, open_flag, fails, ok in rows:
            breaker = breakers.get(name)
            if breaker is None:
                continue
            if open_flag:
                await self._adopt_open(name, breaker)
            elif ok and breaker.state is not BreakerState.CLOSED:
                # Another replica's request succeeded since the circuit last opened.
                self._adopt_closed(name, breaker, int(fails or 0))
            elif breaker.state is BreakerState.OPEN:
                # The cooldown has expired cluster-wide. One replica probes; the rest wait.
                await self._claim_probe(name, breaker)
            elif fails is not None:
                breaker.adopt(state=breaker.state, consecutive_failures=int(fails))

    async def _adopt_open(self, name: str, breaker: CircuitBreaker) -> None:
        if breaker.state is not BreakerState.OPEN:
            metrics.BREAKER_ADOPTIONS.labels(name, "open").inc()
            log.info("adopting an open circuit from another replica", extra={"deployment": name})
        # Re-stamping the local timer on every refresh keeps this replica open for as long as the
        # shared key lives, so the cooldown is the cluster's, not this process's.
        breaker.adopt(state=BreakerState.OPEN, consecutive_failures=self.failure_threshold)

    def _adopt_closed(self, name: str, breaker: CircuitBreaker, fails: int) -> None:
        metrics.BREAKER_ADOPTIONS.labels(name, "closed").inc()
        log.info("adopting a closed circuit from another replica", extra={"deployment": name})
        breaker.adopt(state=BreakerState.CLOSED, consecutive_failures=fails)

    async def _claim_probe(self, name: str, breaker: CircuitBreaker) -> None:
        try:
            won = await self._redis.set(
                PROBE.format(name), "1", nx=True, ex=max(int(self._probe_seconds), 1)
            )
        except Exception:
            log.warning("could not claim the breaker probe; probing anyway", exc_info=True)
            won = True  # degrade to the old behaviour rather than never recovering
        if won:
            metrics.BREAKER_PROBES.labels(name, "claimed").inc()
            breaker.adopt(state=BreakerState.HALF_OPEN, consecutive_failures=0)
        else:
            metrics.BREAKER_PROBES.labels(name, "yielded").inc()

    # ------------------------------------------------------------------ writing

    async def record_failure(self, name: str, breaker: CircuitBreaker) -> bool:
        """Count a failure locally and cluster-wide. Returns True if the circuit is now open."""
        opened = breaker.record_failure()
        try:
            if opened:
                # This replica has seen enough on its own (or a probe just failed).
                await self._open(name)
                return True
            pipe = self._redis.pipeline(transaction=False)
            pipe.incr(FAILS.format(name))
            pipe.expire(FAILS.format(name), max(int(self.failure_window_seconds), 1))
            count = (await pipe.execute())[0]
        except Exception:
            log.warning("could not record a shared breaker failure", exc_info=True)
            return opened
        if int(count) >= self.failure_threshold:
            # No single replica saw enough failures, but together they did.
            log.warning(
                "circuit opened on pooled failures",
                extra={"deployment": name, "failures": int(count)},
            )
            await self._open(name)
            breaker.adopt(state=BreakerState.OPEN, consecutive_failures=int(count))
            return True
        return False

    async def record_success(self, name: str, breaker: CircuitBreaker) -> None:
        """A success closes the circuit for every replica, not just this one."""
        breaker.record_success()
        try:
            # Still one round trip. The ok key outlives the cooldown's worth of refreshes the
            # others need to see it; a replica idle for longer just probes for itself.
            pipe = self._redis.pipeline(transaction=False)
            pipe.delete(*(key.format(name) for key in (FAILS, OPEN, PROBE, TRIPPED)))
            pipe.set(OK.format(name), "1", ex=max(int(self.cooldown_seconds), 1))
            await pipe.execute()
        except Exception:
            log.warning("could not clear shared breaker state", exc_info=True)

    async def _open(self, name: str) -> None:
        """The open key's TTL is the cooldown: when it expires, the circuit is eligible to probe."""
        try:
            pipe = self._redis.pipeline(transaction=False)
            pipe.set(OPEN.format(name), "1", ex=max(int(self.cooldown_seconds), 1))
            pipe.set(
                TRIPPED.format(name), "1", ex=int(self.cooldown_seconds + RECOVERY_GRACE_SECONDS)
            )
            pipe.delete(FAILS.format(name), PROBE.format(name), OK.format(name))
            await pipe.execute()
        except Exception:
            log.warning("could not publish an open circuit", exc_info=True)

    async def unrecovered(self, names: Iterable[str], *, within: float) -> dict[str, bool] | None:
        """Which circuits have opened with no success since, or None if Redis does not answer in
        `within` seconds.

        For a scrape, so it only reads: unlike `sync` it claims no probe, moves no local breaker,
        and does not use up the refresh window of the next request.
        """
        names = list(names)
        try:
            async with asyncio.timeout(within):
                pipe = self._redis.pipeline(transaction=False)
                for name in names:
                    # The open key too: during an upgrade, an older replica sets only that one.
                    pipe.exists(TRIPPED.format(name), OPEN.format(name))
                results = await pipe.execute()
        except Exception:
            log.warning("could not read shared breaker state; using local only", exc_info=True)
            return None
        return {name: bool(found) for name, found in zip(names, results, strict=True)}

    async def states(self, names: Iterable[str]) -> dict[str, dict]:
        """What the cluster holds, for the admin view: open circuits and how long they have left."""
        names = list(names)
        try:
            pipe = self._redis.pipeline(transaction=False)
            for name in names:
                pipe.ttl(OPEN.format(name))
                pipe.get(FAILS.format(name))
            results = await pipe.execute()
        except Exception:
            log.warning("could not read shared breaker state", exc_info=True)
            return {}
        shared = {}
        for name, ttl, fails in zip(names, results[::2], results[1::2], strict=True):
            shared[name] = {
                "open": int(ttl) > 0,
                "cooldown_remaining_s": max(int(ttl), 0),
                "pooled_failures": int(fails or 0),
            }
        return shared
