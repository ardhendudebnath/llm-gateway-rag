"""Per-deployment circuit breaker.

CLOSED    -> traffic flows; consecutive failures are counted.
OPEN      -> after ``failure_threshold`` consecutive failures; traffic is skipped for ``cooldown``.
HALF_OPEN -> cooldown elapsed; exactly one probe request is let through. Success closes the
             circuit, failure re-opens it for another cooldown.

This class is the per-replica hot path: deciding to skip a deployment is a dictionary lookup, not a
Redis round-trip. ``app/gateway/breaker_cluster.py`` keeps these breakers in agreement across
replicas and calls ``adopt`` with what the cluster knows.
"""

import time
from collections.abc import Callable
from enum import StrEnum

# How long after its cooldown a circuit still counts as open for monitoring when no success has
# closed it. A cooldown that has run out proves nothing: the probe may be waiting for a request, or
# for a provider that hangs until its timeout (120 s is the longest in config/routes.yaml). But if
# nothing has called the deployment for this long, nobody knows whether it is still down.
RECOVERY_GRACE_SECONDS = 180.0


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int,
        cooldown_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ):
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._state = BreakerState.CLOSED
        self._consecutive_failures = 0
        self._opened_at = 0.0
        self._probe_in_flight = False

    @property
    def state(self) -> BreakerState:
        if (
            self._state is BreakerState.OPEN
            and self._clock() - self._opened_at >= self.cooldown_seconds
        ):
            self._state = BreakerState.HALF_OPEN
            self._probe_in_flight = False
        return self._state

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    @property
    def unrecovered(self) -> bool:
        """Opened, and no success since. For monitoring; `state` is what decides about traffic."""
        since_opened = self._clock() - self._opened_at
        return (
            self.state is not BreakerState.CLOSED
            and since_opened < self.cooldown_seconds + RECOVERY_GRACE_SECONDS
        )

    def allow_request(self) -> bool:
        state = self.state
        if state is BreakerState.CLOSED:
            return True
        if state is BreakerState.HALF_OPEN and not self._probe_in_flight:
            self._probe_in_flight = True
            return True
        return False

    def adopt(self, *, state: BreakerState, consecutive_failures: int) -> None:
        """Take on state another replica learned, as `ClusterBreakers` read it from Redis.

        Adopting OPEN re-stamps the local cooldown timer: the shared key's TTL decides when a probe
        is due, so this replica must not decide on its own that the cooldown has elapsed.
        """
        self._state = state
        self._consecutive_failures = consecutive_failures
        if state is BreakerState.OPEN:
            self._opened_at = self._clock()
            self._probe_in_flight = False
        elif state is BreakerState.HALF_OPEN:
            self._opened_at = self._clock() - self.cooldown_seconds
            self._probe_in_flight = False

    def record_success(self) -> None:
        self._state = BreakerState.CLOSED
        self._consecutive_failures = 0
        self._probe_in_flight = False

    def record_failure(self) -> bool:
        """Record a failure. Returns True if this call transitioned the breaker to OPEN."""
        self._consecutive_failures += 1
        if self.state is BreakerState.HALF_OPEN or (
            self._state is BreakerState.CLOSED
            and self._consecutive_failures >= self.failure_threshold
        ):
            self._state = BreakerState.OPEN
            self._opened_at = self._clock()
            self._probe_in_flight = False
            return True
        return False
