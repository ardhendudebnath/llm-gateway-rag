"""The open-circuit gauge and its alert on a pod that goes idle (results: SHARED_BREAKER.md).

An API pod that stops getting requests during an outage must not keep `nexusgate_circuit_open` at 1,
and NexusGateCircuitBreakerOpen firing, after the provider is back. This replays that on real pods:

* the first pod gets ONE request, the one whose failure opens the circuit, and then nothing;
* the second gets one healthy request before the outage, and then nothing;
* the others share 30 requests/s, so they probe the provider and see it recover.

The fault stays on until the alert fires, and its rule waits two minutes, so a run takes about three
minutes, or four if the alert is still firing when it stops watching. Gauges and alert are read from
Prometheus, not from the pods, because a scrape by this script could itself correct the gauge.

It runs inside the cluster, in the worker pod, like breaker_check.py: the admin token comes from
that pod's own environment and is never printed. Needs the kind overlay (fault injection on) and the
`mock` route. Hold the API at six pods first, or the autoscaler may remove the idle one:

    kubectl -n nexusgate patch hpa api --type merge -p '{"spec":{"minReplicas":6}}'   # 2 afterwards
    kubectl -n nexusgate get pods -l app.kubernetes.io/name=api \\
        -o custom-columns=IP:.status.podIP,DELETING:.metadata.deletionTimestamp
    kubectl -n nexusgate exec -i deploy/worker -c worker -- \\
        python - <pod ip> <pod ip> <pod ip> ... < loadtest/gauge_check.py

Exits 1 if the alert never fired, or if the gauge or the alert outlived the outage.
ASCII only: PowerShell 5.1 pipes this file to kubectl exec as ASCII.
"""

import asyncio
import os
import sys
import time
import uuid
from collections import Counter

import httpx

if len(sys.argv) < 4:
    sys.exit("usage: gauge_check.py <idle pod ip> <early pod ip> <busy pod ip>...")
IDLE, EARLY, *BUSY = sys.argv[1:]
ROLES = {IDLE: "idle", EARLY: "early", **{ip: f"busy{n}" for n, ip in enumerate(BUSY, 1)}}
ADMIN = {"X-Admin-Token": os.environ["NEXUSGATE_ADMIN_TOKEN"]}
DEP = "mock-primary"
API = f"http://{BUSY[0]}:8000"
FAULT = f"{API}/v1/admin/faults/{DEP}"
PROMETHEUS = "http://prometheus:9090/api/v1"
GAUGE = f'nexusgate_circuit_open{{deployment="{DEP}"}}'
PROBES = f'nexusgate_breaker_probes_total{{deployment="{DEP}"}}'
ALERT = f'ALERTS{{alertname="NexusGateCircuitBreakerOpen",deployment="{DEP}"}}'
RPS = 30
WATCH_SECONDS = 75  # after the recovery; a scrape is 5 s and a rule evaluation 15 s
T0 = time.monotonic()


def say(text: str) -> None:
    print(f"{time.monotonic() - T0:6.1f}s  {text}", flush=True)


async def ask(c, ip: str, key: str) -> str:
    """One uncached request to this pod. Returns the deployment that answered."""
    body = {
        "model": "mock",
        "messages": [{"role": "user", "content": f"gauge check {uuid.uuid4()}"}],
        "cache": False,
    }
    r = await c.post(
        f"http://{ip}:8000/v1/chat/completions",
        json=body,
        headers={"Authorization": f"Bearer {key}"},
    )
    r.raise_for_status()
    return r.json()["nexusgate"]["deployment"]


async def prometheus(c, path: str, **params) -> list[tuple[str, dict]]:
    """(role, series) for each of this run's pods; series without a pod have the role ''."""
    r = await c.get(f"{PROMETHEUS}/{path}", params=params)
    r.raise_for_status()
    found = []
    for series in r.json()["data"]["result"]:
        instance = series["metric"].get("instance", "").split(":")[0]
        if not instance or instance in ROLES:  # a replaced pod's series lingers for a while
            found.append((ROLES.get(instance, ""), series))
    return sorted(found, key=lambda pair: pair[0])


async def look(c) -> tuple[dict[str, str], str]:
    """The gauge per pod, and the alert's state, as Prometheus has them now."""
    gauges = {role: s["value"][1] for role, s in await prometheus(c, "query", query=GAUGE)}
    alerts = [s["metric"]["alertstate"] for _, s in await prometheus(c, "query", query=ALERT)]
    return gauges, alerts[0] if alerts else "none"


class Traffic:
    """A steady rate over the busy pods, whatever each request takes."""

    def __init__(self, c, key: str):
        self._c, self._key = c, key
        self._stop = asyncio.Event()
        self.answers: Counter = Counter()  # by deployment, or by the error
        self.answered = asyncio.Event()  # DEP answered a request: cleared when the fault goes

    async def _one(self, ip: str) -> None:
        try:
            answer = await ask(self._c, ip, self._key)
        except Exception as e:
            answer = f"failed: {e!r}"[:100]
        self.answers[answer] += 1
        if answer == DEP:
            self.answered.set()

    async def run(self) -> None:
        start, tasks = time.monotonic(), []
        while not self._stop.is_set():
            tasks.append(asyncio.create_task(self._one(BUSY[len(tasks) % len(BUSY)])))
            await asyncio.sleep(max(0, start + len(tasks) / RPS - time.monotonic()))
        await asyncio.gather(*tasks)

    def stop(self) -> None:
        self._stop.set()


async def outage(c, key: str, traffic: Traffic) -> bool:
    """Open the circuit, hold the fault until the alert fires, then watch the recovery."""
    for ip in (EARLY, *BUSY):
        await ask(c, ip, key)
    (await c.put(FAULT, headers=ADMIN, json={"failure_rate": 1.0})).raise_for_status()
    await asyncio.sleep(2.2)  # each pod reads the fault table at most once a second
    for ip in (BUSY[0], BUSY[0], IDLE):  # the third failure in the cluster opens the circuit
        await ask(c, ip, key)
    opened = time.time()
    say(f"the idle pod's only request opened the circuit; {RPS} requests/s to the busy pods")
    load = asyncio.create_task(traffic.run())
    try:
        alert, polls = "none", 0
        while alert != "firing" and time.time() - opened < 200:
            await asyncio.sleep(5)
            gauges, now = await look(c)
            if now != alert or polls % 6 == 0:
                say(f"outage: gauges {gauges}, alert {now}")
            alert, polls = now, polls + 1
        fired = alert == "firing"
        ended = time.time()
        say(f"alert {alert} {ended - opened:.0f}s into the outage; removing the fault")
        (await c.delete(FAULT, headers=ADMIN)).raise_for_status()
        traffic.answered.clear()
        await asyncio.wait_for(traffic.answered.wait(), 60)
        recovered = time.monotonic()
        say(f"{DEP} answers again")

        stale = True
        while stale and time.monotonic() - recovered < WATCH_SECONDS:
            await asyncio.sleep(5)
            gauges, alert = await look(c)
            stale = alert != "none" or "1" in gauges.values()
            say(f"{time.monotonic() - recovered:.0f}s after: gauges {gauges}, alert {alert}")
    finally:
        traffic.stop()
        await load

    # From the first scrape after the opening (every 5 s) to the end of the fault.
    span = {"start": opened + 7, "end": ended, "step": 5}
    for role, series in await prometheus(c, "query_range", query=GAUGE, **span):
        if role in ("idle", "early"):
            values = [v for _, v in series["values"]]
            say(f"during the outage the {role} pod read 1 in {values.count('1')}/{len(values)}")
    probes = {
        f"{role} {s['metric']['outcome']}": s["value"][1]
        for role, s in await prometheus(c, "query", query=PROBES)
    }
    say(f"probes since each pod started: {probes}")
    say(f"requests by who answered: {dict(traffic.answers)}")
    if not fired:
        say("RESULT: inconclusive, the alert never fired")
    elif stale:
        say(f"RESULT: STALE, gauges {gauges}, alert {alert}")
    else:
        say("RESULT: ok, the gauge and the alert ended with the outage")
    return fired and not stale


async def main() -> int:
    async with httpx.AsyncClient(timeout=20) as c:
        gauges, alert = await look(c)
        say(f"start: gauges {gauges}, alert {alert}")
        if alert != "none" or "1" in gauges.values():
            sys.exit("not a clean start: a circuit is open, or the alert is still up")
        r = await c.post(
            f"{API}/v1/admin/keys",
            headers=ADMIN,
            json={
                "tenant_id": "breaker-check",
                "name": "gauge check",
                "rate_limit_capacity": 2000,
                "rate_limit_refill_per_sec": 200,
            },
        )
        r.raise_for_status()
        created = r.json()  # holds a test key: never printed, and deleted below
        try:
            ok = await outage(c, created["api_key"], Traffic(c, created["api_key"]))
        finally:
            await c.delete(FAULT, headers=ADMIN)  # 404 if it is already gone
            await c.delete(f"{API}/v1/admin/keys/{created['record']['key_id']}", headers=ADMIN)
    return 0 if ok else 1


sys.exit(asyncio.run(main()))
