"""Shared circuit breaker, checked on two real API pods (results: SHARED_BREAKER.md).

It runs inside the cluster, in the worker pod, and addresses each API pod by IP, so every request
goes to the pod chosen for it and no port forward adds latency. The admin token comes from that
pod's own environment (the k8s Secret) and is never printed. Needs the kind overlay (fault
injection on) and the `mock` route; it creates an API key for tenant `breaker-check`.

    kubectl -n nexusgate get pods -l app.kubernetes.io/name=api \\
        -o custom-columns=IP:.status.podIP,DELETING:.metadata.deletionTimestamp
    kubectl -n nexusgate exec -i deploy/worker -c worker -- \\
        python - http://<pod A ip>:8000 http://<pod B ip>:8000 shared < loadtest/breaker_check.py

`shared` checks pooling, one probe per cooldown, and recovery (about two minutes); `local` checks
per-pod counting after `kubectl -n nexusgate set env deploy/api NEXUSGATE_BREAKER_SHARED=false`.
Use pods that are not being deleted: a draining pod still reports phase Running.
ASCII only: PowerShell 5.1 pipes this file to kubectl exec as ASCII.
"""

import asyncio
import os
import re
import sys
import time
import uuid

import httpx

PODS = {"A": sys.argv[1], "B": sys.argv[2]}
MODE = sys.argv[3]
ADMIN = {"X-Admin-Token": os.environ["NEXUSGATE_ADMIN_TOKEN"]}
DEP = "mock-primary"
T0 = time.monotonic()


def t() -> str:
    return f"{time.monotonic() - T0:6.1f}s"


async def admin(c, pod, method, path, **kw):
    r = await c.request(method, PODS[pod] + path, headers=ADMIN, **kw)
    r.raise_for_status()
    return r.json() if r.content else None


async def chat(c, pod, key):
    body = {
        "model": "mock",
        "messages": [{"role": "user", "content": f"breaker check {uuid.uuid4()}"}],
        "cache": False,
    }
    r = await c.post(
        PODS[pod] + "/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"}
    )
    r.raise_for_status()
    meta = r.json()["nexusgate"]
    primary = next((a["outcome"] for a in meta["attempts"] if a["deployment"] == DEP), "none")
    return primary, meta["deployment"]


async def view(c, pod):
    v = await admin(c, pod, "GET", "/v1/admin/providers")
    local = v["breakers"].get(DEP, {})
    shared = (v["shared"] or {}).get(DEP) if v["shared"] is not None else None
    return local, shared


async def metrics(c, pod):
    text = (await c.get(PODS[pod] + "/metrics")).text
    out = {}
    for line in text.splitlines():
        m = re.match(r"nexusgate_breaker_(probes|adoptions)_total\{(.*)\} ([0-9.e+]+)$", line)
        if m and f'"{DEP}"' in m.group(2):
            label = re.findall(r'="([^"]*)"', m.group(2))[-1]
            out[f"{m.group(1)}:{label}"] = float(m.group(3))
    return out


async def settle(c, key):
    """No fault, and a success through each pod, which clears the shared keys."""
    await c.request("DELETE", PODS["A"] + f"/v1/admin/faults/{DEP}", headers=ADMIN)
    await asyncio.sleep(2.2)
    for pod in PODS:
        for _ in range(3):  # a pod still open (or half-open) needs a probe to close
            if (await chat(c, pod, key))[0] == "success":
                break
            await asyncio.sleep(1.5)
    for pod in PODS:
        local, shared = await view(c, pod)
        print(f"{t()} settle: pod {pod} local={local} shared={shared}")


async def main():
    async with httpx.AsyncClient(timeout=30) as c:
        created = await admin(
            c, "A", "POST", "/v1/admin/keys",
            json={"tenant_id": "breaker-check", "name": f"breaker check {MODE}",
                  "rate_limit_capacity": 2000, "rate_limit_refill_per_sec": 100},
        )  # fmt: skip
        key = created["api_key"]  # a test key, never printed
        before = {pod: await metrics(c, pod) for pod in PODS}
        await settle(c, key)

        print(f"\n== {t()} fault: {DEP} fails every call (set through pod A)")
        await admin(c, "A", "PUT", f"/v1/admin/faults/{DEP}", json={"failure_rate": 1.0})
        await asyncio.sleep(2.2)  # each pod reads the fault table at most once a second

        print(f"== {t()} three failures, spread over both pods (1.2 s apart, so each pod syncs)")
        for pod in ["A", "B", "A"]:
            primary, served = await chat(c, pod, key)
            print(f"{t()} pod {pod}: {DEP} {primary}, answered by {served}")
            await asyncio.sleep(1.2)
        for pod in PODS:
            local, shared = await view(c, pod)
            print(f"{t()} view from pod {pod}: local={local} shared={shared}")
        if MODE == "local":
            print(f"== {t()} one more failure on pod A (its 3rd of its own)")
            primary, served = await chat(c, "A", key)
            print(f"{t()} pod A: {DEP} {primary}, answered by {served}")
            for pod in ["A", "B"]:
                primary, served = await chat(c, pod, key)
                print(f"{t()} pod {pod}: {DEP} {primary}, answered by {served}")
            for pod in PODS:
                local, shared = await view(c, pod)
                print(f"{t()} view from pod {pod}: local={local} shared={shared}")
            await settle(c, key)
            return

        print(f"\n== {t()} fault stays on: both pods, alternately, every 0.5 s for 75 s")
        attempted, counts = [], {}
        end = time.monotonic() + 75
        while time.monotonic() < end:
            for pod in PODS:
                primary, _ = await chat(c, pod, key)
                counts[(pod, primary)] = counts.get((pod, primary), 0) + 1
                if primary != "skipped_circuit_open":
                    attempted.append((time.monotonic() - T0, pod, primary))
                    print(f"{t()} pod {pod} tried {DEP}: {primary}")
                await asyncio.sleep(0.25)
        print(f"{t()} requests by (pod, {DEP} outcome): {dict(sorted(counts.items()))}")

        print(f"\n== {t()} fault cleared: same traffic for 40 s")
        await c.request("DELETE", PODS["A"] + f"/v1/admin/faults/{DEP}", headers=ADMIN)
        cleared, counts, first_ok = time.monotonic(), {}, {}
        while time.monotonic() < cleared + 40:
            for pod in PODS:
                primary, _ = await chat(c, pod, key)
                counts[(pod, primary)] = counts.get((pod, primary), 0) + 1
                if primary == "success" and pod not in first_ok:
                    first_ok[pod] = time.monotonic() - cleared
                    print(f"{t()} pod {pod}: first {DEP} success, {first_ok[pod]:.1f}s after")
                elif primary == "error":
                    print(f"{t()} pod {pod}: {DEP} error (fault table not yet re-read)")
                await asyncio.sleep(0.25)
        print(f"{t()} requests by (pod, {DEP} outcome): {dict(sorted(counts.items()))}")
        for pod in PODS:
            local, shared = await view(c, pod)
            print(f"{t()} view from pod {pod}: local={local} shared={shared}")

        after = {pod: await metrics(c, pod) for pod in PODS}
        for pod in PODS:
            delta = {k: v - before[pod].get(k, 0) for k, v in after[pod].items()}
            print(f"metrics pod {pod} (this run): {dict(sorted(delta.items()))}")


asyncio.run(main())
