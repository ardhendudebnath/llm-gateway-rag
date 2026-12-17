"""Run an image the way the Helm chart runs it, then smoke-test it.

    python scripts/check_image.py localhost/nexusgate-api:ci
    python scripts/check_image.py ghcr.io/ardhendudebnath/nexusgate-api:0.2.0
    python scripts/check_image.py localhost/nexusgate-llm:ci --component llm

Renders infra/helm/nexusgate and starts what it describes in one Podman pod: the bundled Redis
Stack and Qdrant, the dependency wait, the API and a Celery worker. Each container gets the
environment, command, user and security context the chart gives it (non-root, read-only root
filesystem, no capabilities), and the chart's Service names resolve to the pod's shared localhost.
Nothing is copied out of the chart by hand, so this cannot drift from it. Then it runs
scripts/smoke_test.py against the API.

With --component llm it checks the self-hosted model's image instead: the chart's model server,
started the same way, must load and answer a chat completion for the model the route table asks
for.

CI does this to every image before publishing it: a published image has already served traffic
with the chart's production settings. Needs podman and helm on PATH, and httpx and PyYAML.
Secrets are generated per run and never printed; the pod is removed afterwards unless --keep.
"""

import argparse
import base64
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "infra" / "helm" / "nexusgate"
RELEASE = "check"
POD = "nexusgate-check"


def run(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    # Arguments can carry the generated secrets, so a failure reports the command, not its args.
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    if check and result.returncode != 0:
        raise SystemExit(f"`{args[0]} {args[1]}` failed:\n{result.stderr.strip()}")
    return result


def render(chart_secrets: dict[str, str], *extra: str) -> list[dict]:
    sets = [a for key, value in chart_secrets.items() for a in ("--set", f"secrets.{key}={value}")]
    out = run("helm", "template", RELEASE, str(CHART), *sets, *extra).stdout
    return [doc for doc in yaml.safe_load_all(out) if doc]


def workloads(objects: list[dict]) -> dict[str, dict]:
    """Deployments and StatefulSets by component: api, worker, redis, qdrant, llm."""
    prefix = f"{RELEASE}-nexusgate-"
    return {
        d["metadata"]["name"].removeprefix(prefix): d
        for d in objects
        if d["kind"] in {"Deployment", "StatefulSet"}
    }


def secret_data(secret: dict) -> dict[str, str]:
    if "stringData" in secret:
        return secret["stringData"]
    return {k: base64.b64decode(v).decode() for k, v in secret.get("data", {}).items()}


def environment(container: dict, objects: list[dict]) -> dict[str, str]:
    """What envFrom and env give a container, resolved against the rendered ConfigMap and Secret."""
    config = {d["metadata"]["name"]: d["data"] for d in objects if d["kind"] == "ConfigMap"}
    secret = {d["metadata"]["name"]: secret_data(d) for d in objects if d["kind"] == "Secret"}
    env: dict[str, str] = {}
    for source in container.get("envFrom", []):
        if "configMapRef" in source:
            env.update(config[source["configMapRef"]["name"]])
        else:
            env.update(secret[source["secretRef"]["name"]])
    for var in container.get("env", []):
        if "value" in var:
            env[var["name"]] = var["value"]
        else:
            ref = var["valueFrom"]["secretKeyRef"]
            env[var["name"]] = secret[ref["name"]][ref["key"]]
    return env


def podman_run(
    name: str, workload: dict, container: dict, objects: list[dict], *, image: str | None = None
) -> list[str]:
    """`podman run` arguments for one container of a Deployment or StatefulSet, as rendered."""
    pod_spec = workload["spec"]["template"]["spec"]
    context = {**pod_spec.get("securityContext", {}), **container.get("securityContext", {})}
    detach = name not in {c["name"] for c in pod_spec.get("initContainers", [])}
    args = ["podman", "run", "--pod", POD, "--name", f"{POD}-{name}"]
    args.append("--detach" if detach else "--rm")
    if "runAsUser" in context:
        user = str(context["runAsUser"])
        args += ["--user", f"{user}:{context['runAsGroup']}" if "runAsGroup" in context else user]
    if context.get("readOnlyRootFilesystem"):
        args.append("--read-only")
    if "ALL" in context.get("capabilities", {}).get("drop", []):
        args += ["--cap-drop", "all"]
    if context.get("allowPrivilegeEscalation") is False:
        args += ["--security-opt", "no-new-privileges"]
    # emptyDirs and volume claims alike become throwaway tmpfs mounts.
    for mount in container.get("volumeMounts", []):
        args += ["--tmpfs", f"{mount['mountPath']}:rw,mode=1777"]
    for key, value in environment(container, objects).items():
        args += ["--env", f"{key}={value}"]
    args.append(image or container["image"])
    return args + container.get("command", []) + container.get("args", [])


def print_logs(*components: str) -> None:
    for component in components:
        logs = run("podman", "logs", "--tail", "40", f"{POD}-{component}", check=False)
        print(f"\n--- {component} logs\n{logs.stdout}{logs.stderr}", file=sys.stderr)


def check_api(image: str, port: int, objects: list[dict], admin_token: str) -> int:
    workload = workloads(objects)
    api = workload["api"]
    (api_container,) = api["spec"]["template"]["spec"]["containers"]
    api_env = environment(api_container, objects)

    pod = ["podman", "pod", "create", "--name", POD]
    pod += ["--publish", f"{port}:{api_container['ports'][0]['containerPort']}"]
    for url in (api_env["NEXUSGATE_REDIS_URL"], api_env["NEXUSGATE_QDRANT_URL"]):
        pod += ["--add-host", f"{urlparse(url).hostname}:127.0.0.1"]
    run(*pod)

    for component in ("redis", "qdrant"):
        (container,) = workload[component]["spec"]["template"]["spec"]["containers"]
        run(*podman_run(component, workload[component], container, objects))
        print(f"  started {component} ({container['image']})")
    for init in api["spec"]["template"]["spec"].get("initContainers", []):
        run(*podman_run(init["name"], api, init, objects, image=image))
        print(f"  {init['name']}: done")
    for component in ("api", "worker"):
        (container,) = workload[component]["spec"]["template"]["spec"]["containers"]
        run(*podman_run(component, workload[component], container, objects, image=image))
        print(f"  started {component}")

    smoke = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "smoke_test.py"),
            "--base-url",
            f"http://localhost:{port}",
        ],
        env={**os.environ, "NEXUSGATE_ADMIN_TOKEN": admin_token},
        check=False,
    )
    if smoke.returncode != 0:
        print_logs("api", "worker")
    return smoke.returncode


def check_llm(image: str, port: int, objects: list[dict]) -> int:
    llm = workloads(objects)["llm"]
    (container,) = llm["spec"]["template"]["spec"]["containers"]
    target = container["ports"][0]["containerPort"]
    run("podman", "pod", "create", "--name", POD, "--publish", f"{port}:{target}")
    run(*podman_run("llm", llm, container, objects, image=image))
    print("  started llm")

    base_url = f"http://localhost:{port}"
    health = container["readinessProbe"]["httpGet"]["path"]
    started = time.monotonic()
    while time.monotonic() - started < 300:
        try:
            if httpx.get(base_url + health, timeout=5).status_code == 200:
                break
        except httpx.TransportError:
            pass
        time.sleep(2)
    else:
        print("the model server never became ready", file=sys.stderr)
        print_logs("llm")
        return 1
    print(f"  ready after {time.monotonic() - started:.0f} s")

    # The name the gateway sends: the route's model, without LiteLLM's provider prefix.
    routes = yaml.safe_load((ROOT / "config" / "routes.yaml").read_text(encoding="utf-8"))
    model = routes["routes"]["local"][0]["model"].split("/", 1)[1]
    reply = httpx.post(
        f"{base_url}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
            "max_tokens": 8,
            "temperature": 0,
        },
        timeout=120,
    )
    content = reply.json()["choices"][0]["message"]["content"] if reply.status_code == 200 else ""
    if not content.strip():
        print(f"no answer from {model}: {reply.status_code} {reply.text[:300]}", file=sys.stderr)
        print_logs("llm")
        return 1
    print(f"  {model} answered: {content.strip()!r}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", help="the image to check, e.g. localhost/nexusgate-api:ci")
    parser.add_argument(
        "--component",
        choices=("api", "llm"),
        default="api",
        help="whose image it is: the API's (the workers run it too) or the self-hosted model's",
    )
    parser.add_argument("--port", type=int, default=8000, help="host port for the API or model")
    parser.add_argument("--keep", action="store_true", help="leave the pod running afterwards")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # keep our lines in order with the smoke test's

    chart_secrets = {
        "adminToken": secrets.token_urlsafe(32),
        "jwtSecret": secrets.token_urlsafe(48),
        "qdrantApiKey": secrets.token_urlsafe(32),
    }
    objects = render(chart_secrets, "--set", f"llm.enabled={str(args.component == 'llm').lower()}")

    print(f"Running {args.image} as the Helm chart does")
    run("podman", "pod", "rm", "--force", "--ignore", POD)
    try:
        if args.component == "llm":
            return check_llm(args.image, args.port, objects)
        return check_api(args.image, args.port, objects, chart_secrets["adminToken"])
    finally:
        if not args.keep:
            run("podman", "pod", "rm", "--force", POD, check=False)


if __name__ == "__main__":
    sys.exit(main())
