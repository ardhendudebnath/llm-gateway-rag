"""The Helm chart: what it renders, what it refuses, and that it stays in step with the base stack.

Rendering needs the `helm` binary; those tests skip without it (CI's runners have it). The check
that the chart's copies of the alert rules and dashboard match the originals needs nothing, and
always runs — two copies of one file is exactly what drifts silently. So does the check that no
query in them adds up a number every API replica reports.
"""

import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml
from prometheus_client import Gauge

from app import __version__
from app.gateway.routing_config import RoutingConfig
from app.observability import metrics

ROOT = Path(__file__).resolve().parents[2]
CHART = ROOT / "infra" / "helm" / "nexusgate"
BASE_CONFIG = ROOT / "infra" / "k8s" / "base" / "config"
CI_VALUES = CHART / "ci" / "test-values.yaml"
WITH_LLM = ["--set", "llm.enabled=true"]

# Gauges that say something about one API replica. Every other gauge is read from Redis when
# /metrics is scraped, so all replicas export the same number and only max() over them is right.
# A new gauge counts as cluster-wide until it is listed here.
PER_REPLICA_GAUGES = {
    "nexusgate_inference_waiting",
    "nexusgate_rollout_canary_weight",  # only the replica that served the admin request sets it
}
AGGREGATIONS = {
    *("sum", "min", "max", "avg", "group", "stddev", "stdvar", "count", "count_values"),
    *("bottomk", "topk", "quantile", "limitk", "limit_ratio"),
}

needs_helm = pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")

SECRETS = [
    "--set",
    "secrets.adminToken=t",
    "--set",
    "secrets.jwtSecret=" + "j" * 40,
    "--set",
    "secrets.qdrantApiKey=q",
]


def render(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["helm", "template", "rel", str(CHART), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def objects(*args: str) -> list[dict]:
    result = render(*args)
    assert result.returncode == 0, result.stderr
    return [doc for doc in yaml.safe_load_all(result.stdout) if doc]


def by_kind(docs: list[dict], kind: str) -> list[dict]:
    return [d for d in docs if d["kind"] == kind]


def config_of(docs: list[dict]) -> dict:
    (config,) = [d for d in by_kind(docs, "ConfigMap") if d["metadata"]["name"].endswith("-config")]
    return config["data"]


def component(docs: list[dict], kind: str, name: str) -> dict:
    (found,) = [d for d in by_kind(docs, kind) if d["metadata"]["name"] == f"rel-nexusgate-{name}"]
    return found


@pytest.mark.parametrize(
    ("copy", "original"),
    [("alert-rules.yml", "alert-rules.yml"), ("grafana-dashboard.json", "grafana-dashboard.json")],
)
def test_the_charts_copies_match_the_base_stack(copy, original):
    """Helm cannot read outside the chart, so these are copies; this is what keeps them honest."""
    assert (CHART / "files" / copy).read_bytes() == (BASE_CONFIG / original).read_bytes(), (
        f"copy infra/k8s/base/config/{original} to infra/helm/nexusgate/files/{copy}"
    )


def cluster_wide_gauges() -> set[str]:
    gauges = {m.describe()[0].name for m in vars(metrics).values() if isinstance(m, Gauge)}
    assert gauges >= PER_REPLICA_GAUGES, "a gauge listed as per-replica no longer exists"
    return gauges - PER_REPLICA_GAUGES


def shipped_queries() -> list[tuple[str, str]]:
    """Every PromQL query the stack runs over the API's metrics, with where it comes from."""
    rules = yaml.safe_load((BASE_CONFIG / "alert-rules.yml").read_text(encoding="utf-8"))
    dashboard = json.loads((BASE_CONFIG / "grafana-dashboard.json").read_text(encoding="utf-8"))
    adapter = yaml.safe_load((BASE_CONFIG / "prometheus-adapter.yaml").read_text(encoding="utf-8"))
    return [
        *((rule["alert"], rule["expr"]) for group in rules["groups"] for rule in group["rules"]),
        *((p["title"], target["expr"]) for p in dashboard["panels"] for target in p["targets"]),
        *((rule["name"]["as"], rule["metricsQuery"]) for rule in adapter["externalRules"]),
    ]


def aggregation_around(expr: str, position: int) -> str | None:
    """The innermost PromQL aggregation around `position`; functions such as rate() don't count."""
    closed = 0
    for i in range(position - 1, -1, -1):
        if expr[i] == ")":
            closed += 1
        elif expr[i] == "(" and closed:
            closed -= 1
        elif expr[i] == "(":
            call = re.search(r"(\w+)\s*((by|without)\s*\([^()]*\)\s*)?$", expr[:i])
            if call and call[1] in AGGREGATIONS:
                return call[1]
    return None


def gauges_not_reduced_by_max(expr: str) -> list[str]:
    return [
        found[0]
        for found in re.finditer(r"\w+", expr)
        if found[0] in cluster_wide_gauges() and aggregation_around(expr, found.start()) != "max"
    ]


def test_no_query_multiplies_a_cluster_wide_gauge_by_the_replica_count():
    """Every API replica reads these gauges from the same Redis. Summed, the backlog alert fired at
    a queue of 4 on six replicas, and submitted jobs seemed to grow whenever the API scaled up.
    Not aggregated at all, one dead-lettered job raises an alert and draws a line per replica."""
    queries = shipped_queries()
    used = {name for _, expr in queries for name in re.findall(r"\w+", expr)}
    assert {
        "nexusgate_rag_queue_depth",
        "nexusgate_rag_dead_letter_depth",
        "nexusgate_rag_job_totals",
        "nexusgate_circuit_open",
    } <= used & cluster_wide_gauges(), "this check no longer sees the queries it is about"

    wrong = [f"{where}: {expr}" for where, expr in queries if gauges_not_reduced_by_max(expr)]

    assert not wrong, "take max over the replicas first:\n" + "\n".join(wrong)


@pytest.mark.parametrize(
    ("expr", "ok"),
    [
        ("sum(nexusgate_rag_queue_depth) > 20", False),
        ("sum by (outcome) (nexusgate_rag_job_totals)", False),
        ("sum(nexusgate_rag_job_totals) by (outcome)", False),
        ('sum(max_over_time(nexusgate_rag_queue_depth{queue="ingest"}[5m]))', False),
        ("max(sum by (queue) (nexusgate_rag_queue_depth))", False),
        ("nexusgate_rag_dead_letter_depth > 0", False),
        ("max(nexusgate_rag_queue_depth) + sum(nexusgate_rag_dead_letter_depth)", False),
        ("max(nexusgate_rag_queue_depth) > 20", True),
        ("max by (outcome) (nexusgate_rag_job_totals)", True),
        ("sum(max by (deployment) (nexusgate_circuit_open))", True),
        ("sum by (model) (nexusgate_inference_waiting)", True),  # each replica has its own
        ("sum(rate(nexusgate_llm_calls_total[5m]))", True),  # and its own counters
    ],
)
def test_the_replica_count_check_tells_a_sum_from_a_max(expr, ok):
    assert (not gauges_not_reduced_by_max(expr)) is ok


def test_the_chart_and_the_app_share_one_release_version():
    """A release tag publishes the chart and the image under one version, and CI refuses a tag
    that disagrees with pyproject.toml. The chart pulls the image tagged with its appVersion: if
    these drift, a published chart installs another build of the app, or one never published."""
    chart = yaml.safe_load((CHART / "Chart.yaml").read_text(encoding="utf-8"))
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]

    assert chart["version"] == chart["appVersion"] == project["version"] == __version__


@needs_helm
def test_an_install_without_secrets_is_refused_with_a_reason():
    result = render()

    assert result.returncode != 0
    assert "secrets.adminToken is required" in result.stderr


@needs_helm
def test_a_short_jwt_secret_is_refused():
    result = render(
        "--set",
        "secrets.adminToken=t",
        "--set",
        "secrets.jwtSecret=short",
        "--set",
        "secrets.qdrantApiKey=q",
    )

    assert result.returncode != 0
    assert "at least 32 characters" in result.stderr


@needs_helm
def test_the_default_install_has_everything_it_needs_and_nothing_optional():
    docs = objects(*SECRETS)
    kinds = sorted(d["kind"] for d in docs)

    assert kinds.count("Deployment") == 2, "api and worker; the self-hosted model is opt-in"
    assert kinds.count("StatefulSet") == 2, "bundled redis and qdrant"
    assert kinds.count("HorizontalPodAutoscaler") == 1, "the api's; the worker's needs an adapter"
    assert "PodDisruptionBudget" in kinds
    for optional in ("Ingress", "ServiceMonitor", "PrometheusRule"):
        assert optional not in kinds, f"{optional} must be opt-in"
    assert "NEXUSGATE_LLM_URL" not in config_of(docs)


@needs_helm
def test_a_default_install_pulls_the_published_image_of_its_own_release():
    pods = [d["spec"]["template"]["spec"] for d in by_kind(objects(*SECRETS), "Deployment")]
    images = {c["image"] for pod in pods for c in pod["containers"] + pod.get("initContainers", [])}

    assert images == {f"ghcr.io/ardhendudebnath/nexusgate-api:{__version__}"}

    deployments = by_kind(objects(*SECRETS, *WITH_LLM), "Deployment")
    images = {c["image"] for d in deployments for c in d["spec"]["template"]["spec"]["containers"]}
    assert f"ghcr.io/ardhendudebnath/nexusgate-llm:{__version__}" in images, "released together"


@needs_helm
def test_the_bundled_datastores_run_the_pinned_digest_and_a_tag_can_still_replace_it():
    """values.yaml keeps the digest inside `tag` (tests/unit/test_image_pins.py says why)."""
    values = yaml.safe_load((CHART / "values.yaml").read_text(encoding="utf-8"))
    for name in ("redis", "qdrant"):
        (container,) = component(objects(*SECRETS), "StatefulSet", name)["spec"]["template"][
            "spec"
        ]["containers"]
        image = values[name]["image"]
        assert container["image"] == f"{image['repository']}:{image['tag']}"
        assert "@sha256:" in container["image"]

        overridden = component(
            objects(*SECRETS, "--set", f"{name}.image.tag=x"), "StatefulSet", name
        )
        (container,) = overridden["spec"]["template"]["spec"]["containers"]
        assert container["image"] == f"{image['repository']}:x", "no stale digest left behind"


@needs_helm
def test_the_api_finds_the_self_hosted_model_the_chart_runs(monkeypatch):
    """The route table names the model's address by NEXUSGATE_LLM_URL. The chart must set it to
    the Service it renders, or `local` reaches nothing and `default` loses its keyless fallback."""
    docs = objects(*SECRETS, *WITH_LLM)
    service = component(docs, "Service", "llm")
    url = config_of(docs)["NEXUSGATE_LLM_URL"]

    port = service["spec"]["ports"][0]["port"]
    assert url == f"http://{service['metadata']['name']}:{port}/v1"
    monkeypatch.setenv("NEXUSGATE_LLM_URL", url)
    routes = RoutingConfig.from_yaml(ROOT / "config" / "routes.yaml")
    assert routes.routes["local"][0].api_base == url
    assert routes.routes["default"][-1].api_base == url


@needs_helm
def test_a_model_address_set_in_config_wins():
    docs = objects(*SECRETS, *WITH_LLM, "--set", "config.NEXUSGATE_LLM_URL=http://gpu.example/v1")

    assert config_of(docs)["NEXUSGATE_LLM_URL"] == "http://gpu.example/v1"


@needs_helm
def test_the_charts_model_server_runs_as_the_base_stacks_does():
    """Threads, slots, context, the prompt cache's bound, probes and resources: the base stack's
    settings are the measured ones (loadtest/SELF_HOSTED.md, eval/ANSWERS.md). Two copies of them
    is what drifts silently."""
    base = yaml.safe_load_all((ROOT / "infra/k8s/base/llm.yaml").read_text(encoding="utf-8"))
    (base_deployment,) = [m for m in base if m["kind"] == "Deployment"]
    (expected,) = base_deployment["spec"]["template"]["spec"]["containers"]
    deployment = component(objects(*SECRETS, *WITH_LLM), "Deployment", "llm")
    (container,) = deployment["spec"]["template"]["spec"]["containers"]

    for key in ("env", "ports", "startupProbe", "readinessProbe", "livenessProbe", "resources"):
        assert container[key] == expected[key], key
    assert container["securityContext"] == expected["securityContext"]
    pod_context = deployment["spec"]["template"]["spec"]["securityContext"]
    base_context = base_deployment["spec"]["template"]["spec"]["securityContext"]
    for key in ("runAsNonRoot", "runAsUser", "runAsGroup"):
        assert pod_context[key] == base_context[key]


@needs_helm
def test_every_optional_piece_renders_when_switched_on():
    docs = objects("-f", str(CI_VALUES))
    kinds = {d["kind"] for d in docs}

    assert {"Ingress", "ServiceMonitor", "PrometheusRule"} <= kinds
    assert component(docs, "Deployment", "llm")
    hpas = {d["metadata"]["name"] for d in by_kind(docs, "HorizontalPodAutoscaler")}
    assert hpas == {"rel-nexusgate-api", "rel-nexusgate-worker"}, "the worker's is opt-in"
    (worker_hpa,) = [d for d in by_kind(docs, "HorizontalPodAutoscaler") if "worker" in str(d)]
    assert worker_hpa["spec"]["metrics"][0]["external"]["metric"]["name"] == (
        "nexusgate_ingest_queue_depth"
    ), "scales on queue depth, never CPU"


@needs_helm
def test_the_shipped_retrieval_and_breaker_settings_reach_the_pods():
    data = config_of(objects(*SECRETS))

    assert data["NEXUSGATE_RETRIEVAL_HYBRID"] == "true"
    assert data["NEXUSGATE_RAG_RERANK_CANDIDATES"] == "12"
    assert data["NEXUSGATE_BREAKER_SHARED"] == "true"
    assert data["NEXUSGATE_REDIS_URL"] == "redis://rel-nexusgate-redis:6379/0"
    assert data["NEXUSGATE_QDRANT_URL"] == "http://rel-nexusgate-qdrant:6333"


@needs_helm
def test_external_datastores_replace_the_bundled_ones():
    docs = objects(
        *SECRETS,
        "--set",
        "redis.enabled=false",
        "--set",
        "redis.externalUrl=rediss://cache.example:6380/0",
        "--set",
        "qdrant.enabled=false",
        "--set",
        "qdrant.externalUrl=https://vectors.example:6333",
    )

    assert not by_kind(docs, "StatefulSet")
    data = config_of(docs)
    assert data["NEXUSGATE_REDIS_URL"] == "rediss://cache.example:6380/0"
    assert data["NEXUSGATE_QDRANT_URL"] == "https://vectors.example:6333"


@needs_helm
def test_disabling_a_datastore_without_saying_where_it_is_is_refused():
    result = render(*SECRETS, "--set", "redis.enabled=false")

    assert result.returncode != 0
    assert "redis.externalUrl is required" in result.stderr


@needs_helm
def test_an_existing_secret_is_referenced_and_none_is_created():
    docs = objects("--set", "secrets.existingSecret=managed-elsewhere")

    assert not by_kind(docs, "Secret")
    for deployment in by_kind(docs, "Deployment"):
        refs = deployment["spec"]["template"]["spec"]["containers"][0]["envFrom"]
        assert {"secretRef": {"name": "managed-elsewhere"}} in refs


@needs_helm
def test_the_autoscaler_owns_the_replica_count_when_it_is_on():
    docs = objects(*SECRETS)
    (api,) = [d for d in by_kind(docs, "Deployment") if d["metadata"]["name"].endswith("-api")]

    assert "replicas" not in api["spec"], "a fixed count would fight the HPA on every apply"

    docs = objects(
        *SECRETS, "--set", "api.autoscaling.enabled=false", "--set", "api.replicaCount=3"
    )
    (api,) = [d for d in by_kind(docs, "Deployment") if d["metadata"]["name"].endswith("-api")]
    assert api["spec"]["replicas"] == 3


@needs_helm
def test_api_pods_drain_before_they_are_stopped():
    """The chart keeps step with the base stack: pause before SIGTERM, then long enough to finish
    an answer that runs to the provider's 120 s timeout."""
    (api,) = [
        d
        for d in by_kind(objects(*SECRETS), "Deployment")
        if d["metadata"]["name"].endswith("-api")
    ]
    pod = api["spec"]["template"]["spec"]
    (container,) = pod["containers"]

    assert container["lifecycle"]["preStop"]["exec"]["command"] == ["sleep", "5"]
    assert pod["terminationGracePeriodSeconds"] >= 5 + 120


@needs_helm
def test_a_single_replica_gets_no_disruption_budget():
    """minAvailable 1 on one replica would block every node drain forever."""
    docs = objects(
        *SECRETS, "--set", "api.autoscaling.enabled=false", "--set", "api.replicaCount=1"
    )

    assert not by_kind(docs, "PodDisruptionBudget")


@needs_helm
def test_changing_config_rolls_the_pods():
    def checksum(*extra):
        docs = objects(*SECRETS, *extra)
        (api,) = [d for d in by_kind(docs, "Deployment") if d["metadata"]["name"].endswith("-api")]
        return api["spec"]["template"]["metadata"]["annotations"]["checksum/config"]

    assert checksum() != checksum("--set", "config.NEXUSGATE_LOG_LEVEL=DEBUG")


@needs_helm
def test_every_container_runs_without_root_or_privilege_escalation():
    docs = objects("-f", str(CI_VALUES))
    for deployment in by_kind(docs, "Deployment"):
        spec = deployment["spec"]["template"]["spec"]
        assert spec["securityContext"]["runAsNonRoot"] is True
        for container in spec["containers"] + spec.get("initContainers", []):
            assert container["securityContext"]["allowPrivilegeEscalation"] is False
            assert container["securityContext"]["readOnlyRootFilesystem"] is True


@needs_helm
def test_scraped_targets_keep_the_job_name_the_alert_rules_select_on():
    docs = objects("-f", str(CI_VALUES))
    (monitor,) = by_kind(docs, "ServiceMonitor")
    relabel = monitor["spec"]["endpoints"][0]["relabelings"][0]

    assert relabel == {"targetLabel": "job", "replacement": "nexusgate-api"}
    (rule,) = by_kind(docs, "PrometheusRule")
    assert rule["spec"]["groups"], "the rules file's groups became the PrometheusRule spec"
