from datetime import UTC, date, datetime
from pathlib import Path

import pytest
import yaml
from pydantic import SecretStr, ValidationError

from app.core.config import Settings
from app.core.container import check_production_secrets
from app.core.metering import UsageMeter
from app.gateway.pricing import compute_cost
from app.gateway.routing_config import Deployment, RoutingConfig
from app.gateway.schemas import Usage

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_shipped_routes_yaml_is_valid():
    config = RoutingConfig.from_yaml(REPO_ROOT / "config" / "routes.yaml")
    assert {"default", "mock", "chaos"} <= set(config.routes)
    assert {d.provider for d in config.deployments.values()} <= {"litellm", "mock"}


def test_the_default_route_ends_on_the_self_hosted_model_the_stack_runs():
    """No API keys still means answers: `default` falls through the paid providers to the model
    the stack serves itself, and `local` is that model alone. Its address is the Service in
    infra/k8s/base/llm.yaml; the two are in different files, so this is what keeps them agreeing."""
    config = RoutingConfig.from_yaml(REPO_ROOT / "config" / "routes.yaml")
    last = config.routes["default"][-1]
    assert config.routes["local"] == [last]
    assert last.self_hosted
    assert last.pricing and last.pricing.input_per_mtok == last.pricing.output_per_mtok == 0

    manifests = yaml.safe_load_all((REPO_ROOT / "infra/k8s/base/llm.yaml").read_text("utf-8"))
    (service,) = [m for m in manifests if m["kind"] == "Service"]
    port = service["spec"]["ports"][0]["port"]
    assert last.api_base == f"http://{service['metadata']['name']}:{port}/v1"


def test_the_self_hosted_models_address_comes_from_the_environment(monkeypatch):
    """A Helm release names the model's Service after itself, so the chart passes its address in
    NEXUSGATE_LLM_URL; unset or empty, the base stack's Service is the default."""
    path = REPO_ROOT / "config" / "routes.yaml"
    monkeypatch.setenv("NEXUSGATE_LLM_URL", "http://rel-nexusgate-llm:8080/v1")
    assert RoutingConfig.from_yaml(path).deployments["local-qwen"].api_base == (
        "http://rel-nexusgate-llm:8080/v1"
    )

    monkeypatch.setenv("NEXUSGATE_LLM_URL", "")
    assert RoutingConfig.from_yaml(path).deployments["local-qwen"].api_base == (
        "http://llm:8080/v1"
    )


def test_a_reference_with_no_value_and_no_default_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("NEXUSGATE_TEST_UNSET", raising=False)
    path = tmp_path / "routes.yaml"
    path.write_text(
        "routes:\n  r:\n    - {name: d, provider: litellm, model: m, "
        "api_base: '${NEXUSGATE_TEST_UNSET}'}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="NEXUSGATE_TEST_UNSET"):
        RoutingConfig.from_yaml(path)


def test_a_route_table_posted_to_the_admin_api_is_taken_literally(monkeypatch):
    """The environment holds the deployment's secrets: a posted table must not be able to put
    one in a URL the gateway then calls."""
    monkeypatch.setenv("NEXUSGATE_JWT_SECRET", "s" * 40)
    text = (
        "routes:\n  r:\n    - {name: d, provider: litellm, model: m, "
        "api_base: 'http://x.example/${NEXUSGATE_JWT_SECRET}'}\n"
    )

    api_base = RoutingConfig.from_text(text).deployments["d"].api_base
    assert api_base == "http://x.example/${NEXUSGATE_JWT_SECRET}"


def test_api_pods_outlive_their_slowest_request_when_they_are_stopped():
    """A scale-down or rollout stops a pod mid-traffic. It must wait for the Service to stop sending
    it requests (preStop), then have time to finish the slowest one the route table allows."""
    routes = RoutingConfig.from_yaml(REPO_ROOT / "config" / "routes.yaml")
    slowest = max(d.timeout_seconds or 0 for d in routes.deployments.values())
    manifests = yaml.safe_load_all((REPO_ROOT / "infra/k8s/base/api.yaml").read_text("utf-8"))
    (deployment,) = [m for m in manifests if m["kind"] == "Deployment"]
    pod = deployment["spec"]["template"]["spec"]
    pause = int(pod["containers"][0]["lifecycle"]["preStop"]["exec"]["command"][-1])

    assert pause > 0
    assert pod["terminationGracePeriodSeconds"] >= pause + slowest


def test_the_model_servers_prompt_cache_fits_inside_its_memory_limit():
    """llama.cpp's prompt cache defaults to 8,192 MiB. Left at that inside a 3 GiB pod, it grew over
    a long eval until the pod was OOM-killed ten times. The cache, the ~1.1 GB of weights and the
    slots' KV cache and buffers (~0.7 GB) have to fit the limit together."""
    manifests = yaml.safe_load_all((REPO_ROOT / "infra/k8s/base/llm.yaml").read_text("utf-8"))
    (deployment,) = [m for m in manifests if m["kind"] == "Deployment"]
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    env = {e["name"]: e.get("value") for e in container["env"]}
    limit = container["resources"]["limits"]["memory"]
    assert limit.endswith("Gi")
    limit_mib = int(limit[:-2]) * 1024

    assert "LLAMA_ARG_CACHE_RAM" in env, "unset means llama.cpp's 8,192 MiB default"
    assert int(env["LLAMA_ARG_CACHE_RAM"]) + 1100 + 700 <= limit_mib


def test_empty_route_rejected():
    with pytest.raises(ValidationError, match="no deployments"):
        RoutingConfig(routes={"default": []})


def test_conflicting_deployment_names_rejected():
    a = Deployment(name="x", provider="mock", model="a")
    b = Deployment(name="x", provider="mock", model="b")
    with pytest.raises(ValidationError, match="defined twice"):
        RoutingConfig(routes={"r1": [a], "r2": [b]})


def test_same_deployment_shared_across_routes_is_fine():
    a = Deployment(name="x", provider="mock", model="a")
    assert RoutingConfig(routes={"r1": [a], "r2": [a]}).deployments == {"x": a}


def test_explicit_pricing():
    dep = Deployment(
        name="d", provider="mock", model="m", pricing={"input_per_mtok": 2, "output_per_mtok": 8}
    )
    cost = compute_cost(dep, Usage(prompt_tokens=1_000_000, completion_tokens=500_000))
    assert cost == pytest.approx(6.0)


def test_unknown_model_without_pricing_costs_zero():
    dep = Deployment(name="d", provider="mock", model="definitely-not-a-real-model-xyz")
    assert compute_cost(dep, Usage(prompt_tokens=10, completion_tokens=10)) == 0.0


def test_production_refuses_default_secrets():
    with pytest.raises(RuntimeError, match="ADMIN_TOKEN"):
        check_production_secrets(Settings(env="prod"))
    check_production_secrets(
        Settings(env="prod", admin_token=SecretStr("a" * 32), jwt_secret=SecretStr("b" * 32))
    )


async def test_metering_buckets_by_day_and_separates_cache_hits(redis_pair):
    meter = UsageMeter(redis_pair[0], retention_days=90)
    day1 = datetime(2026, 9, 17, 12, tzinfo=UTC)
    day2 = datetime(2026, 9, 18, 12, tzinfo=UTC)
    await meter.record(
        "k", prompt_tokens=100, completion_tokens=50, cost_usd=0.01, cached=False, now=day1
    )
    await meter.record(
        "k", prompt_tokens=100, completion_tokens=50, cost_usd=0.01, cached=False, now=day2
    )
    await meter.record(
        "k",
        prompt_tokens=0,
        completion_tokens=0,
        cost_usd=0,
        cached=True,
        cost_saved_usd=0.01,
        now=day2,
    )

    rows = await meter.daily("k", days=3, today=date(2026, 9, 18))
    assert [r.date.day for r in rows] == [16, 17, 18]
    assert rows[0].requests == 0
    assert (rows[2].requests, rows[2].cache_hits, rows[2].prompt_tokens) == (2, 1, 100)
    assert rows[2].cost_usd == pytest.approx(0.01)
    assert rows[2].cost_saved_usd == pytest.approx(0.01)
