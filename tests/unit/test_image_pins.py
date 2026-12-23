"""Every image the stack runs is pinned by digest, somewhere Dependabot can update it.

The Containerfiles' bases are checked in test_ci_workflows.py; this covers what runs: the Kubernetes
manifests, the Helm chart's bundled datastores and the load test's Job. A tag moves whenever
upstream rebuilds it, so a pod scheduled onto a new node, or rescheduled after its image was
evicted, would start whatever the tag points at that day rather than what was tested.
"""

import re
from collections.abc import Iterator
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "infra" / "k8s" / "base"
CHART = ROOT / "infra" / "helm" / "nexusgate"

PINNED = re.compile(
    r"(?P<name>[a-z0-9.-]+\.[a-z]+/[a-z0-9._/-]+):(?P<tag>[\w.-]+)@sha256:[0-9a-f]{64}"
)
# Built from this repository: the overlays and the chart choose their tags (kind: :dev; the chart:
# its own release), and they are published only after CI has run them.
OWN = {"nexusgate-api", "nexusgate-llm"}
REGISTRY_REF = re.compile(
    r"\b(?:docker\.io|ghcr\.io|quay\.io|gcr\.io|registry\.k8s\.io|public\.ecr\.aws)/[\w./:@-]+"
)
# dependabot-core's docker ecosystem reads YAML files directly inside each listed directory: Helm
# values files by this name (an `image:` map, the digest inside `tag`), and anything else whose
# first document is a Kubernetes resource (`image:` strings anywhere in it).
HELM_VALUES = re.compile(r"values[\-a-zA-Z_0-9.]*\.ya?ml$", re.IGNORECASE)
RUNS = {  # what the stack runs, by repository, so the scan below can't pass by finding nothing
    "docker.io/redis/redis-stack-server",
    "docker.io/qdrant/qdrant",
    "docker.io/prom/prometheus",
    "docker.io/prom/alertmanager",
    "docker.io/grafana/grafana",
    "registry.k8s.io/prometheus-adapter/prometheus-adapter",
    "registry.k8s.io/metrics-server/metrics-server",
    "docker.io/locustio/locust",
}


def own(reference: str) -> bool:
    return reference.split("@")[0].rsplit("/", 1)[-1].split(":")[0] in OWN


def images(node: object) -> Iterator[str | dict]:
    """Every `image:` value in a YAML document, as Dependabot finds them."""
    if isinstance(node, dict):
        if "image" in node:
            yield node["image"]
        for value in node.values():
            yield from images(value)
    elif isinstance(node, list):
        for value in node:
            yield from images(value)


def reference(image: str | dict) -> str:
    """A Helm `image:` map as the chart's templates render it, repository:tag."""
    return f"{image['repository']}:{image['tag']}" if isinstance(image, dict) else image


def documents(path: Path) -> list:
    return [doc for doc in yaml.safe_load_all(path.read_text("utf-8")) if doc]


def manifests() -> list[Path]:
    """Every YAML file that can say what runs. Chart templates aren't YAML until rendered; what
    they render comes from values.yaml (and test_helm_chart.py renders it)."""
    candidates = [*(ROOT / "infra").rglob("*"), *(ROOT / "loadtest").glob("*")]
    return sorted(
        p
        for p in candidates
        if p.suffix in (".yaml", ".yml") and "templates" not in p.relative_to(ROOT).parts
    )


def third_party_images() -> dict[Path, list[str]]:
    found: dict[Path, list[str]] = {}
    for path in manifests():
        refs = [reference(i) for doc in documents(path) for i in images(doc)]
        if refs := [r for r in refs if not own(r)]:
            found[path] = refs
    return found


def runtime_update() -> dict:
    updates = yaml.safe_load((ROOT / ".github" / "dependabot.yml").read_text("utf-8"))["updates"]
    (update,) = [u for u in updates if "directories" in u and u["package-ecosystem"] == "docker"]
    return update


def test_every_image_the_stack_runs_is_pinned_by_digest():
    found = third_party_images()
    unpinned = [
        f"{path.relative_to(ROOT)}: {ref}"
        for path, refs in found.items()
        for ref in refs
        if not PINNED.fullmatch(ref)
    ]
    assert not unpinned, "pin as registry/name:tag@sha256:digest: " + ", ".join(unpinned)
    names = {PINNED.fullmatch(ref)["name"] for refs in found.values() for ref in refs}
    assert names >= RUNS, f"the scan missed {RUNS - names}"


def test_dependabot_can_see_every_pinned_image():
    """A pin nobody updates is a version frozen until someone notices."""
    directories = set(runtime_update()["directories"])
    for path in third_party_images():
        relative = path.relative_to(ROOT)
        assert "/" + relative.parent.as_posix() in directories, (
            f"Dependabot doesn't read {relative}"
        )
        first = documents(path)[0]
        assert HELM_VALUES.search(path.name) or {"apiVersion", "kind"} <= first.keys(), (
            f"Dependabot reads {relative} only as Helm values or a Kubernetes resource"
        )


def test_images_are_named_in_yaml_not_in_code():
    """Dependabot can't update an image named in Python, so the load test's lives in job.yaml."""
    for directory in ("app", "scripts", "loadtest", "eval"):
        for path in (ROOT / directory).rglob("*.py"):
            for ref in REGISTRY_REF.findall(path.read_text("utf-8")):
                assert own(ref), f"{path.relative_to(ROOT)} names {ref}: move it into YAML"


def test_dependabot_proposes_digests_and_minor_versions_but_leaves_majors_to_people():
    """A new major version of a datastore, or of a service reading this repo's config, is tested
    on the cluster first. Each update is one pull request for one image in every directory, so
    the base stack and the chart move together: per directory (Dependabot's default), each half
    would fail test_the_charts_datastores_run_the_base_stacks_images until the other merged."""
    update = runtime_update()
    assert update["groups"] == {"runtime-images": {"group-by": "dependency-name"}}
    assert update["ignore"] == [
        {"dependency-name": "*", "update-types": ["version-update:semver-major"]}
    ]


def test_the_charts_datastores_run_the_base_stacks_images():
    """The chart mirrors the base stack, which the load, soak and chaos tests ran against."""
    values = yaml.safe_load((CHART / "values.yaml").read_text("utf-8"))
    for name in ("redis", "qdrant"):
        (base,) = [i for doc in documents(BASE / f"{name}.yaml") for i in images(doc)]
        assert reference(values[name]["image"]) == base, name


def test_overlays_only_retag_the_images_built_here():
    """A kustomize `images:` override could swap a pinned image for a bare tag."""
    for path in (ROOT / "infra" / "k8s" / "overlays").rglob("kustomization.yaml"):
        for entry in yaml.safe_load(path.read_text("utf-8")).get("images", []):
            assert entry["name"] in OWN or "digest" in entry, f"{path.relative_to(ROOT)}: {entry}"
