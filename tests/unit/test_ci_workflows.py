"""CI runs nothing from outside the repository that isn't pinned to content (the note at the top of
.github/workflows/ci.yml), and the weekly scan judges published images as the release gate does."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
GITHUB = ROOT / ".github"
WORKFLOWS = sorted((GITHUB / "workflows").glob("*.yml"))

USES = re.compile(r"^\s*(?:-\s+)?uses:\s*(?P<ref>\S+)(?P<rest>.*)$")
PINNED_ACTION = re.compile(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}")
VERSION_COMMENT = re.compile(r"\s+# v\d+\.\d+\.\d+")
TRIVY = re.compile(r"TRIVY_IMAGE:\s*(\S+)")
GATE_RULE = "--scanners vuln --severity HIGH,CRITICAL"


def text(path: Path) -> str:
    return path.read_text("utf-8")


def load(path: Path) -> dict:
    doc = yaml.safe_load(text(path))
    doc["on"] = doc.pop(True, doc.get("on"))  # YAML 1.1 reads the key `on` as true
    return doc


def actions(path: Path) -> list[re.Match]:
    return [m for line in text(path).splitlines() if (m := USES.match(line))]


def test_both_workflows_are_checked():
    assert {p.name for p in WORKFLOWS} == {"ci.yml", "scan.yml"}
    assert actions(GITHUB / "workflows" / "ci.yml"), "the pattern finds ci.yml's actions"


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_every_action_is_pinned_to_a_commit_with_its_version_beside_it(path):
    """A tag can be moved to other code; a commit can't. The comment is what a reader checks and
    what Dependabot updates along with the commit."""
    for m in actions(path):
        assert PINNED_ACTION.fullmatch(m["ref"]), f"{m['ref']} is not pinned to a commit"
        assert VERSION_COMMENT.fullmatch(m["rest"]), f"{m['ref']} has no version comment"


def test_an_action_is_pinned_to_one_commit_everywhere():
    """Half an update would run two versions of the same action, under one version comment."""
    pins: dict[str, set[str]] = {}
    for path in WORKFLOWS:
        for m in actions(path):
            name, _, commit = m["ref"].partition("@")
            pins.setdefault(name, set()).add(f"{commit}{m['rest']}")
    assert pins and all(len(p) == 1 for p in pins.values()), pins


def test_the_weekly_scan_judges_published_images_as_the_release_gate_does():
    ci, scan = (text(GITHUB / "workflows" / name) for name in ("ci.yml", "scan.yml"))
    trivy = {image for t in (ci, scan) for image in TRIVY.findall(t)}
    assert len(trivy) == 1, "one Trivy, pinned once in each workflow"
    assert re.fullmatch(r"docker\.io/aquasec/trivy@sha256:[0-9a-f]{64}", trivy.pop())
    for t in (ci, scan):
        assert GATE_RULE in t and "--ignore-unfixed" in t

    built = load(GITHUB / "workflows" / "ci.yml")["jobs"]["image"]["strategy"]["matrix"]
    scanned = load(GITHUB / "workflows" / "scan.yml")["jobs"]["scan"]["strategy"]["matrix"]
    assert sorted(c["component"] for c in built["include"]) == sorted(scanned["component"])


def test_the_weekly_scan_runs_on_a_schedule_or_by_hand_and_writes_nothing():
    scan = load(GITHUB / "workflows" / "scan.yml")
    assert scan["on"]["schedule"][0]["cron"] and "workflow_dispatch" in scan["on"]
    assert scan["permissions"] == {"contents": "read"}
    assert "permissions" not in scan["jobs"]["scan"]


def test_downloaded_tools_are_checked_against_a_checksum():
    ci = text(GITHUB / "workflows" / "ci.yml")
    assert "releases/latest" not in ci
    assert re.search(r"KUBECONFORM_SHA256: [0-9a-f]{64}\n", ci)
    assert 'echo "$KUBECONFORM_SHA256  kubeconform.tar.gz" | sha256sum --check --strict' in ci


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_python_tools_are_installed_at_exact_versions(path):
    """A hash-locked file, or exact versions. Only the project's test tools install by its ranges,
    on top of the lock (tests/unit/test_requirements_lock.py)."""
    for args in re.findall(r"pip install (.+)", text(path)):
        if args == '-e ".[dev]"' or args.startswith("--require-hashes "):
            continue
        assert all("==" in a for a in args.split()), f"pip install {args}"


def test_ci_requirements_pin_every_package_to_a_version_and_its_hashes():
    entries = text(GITHUB / "ci-requirements.txt").replace("\\\n", " ").splitlines()
    entries = [e for e in entries if e.strip() and not e.startswith("#")]
    assert {e.split("==")[0] for e in entries} >= {"httpx", "pyyaml"}
    for entry in entries:
        requirement, *options = entry.split()
        assert re.fullmatch(r"[a-z0-9-]+==[\w.]+", requirement), requirement
        assert options and all(re.fullmatch(r"--hash=sha256:[0-9a-f]{64}", o) for o in options)


def dependabot_updates() -> list[dict]:
    return yaml.safe_load(text(GITHUB / "dependabot.yml"))["updates"]


def where(update: dict) -> tuple[str, ...]:
    return tuple(update["directories"]) if "directories" in update else (update["directory"],)


def test_dependabot_proposes_updates_to_every_kind_of_pin():
    assert {(u["package-ecosystem"], where(u)) for u in dependabot_updates()} == {
        ("github-actions", ("/",)),
        ("pip", ("/.github",)),
        ("docker", ("/",)),  # the Containerfiles' FROM lines
        # the images the stack runs (tests/unit/test_image_pins.py)
        (
            "docker",
            ("/infra/k8s/base", "/infra/k8s/overlays/kind", "/infra/helm/nexusgate", "/loadtest"),
        ),
    }


def test_every_base_image_is_pinned_by_digest():
    """A tag moves whenever upstream rebuilds it; a digest is the content. Dependabot reads
    Containerfile* names and `image:tag@sha256:digest`, and proposes new digests of the tag."""
    containerfiles = sorted(ROOT.glob("Containerfile*"))
    assert [p.name for p in containerfiles] == [
        "Containerfile",
        "Containerfile.demo",
        "Containerfile.llm",
    ]
    bases = {}
    for path in containerfiles:
        froms = re.findall(r"^FROM (.+)$", text(path), re.MULTILINE)
        assert len(froms) == 1, path.name
        assert re.fullmatch(
            r"[a-z0-9.-]+\.[a-z]+/[a-z0-9./_-]+:[\w.-]+@sha256:[0-9a-f]{64}", froms[0]
        )
        bases[path.name] = froms[0]
    assert bases["Containerfile"] == bases["Containerfile.demo"]  # the demo matches production


def test_dependabot_leaves_deliberate_base_changes_to_people():
    """New digests, yes. Python 3.12 means relocking requirements.lock first, and a new major
    version of the model server means re-running the answer eval first."""
    (docker,) = [
        u for u in dependabot_updates() if where(u) == ("/",) and u["package-ecosystem"] == "docker"
    ]
    assert docker["ignore"] == [
        {
            "dependency-name": "library/python",
            "update-types": ["version-update:semver-major", "version-update:semver-minor"],
        },
        {"dependency-name": "ggml-org/llama.cpp", "update-types": ["version-update:semver-major"]},
    ]
    assert "python:3.11-slim@" in text(ROOT / "Containerfile")
    assert "ghcr.io/ggml-org/llama.cpp:server-v0." in text(ROOT / "Containerfile.llm")
