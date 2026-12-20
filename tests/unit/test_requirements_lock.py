"""requirements.lock is what ships: complete for pyproject.toml, hashed, installed the same way by
both images and CI's tests, and (in CI) what the tests actually ran against."""

import importlib.util
import json
import os
import re
import tomllib
from importlib import metadata
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "requirements.lock"
PIP_LOCK = ROOT / "requirements-pip.lock"
INSTALL = "--require-hashes --only-binary :all: -r "
INSTALL_LOCK = f"pip install {INSTALL}requirements.lock"


def locked(path: Path = LOCK) -> dict[str, tuple[str, list[str]]]:
    entries: dict[str, tuple[str, list[str]]] = {}
    for line in path.read_text("utf-8").replace("\\\n", " ").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        requirement, *options = line.split()
        name, _, version = requirement.partition("==")
        assert name not in entries, f"{name} is listed twice"
        entries[name] = (version, options)
    return entries


@pytest.mark.parametrize("path", [LOCK, PIP_LOCK], ids=lambda p: p.name)
def test_every_package_is_pinned_with_its_hashes(path):
    entries = locked(path)
    assert list(entries) == sorted(entries)
    for name, (version, options) in entries.items():
        assert name == canonicalize_name(name) and Version(version)
        assert options and all(re.fullmatch(r"--hash=sha256:[0-9a-f]{64}", o) for o in options)


def test_pip_is_locked_apart_from_what_it_installs():
    """The images install pip first, then the rest with it; the API image then removes it."""
    assert list(locked(PIP_LOCK)) == ["pip"]
    assert "pip" not in locked() and len(locked()) > 100


def test_the_lock_satisfies_everything_pyproject_asks_for():
    """A dependency added to pyproject.toml, or a range tightened, without regenerating the lock
    fails here rather than in an image build."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    entries = locked()
    for spec in project["dependencies"] + project["optional-dependencies"]["embeddings"]:
        req = Requirement(spec)
        name = canonicalize_name(req.name)
        assert name in entries, f"{req} is not in requirements.lock: regenerate it"
        version = Version(entries[name][0])
        assert req.specifier.contains(version, prereleases=True), f"{req}, locked {version}"


@pytest.mark.parametrize("containerfile", ["Containerfile", "Containerfile.demo"])
def test_images_install_the_lock_and_build_the_app_with_nothing_fetched(containerfile):
    text = (ROOT / containerfile).read_text("utf-8")
    installs = [args.strip() for args in re.findall(r"pip install ([^&\n\\]+)", text)]
    assert installs == [
        f"{INSTALL}requirements-pip.lock",
        f"{INSTALL}requirements.lock",
        "--no-deps --no-build-isolation .",
    ]
    assert "COPY requirements-pip.lock requirements.lock ./" in text


def test_ci_tests_run_on_the_locked_versions():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text("utf-8")
    assert ci.index(INSTALL_LOCK) < ci.index('pip install -e ".[dev]"')


@pytest.mark.skipif(
    not os.environ.get("CI"), reason="only CI installs the lock; a dev venv is on its own platform"
)
def test_the_tests_ran_against_the_versions_the_image_ships():
    """The test tools install on top of the lock, and could move a package it pins."""
    moved = {}
    for name, (version, _) in locked().items():
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = None
        if installed != version:
            moved[name] = f"locked {version}, installed {installed}"
    assert not moved


# ------------------------------------------------------------------ scripts/lock_deps.py


@pytest.fixture(scope="module")
def lock_deps():
    spec = importlib.util.spec_from_file_location("lock_deps", ROOT / "scripts" / "lock_deps.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("filename", "kept"),
    [
        ("pydantic_core-2.50.5-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl", True),
        ("tokenizers-0.23.3-cp39-abi3-manylinux_2_28_x86_64.whl", True),  # stable ABI
        ("httpx-0.29.0-py3-none-any.whl", True),
        ("httpx-0.29.0.tar.gz", True),  # the source archive
        ("numpy-2.4.6-cp311-cp311-musllinux_1_2_x86_64.whl", False),  # not glibc
        ("numpy-2.4.6-cp312-cp312-manylinux_2_28_x86_64.whl", False),  # another Python
        ("numpy-2.4.6-cp311-cp311-manylinux_2_28_aarch64.whl", False),  # another CPU
        ("numpy-2.4.6-cp311-cp311-win_amd64.whl", False),
    ],
)
def test_the_lock_keeps_the_files_the_image_could_install(lock_deps, filename, kept):
    assert lock_deps.installable(filename) is kept


def test_an_sbom_gives_installed_packages_not_vendored_copies(lock_deps, tmp_path):
    def component(name, version, path):
        prop = {"name": "aquasecurity:trivy:FilePath", "value": path}
        return {"name": name, "version": version, "purl": f"pkg:pypi/{name}@{version}",
                "properties": [prop]}  # fmt: skip

    site = "usr/local/lib/python3.11/site-packages"
    sbom = tmp_path / "sbom.json"
    sbom.write_text(
        json.dumps(
            {
                "components": [
                    component("Typing_Extensions", "4.16.0", f"{site}/typing_extensions.dist-info"),
                    component("wheel", "0.46.3", f"{site}/setuptools/_vendor/wheel.dist-info"),
                    component("nexusgate", "0.3.1", f"{site}/nexusgate-0.3.1.dist-info"),
                    {"name": "zlib1g", "version": "1.3", "purl": "pkg:deb/debian/zlib1g@1.3"},
                ]
            }
        )
    )
    assert lock_deps.from_sbom(sbom) == {"typing-extensions": "4.16.0"}


def test_a_pip_report_gives_what_it_would_install(lock_deps, tmp_path):
    report = tmp_path / "report.json"
    install = [{"metadata": {"name": n, "version": v}} for n, v in
               [("PyYAML", "6.0.5"), ("nexusgate", "0.3.1"), ("pip", "26.3.1")]]  # fmt: skip
    report.write_text(json.dumps({"install": install}))
    assert lock_deps.from_report(report) == {"pyyaml": "6.0.5"}


def test_the_closure_check_finds_what_pip_would_refuse(lock_deps, tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\ndependencies = ["a>=1", "b[x]"]\n'
        '[project.optional-dependencies]\nembeddings = ["h"]\n'
    )
    monkeypatch.setattr(lock_deps, "ROOT", tmp_path)

    def release(*requires):
        return {"info": {"requires_dist": list(requires)}}

    pins = {"a": "1.0", "b": "1.0", "c": "2.0", "f": "1.0", "h": "1.0"}
    releases = {
        "a": release("c<2"),  # pinned, but too new
        "b": release('d; extra == "x"', 'e; python_version < "3.11"', 'z; extra == "y"'),
        "c": release(),
        "f": release("g"),  # nothing requires f, but pip installs it, so g must be there
        "h": release('c; sys_platform == "win32"'),  # not on Linux
    }
    assert sorted(lock_deps.check_closed(pins, releases)) == [
        "a 1.0 needs c<2, pinned 2.0",
        'b 1.0 needs d; extra == "x", which is not pinned',
        "f 1.0 needs g, which is not pinned",
    ]
