"""Write requirements.lock: every package the API image installs, at one version, with its hashes.

pyproject.toml states what the app works with (ranges); the lock states what ships. Both
Containerfiles and CI's test job install it with --require-hashes, so the image and the tests run
the same files, and a new release of any dependency reaches the image only through a change to
this file.

The versions come from something that has already resolved them for the image's platform
(CPython 3.11 on Linux x86_64), never from this machine:

  --sbom FILE     a CycloneDX SBOM of a built image: CI uploads one per build, and every release
                  carries one as a signed attestation. Pins exactly what that image shipped.
  --report FILE   a pip installation report, for a fresh resolution (to take updates), made in
                  the image's own pinned base:
                    base=$(sed -n 's/^FROM //p' Containerfile)
                    podman run --rm -v "$PWD:/src" -w /src "$base" \\
                      pip install --quiet --dry-run --ignore-installed --report report.json \\
                      ".[embeddings]" setuptools wheel

The hashes come from PyPI: every file of each version that a CPython 3.11 install on glibc Linux,
x86_64, could choose, and the source archive. Then it checks the set is closed: every requirement
of every package, for that platform, is in it at a version that satisfies it.

It also writes requirements-pip.lock: the pip the images install first, to install the rest. The
base image's own pip is older than the wheels it would install, and moves with the image's tag.

    python scripts/lock_deps.py --sbom sbom.cdx.json --pip 26.3.1
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "requirements.lock"
PIP_LOCK = ROOT / "requirements-pip.lock"
EXTRAS = ["embeddings"]  # the optional dependencies the image installs
# The image is Debian 13 (glibc 2.41); CI's runner is Ubuntu 24.04 (glibc 2.39).
PLATFORMS = [f"manylinux_2_{minor}_x86_64" for minor in range(41, 4, -1)] + [
    "manylinux2014_x86_64",
    "manylinux2010_x86_64",
    "manylinux1_x86_64",
    "linux_x86_64",
]
SUPPORTED = set(cpython_tags((3, 11), ["cp311"], PLATFORMS)) | set(
    compatible_tags((3, 11), "cp311", PLATFORMS)
)
TARGET = {
    **default_environment(),
    "implementation_name": "cpython",
    "platform_python_implementation": "CPython",
    "python_version": "3.11",
    "python_full_version": "3.11.18",  # the pinned base image's (Containerfile)
    "sys_platform": "linux",
    "platform_system": "Linux",
    "platform_machine": "x86_64",
    "os_name": "posix",
}
APP = canonicalize_name("nexusgate")


def from_sbom(path: Path) -> dict[str, str]:
    """Installed distributions in a Trivy CycloneDX SBOM: not copies vendored inside another
    package (setuptools carries a dozen), and not the app itself."""
    pins: dict[str, str] = {}
    for component in json.loads(path.read_text("utf-8-sig"))["components"]:
        if not component.get("purl", "").startswith("pkg:pypi/"):
            continue
        props = {p["name"]: p["value"] for p in component.get("properties", [])}
        if "/_vendor/" in props.get("aquasecurity:trivy:FilePath", ""):
            continue
        add(pins, component["name"], component["version"])
    return pins


def from_report(path: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    for item in json.loads(path.read_text("utf-8"))["install"]:
        add(pins, item["metadata"]["name"], item["metadata"]["version"])
    return pins


def add(pins: dict[str, str], name: str, version: str) -> None:
    name = canonicalize_name(name)
    if name in (APP, "pip"):  # pip is locked apart: it installs the rest, then leaves the image
        return
    if pins.setdefault(name, version) != version:
        sys.exit(f"{name} is listed at both {pins[name]} and {version}")


def release(client: httpx.Client, name: str, version: str) -> dict:
    r = client.get(f"https://pypi.org/pypi/{name}/{version}/json")
    r.raise_for_status()
    return r.json()


def installable(filename: str) -> bool:
    if not filename.endswith(".whl"):
        return True  # the source archive
    return bool(parse_wheel_filename(filename)[3] & SUPPORTED)


def check_closed(pins: dict[str, str], releases: dict[str, dict]) -> list[str]:
    """Walk the requirements from pyproject.toml down, with the extras each asks for, then from
    anything pinned that nothing required: pip checks the requirements of every package it
    installs."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    roots = list(project["dependencies"])
    for extra in EXTRAS:
        roots += project["optional-dependencies"][extra]

    problems, seen = [], set()

    def walk(todo: list[tuple[Requirement, str]]) -> None:
        while todo:
            req, parent = todo.pop()
            name = canonicalize_name(req.name)
            if name not in pins:
                problems.append(f"{parent} needs {req}, which is not pinned")
                continue
            if not req.specifier.contains(Version(pins[name]), prereleases=True):
                problems.append(f"{parent} needs {req}, pinned {pins[name]}")
            for extra in ["", *sorted(req.extras)]:
                if (name, extra) in seen:
                    continue
                seen.add((name, extra))
                for spec in releases[name]["info"].get("requires_dist") or []:
                    child = Requirement(spec)
                    if extra and "extra" not in str(child.marker):
                        continue  # not the extra's own: walked with the empty extra
                    if child.marker is None or child.marker.evaluate({**TARGET, "extra": extra}):
                        todo.append((child, f"{name} {pins[name]}"))

    walk([(Requirement(r), "pyproject.toml") for r in roots])
    unused = sorted(set(pins) - {n for n, _ in seen})
    if unused:
        print(f"pinned but required by nothing: {', '.join(unused)} (kept, and checked)")
        walk([(Requirement(f"{n}=={pins[n]}"), "requirements.lock") for n in unused])
    return problems


def entry(name: str, version: str, release_: dict) -> list[str]:
    """`name==version` and the hash of every file a CPython 3.11 Linux x86_64 install could use;
    empty if it has none."""
    files = [f for f in release_["urls"] if installable(f["filename"])]
    hashes = sorted(f["digests"]["sha256"] for f in files)
    if not hashes:
        return []
    return [
        f"{name}=={version} \\",
        *[f"    --hash=sha256:{h} \\" for h in hashes[:-1]],
        f"    --hash=sha256:{hashes[-1]}",
    ]


def has_wheel(release_: dict) -> bool:
    return any(
        f["filename"].endswith(".whl") and installable(f["filename"]) for f in release_["urls"]
    )


def write(path: Path, header: list[str], lines: list[str]) -> None:
    path.write_text("\n".join(header + lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sbom", type=Path)
    source.add_argument("--report", type=Path)
    parser.add_argument(
        "--pip", required=True, help="the pip that installs the lock in the image builds"
    )
    parser.add_argument("--output", type=Path, default=LOCK)
    parser.add_argument("--source", help="where the versions came from, for the file's header")
    args = parser.parse_args()

    pins = from_sbom(args.sbom) if args.sbom else from_report(args.report)
    with httpx.Client(timeout=30, follow_redirects=True) as client, ThreadPoolExecutor(8) as pool:
        found = pool.map(lambda n: (n, release(client, n, pins[n])), sorted(pins))
        releases = dict(found)
        pip_release = release(client, "pip", args.pip)

    problems = check_closed(pins, releases)
    lines = []
    for name in sorted(pins):
        lock_entry = entry(name, pins[name], releases[name])
        if not lock_entry:
            problems.append(f"{name} {pins[name]} has no file for CPython 3.11 on Linux x86_64")
        lines += lock_entry
    no_wheel = [n for n in sorted(pins) if not has_wheel(releases[n])]
    if no_wheel:
        problems.append(f"no wheel, so pip would build from source: {', '.join(no_wheel)}")
    if problems:
        sys.exit("refusing to write the lock:\n  " + "\n  ".join(problems))

    source = args.source or (args.sbom or args.report).name
    header = [
        "# Every package the API image installs, for CPython 3.11 on Linux x86_64, with the",
        "# hash of each file pip may choose. Installed with --require-hashes by both",
        "# Containerfiles and CI's test job. Generated by scripts/lock_deps.py: regenerate",
        "# it, don't edit it by hand.",
        f"# Versions from {source}.",
    ]
    write(args.output, header, lines)
    pip_lock = args.output.with_name(PIP_LOCK.name)
    header = [
        "# The pip that installs requirements.lock in the image builds, installed first: the",
        "# base image's own pip is older and moves with its tag. Generated by",
        "# scripts/lock_deps.py.",
    ]
    write(pip_lock, header, entry("pip", args.pip, pip_release))
    print(f"wrote {args.output.name}: {len(pins)} packages, closed, all with wheels")
    print(f"wrote {pip_lock.name}: pip {args.pip}")


if __name__ == "__main__":
    main()
