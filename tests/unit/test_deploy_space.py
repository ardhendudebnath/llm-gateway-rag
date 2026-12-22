"""The Space gets everything Containerfile.demo copies: Hugging Face builds it from those files
alone, so anything missing fails the build there, after the upload."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def deploy_space():
    spec = importlib.util.spec_from_file_location(
        "deploy_space", ROOT / "scripts" / "deploy_space.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_copied_sources_are_read_from_the_containerfile(deploy_space, tmp_path):
    containerfile = tmp_path / "Containerfile"
    containerfile.write_text(
        "FROM scratch\nCOPY --chown=1000 a.lock b.lock ./\n# COPY not-this ./\nCOPY app ./app\n"
    )
    assert deploy_space.copied(containerfile) == ["a.lock", "b.lock", "app"]


def test_the_space_gets_everything_the_demo_build_copies(deploy_space, tmp_path):
    files = {p.as_posix() for p in deploy_space.stage(tmp_path, "abc1234")}

    sources = deploy_space.copied(ROOT / "Containerfile.demo")
    assert {"requirements-pip.lock", "requirements.lock", "pyproject.toml"} <= set(sources)
    for source in sources:
        if (ROOT / source).is_dir():
            assert any(f.startswith(f"{source}/") for f in files), source
        else:
            assert source in files
            assert (tmp_path / source).read_bytes() == (ROOT / source).read_bytes()
    assert {"Dockerfile", "README.md", "app/main.py", "config/routes.yaml"} <= files
    assert not any("__pycache__" in f for f in files)
    assert (tmp_path / "Dockerfile").read_bytes() == (ROOT / "Containerfile.demo").read_bytes()
    assert "Deployed from commit `abc1234`." in (tmp_path / "README.md").read_text("utf-8")
