# Build with Podman:  podman build -t localhost/nexusgate-api:dev .
# Image names are fully qualified: Podman refuses ambiguous short names when it can't prompt.
# The base is pinned by digest (Python 3.11.18, Debian 13), so it changes only through a change to
# this line: the tag alone moves whenever upstream rebuilds it. Dependabot proposes new digests of
# 3.11-slim (.github/dependabot.yml); Debian's fixes still arrive at every build, below.
FROM docker.io/library/python:3.11-slim@sha256:d53230baf257e695b3d3096b8bfe47bb24ebde171eb74b9d3c5164cf017849cf

ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG RERANKER_MODEL=Xenova/ms-marco-MiniLM-L-6-v2

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Use LiteLLM's bundled price map instead of fetching it from GitHub on every start.
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    NEXUSGATE_MODEL_CACHE_DIR=/opt/models \
    NEXUSGATE_EMBEDDING_MODEL=${EMBEDDING_MODEL} \
    NEXUSGATE_RAG_RERANKER_MODEL=${RERANKER_MODEL}

WORKDIR /srv

# Security fixes first: Debian's point updates land here without waiting for the base image to be
# rebuilt. CI scans the result and refuses to publish an image with a fixable HIGH or CRITICAL
# vulnerability.
RUN apt-get update && apt-get upgrade -y && rm -rf /var/lib/apt/lists/*

# Dependencies next, so code changes don't invalidate the layer: the exact files in
# requirements.lock (scripts/lock_deps.py), each checked against its hash, wheels only so nothing
# is built from source with build tools fetched unpinned. A new release of a dependency reaches
# the image only through a change to the lock. It also replaces the base image's setuptools, whose
# vendored copies of wheel and jaraco.context were where that image's fixable HIGH findings were.
# The pip that installs it is locked as well: the base image's own is older and moves with its tag.
COPY requirements-pip.lock requirements.lock ./
RUN pip install --require-hashes --only-binary :all: -r requirements-pip.lock \
    && pip install --require-hashes --only-binary :all: -r requirements.lock

# Bake the embedding and reranking models into the image: pods never download weights at startup
# and can run without internet access. Before the app code, so code changes don't re-download.
RUN python -c "\
from fastembed import TextEmbedding; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('${EMBEDDING_MODEL}', cache_dir='/opt/models'); \
TextCrossEncoder('${RERANKER_MODEL}', cache_dir='/opt/models')" \
    && chmod -R a+rX /opt/models
ENV HF_HUB_OFFLINE=1

COPY pyproject.toml ./
COPY app ./app
COPY config ./config
# Built with the locked setuptools, not build tools fetched for an isolated build. pyproject.toml
# names README.md as the package's readme, and an empty one does. Then pip leaves: nothing runs it
# at runtime, and it vendors its own copies of urllib3, msgpack and pkg_resources, which a
# vulnerability scan rightly counts against the image.
RUN touch README.md && pip install --no-deps --no-build-isolation . && pip uninstall -y pip

RUN useradd --create-home --uid 10001 nexus
USER 10001

EXPOSE 8000
# No HEALTHCHECK: it isn't part of the OCI image format Podman builds by default, and Kubernetes
# probes /healthz and /readyz instead (infra/k8s/base/api.yaml).
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
