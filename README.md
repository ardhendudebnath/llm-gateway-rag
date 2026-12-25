# NexusGate

[![CI](https://github.com/ardhendudebnath/llm-gateway-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/ardhendudebnath/llm-gateway-rag/actions/workflows/ci.yml)

**NexusGate is a self-hosted LLM gateway and RAG backend: one OpenAI-compatible API in front of several model providers, with automatic fallback, circuit breakers and a tenant-isolated semantic cache.** Documents uploaded to it are ingested by background workers into Qdrant, and questions about them get reranked answers with numbered citations — either in one retrieval, or from a multi-step agent that plans its own searches and reviews its draft before answering. Every request is authenticated, rate-limited, metered in tokens and dollars, traced and exported to Prometheus, and the whole stack runs on Kubernetes, load-tested and chaos-tested.

**Try it in one container** (offline mock providers, no API keys, nothing to pay for):

```bash
podman build -f Containerfile.demo -t nexusgate-demo . && podman run --rm -p 7860:7860 nexusgate-demo
```

Then open http://localhost:7860. The page gives you an API key and curl commands to paste; `docker` works in place of `podman`.

<!-- Live demo: add the public URL here once it is deployed (see "Deploying the demo"). -->

![NexusGate walkthrough: a provider call, a cache hit, fallback, a queued upload, a cited RAG answer, spend](docs/demo.gif)

<sub>A real run of <a href="scripts/demo.py"><code>scripts/demo.py</code></a> against the Kubernetes stack, replayed at recorded speed.</sub>

**[Watch the demo video](docs/demo.mp4)** (68 seconds, no sound): the same walkthrough, then the Grafana dashboard live while the primary provider goes down under load and comes back, with no failed requests.

```mermaid
flowchart LR
    C[Client / OpenAI SDK] --> G[API Gateway<br/>FastAPI]
    G -->|auth + token bucket| R[(Redis)]
    G --> SC{Semantic cache<br/>Redis vectors}
    SC -- hit --> C
    SC -- miss --> RT[LLM Router<br/>fallback + circuit breaker]
    RT --> A[Anthropic]
    RT --> O[OpenAI]
    RT --> V[Self-hosted Qwen2.5-1.5B<br/>llama.cpp, 4-bit, CPU]
    G -->|/v1/rag/answer| RAG[RAG orchestrator<br/>embed · Qdrant · rerank]
    RAG --> QD[(Qdrant)]
    RAG -->|augmented prompt| SC
    G -->|/v1/agents/research| AG[Research agent<br/>plan · retrieve · draft<br/>critique · revise]
    AG --> RAG
    U[Document upload] -->|202 + job id| Q[[Celery queue<br/>Redis]]
    Q --> W[Ingestion workers<br/>parse · chunk · embed]
    W --> QD
    W -. failed after retries .-> DLQ[[Dead-letter queue]]
    G --> P[Prometheus → Grafana]
    P --> AM[Alertmanager] -->|webhook| G
    G -. optional .-> LF[Langfuse traces]
```
<sub>Dashed arrows are optional (tracing) or failure-only (dead letters) paths.</sub>

## Headline numbers

Measured on one 12-vCPU laptop shared by every component, with Locust running inside the cluster. Method, raw results and limitations: [loadtest/README.md](loadtest/README.md) and [eval/README.md](eval/README.md).

| What | Result |
|---|---|
| Whole mix, p95 under 500 ms, <1% errors | **123.5 req/s** at 150 users, p95 460 ms |
| Chat throughput, p95 under 500 ms, <1% errors | **156.8 req/s**, up from 20.6 before the load-test fixes; median of 3 interleaved runs 154.6 (spread 5%) |
| Streaming, time to first token | **36 ms p50, 170 ms p95** at 200 users, 0 errors; 180 ms / 1.2 s at 400 |
| RAG, p95 under 1 s | **not met**, but recovered most of the way: 1.4 s at 100 users after cutting the reranker's candidate list from 20 to 12, from 2.2 s before, with identical retrieval accuracy. An A/B in one sitting also took RAG answer p95 from 2.8 s to 1.8 s and whole-mix throughput up 17% at 150 users. The rest of the gap to the 960 ms on record is the retrieval corpus having grown ([why](loadtest/README.md#findings)) |
| Primary provider killed under traffic | **0 user-visible failures** in 2,100 requests; breakers opened 0.9 s after the fault |
| Retrieval quality, 102 labelled questions, 227 chunks | dense **recall@5 0.873** → hybrid **1.000**; identifier-only queries 0.722 → 1.000 |
| Answer quality, self-hosted 1.5B model, 102 labelled + 14 unanswerable questions | **77.5%** answered correctly (89% of paraphrases, 50% of bare identifiers); cites a passage **4%** of the time; declines **8 of 14** unanswerable questions. Scored deterministically; agrees with a hand review on 99/102 ([eval/ANSWERS.md](eval/ANSWERS.md)) |
| Self-hosted model on CPU (Qwen2.5-1.5B, 4-bit) | **0.2 s** to first token and **25–28 tokens/s** for a short question ([measured](loadtest/SELF_HOSTED.md)); a RAG answer takes **4.2–4.6 s** (p50) from 3 passages, 7.1–7.3 s from 5, which it answers no better from ([eval](eval/ANSWERS.md#fewer-passages)) |
| Tests | **766** (unit, integration, provider contracts), **97% coverage**, no network access, no API spend |

The load test found a real breaking point. Unbounded model inference OOM-killed the API at 50 users, with 74% errors. Bounding it with backpressure and graceful degradation took it to 0 errors at 200 users and 6× the throughput (see [Design decisions](#design-decisions)).

It also found a measurement problem worth more than the numbers. Re-running it after adding streaming, hybrid retrieval, canary routing and pooled circuit state showed what looked like a 42% throughput regression; it was three artifacts stacked — an autoscaler that had taken the API to six pods, a load-test tenant that accumulated every corpus ever ingested, and cold ONNX sessions inside a 45-second window. Repeating each level three times showed the first pass is the worst at every load and later passes agree within ~1%. Levels now start with a discarded warm-up, runs record how many pods served them, and repeated levels report their spread. The one regression that survived scrutiny is RAG tail latency, and the cause is the eval corpus I grew, not the gateway: [loadtest/README.md](loadtest/README.md#findings) has the per-condition numbers.

## Quickstart

There are four ways to run it, from quickest to most complete.

### 1. The one-container demo

This is the command at the top: the gateway, Redis, an in-process Qdrant and the real embedding and reranking models in one image ([`Containerfile.demo`](Containerfile.demo)). A fictional engineering handbook is pre-loaded for RAG. It is locked down so it can be put on the internet as is: mock providers only, one shared rate-limited key, uploads off (see [the design notes](#a-public-demo-thats-safe-to-expose)).

### 2. The full stack on Kubernetes

This runs 2 API replicas, a Celery worker, a self-hosted model (Qwen2.5-1.5B-Instruct on llama.cpp, CPU only), Redis, Qdrant, Prometheus, Alertmanager and Grafana on a local Kubernetes cluster: [kind](https://kind.sigs.k8s.io/) on [Podman](https://podman.io/). No Docker needed.

**Prerequisites:** Podman, kind and kubectl.
- On Windows: `winget install RedHat.Podman Kubernetes.kind Kubernetes.kubectl` (Podman uses WSL2).
- If PowerShell blocks the script, run it as `powershell -ExecutionPolicy Bypass -File .\scripts\cluster-up.ps1`.

```bash
cp .env.example .env              # optional: ANTHROPIC_API_KEY / OPENAI_API_KEY for real providers
./scripts/cluster-up.sh           # Windows: .\scripts\cluster-up.ps1
```

That one command does the following:
- Creates a rootful Podman machine if needed, then a kind cluster.
- Builds the images from the [`Containerfile`](Containerfile) and [`Containerfile.llm`](Containerfile.llm) with Podman and loads them into kind. The model image's first build downloads its ~1 GB of weights.
- Creates the Secret from `.env`, generating any admin, JWT or Qdrant secrets that `.env` lacks, and prints the admin token at the end.
- Applies the [kustomize overlay](infra/k8s/overlays/kind).

The embedding and reranking models are baked into the API image and the language model into its own, so pods never download weights. Re-running rebuilds the images and rolls the pods. `scripts/cluster-down.sh` (or `.ps1`) deletes the cluster.

Once it is up:
- API docs: http://localhost:8000/docs
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (the **NexusGate** dashboard is provisioned automatically)

Check the running stack end to end. There are no API keys and no spend: the mock routes, and with `--self-hosted` the local model too, its answers checked for content:

```bash
python scripts/smoke_test.py --admin-token "$ADMIN_TOKEN" --prometheus-url http://localhost:9090 --self-hosted
```

The `mock`, `chaos` and `local` routes work with **no API keys**, and so does `default`: it falls through the paid providers to the self-hosted model.

```bash
# 1. Issue an API key (the admin token is printed by cluster-up)
curl -s -X POST localhost:8000/v1/admin/keys \
  -H "X-Admin-Token: $ADMIN_TOKEN" -H "Content-Type: application/json" \
  -d '{"tenant_id": "acme", "name": "demo"}'

# 2. Chat. The second identical call is a cache hit: $0, no provider call.
curl -s localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer ng_..." -H "Content-Type: application/json" \
  -d '{"model": "mock", "messages": [{"role": "user", "content": "What is a circuit breaker?"}]}'

# 3. Watch fallback: the primary of `chaos` always fails, so the secondary answers.
#    After 3 failures the breaker opens and the broken deployment is skipped outright.
curl -s localhost:8000/v1/chat/completions -H "Authorization: Bearer ng_..." \
  -H "Content-Type: application/json" \
  -d '{"model": "chaos", "cache": false, "messages": [{"role": "user", "content": "ping"}]}'

# 4. A real answer from the self-hosted model: seconds, not milliseconds, and $0.
curl -s localhost:8000/v1/chat/completions -H "Authorization: Bearer ng_..." \
  -H "Content-Type: application/json" \
  -d '{"model": "local", "messages": [{"role": "user", "content": "What is backpressure?"}]}'

# 5. Usage and spend, including $ saved by the cache and self-hosted requests counted apart
curl -s localhost:8000/v1/usage -H "Authorization: Bearer ng_..."
```

RAG over your own documents (PDF, Markdown or text):

```bash
# Upload: returns 202 with a job id; a worker parses, chunks and embeds it
curl -s localhost:8000/v1/rag/documents -H "Authorization: Bearer ng_..." \
  -F file=@eval/corpus/incident-response.md

# Poll the job: queued -> processing -> done (or failed, with the reason)
curl -s localhost:8000/v1/rag/jobs/<job_id> -H "Authorization: Bearer ng_..."

# Search: vector top-20, reranked by a cross-encoder, top 5 returned
curl -s localhost:8000/v1/rag/search -H "Authorization: Bearer ng_..." \
  -H "Content-Type: application/json" -d '{"query": "when is a postmortem due?"}'

# Answer with numbered citations, through the normal gateway path (fallback, cache, metering)
curl -s localhost:8000/v1/rag/answer -H "Authorization: Bearer ng_..." \
  -H "Content-Type: application/json" \
  -d '{"question": "When is a postmortem due?", "model": "default"}'

# Or let the agent plan the searches, draft, criticise itself and revise.
# The response lists every transition it took, and what the run cost.
curl -s localhost:8000/v1/agents/research -H "Authorization: Bearer ng_..." \
  -H "Content-Type: application/json" \
  -d '{"question": "How do we handle a SEV1?", "model": "default"}'
```

Because the API is OpenAI-compatible, existing SDKs work unchanged:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="ng_...")
client.chat.completions.create(model="mock", messages=[{"role": "user", "content": "hi"}])

for chunk in client.chat.completions.create(  # streaming, same as any OpenAI endpoint
    model="mock", messages=[{"role": "user", "content": "hi"}], stream=True
):
    print(chunk.choices[0].delta.content or "", end="")
```

### 3. On a real cluster, with Helm

```bash
helm install nexusgate oci://ghcr.io/ardhendudebnath/charts/nexusgate \
  --namespace nexusgate --create-namespace --set secrets.existingSecret=nexusgate-secrets
```

That installs the newest release; `--version X.Y.Z` pins one, and `infra/helm/nexusgate` from a
clone works the same. The [chart](infra/helm/nexusgate) installs the API and workers, and with
`--set llm.enabled=true` the self-hosted model, so `local` and the keyless fallback of `default` work
there too. It bundles Redis and Qdrant or points at managed ones, and hands monitoring to the
cluster's own Prometheus Operator instead of shipping a second Prometheus. It refuses to install without secrets rather than
inventing them. [Its README](infra/helm/nexusgate/README.md) covers what differs from the laptop
stack and why.

Each release tag publishes the chart and its two images (the API's and the model's) together under
one version, and the chart pulls the images of its own release. No image is published until it has
run the way the chart runs it, with production settings, non-root on a read-only filesystem
([`scripts/check_image.py`](scripts/check_image.py)): the API passes the smoke test against real
Redis Stack, Qdrant and a worker, and the model loads and answers. No chart is published until its
images are.

### 4. Local development (no cluster)

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"   # Windows: .venv\Scripts\pip
# On Linux with Python 3.11, install the versions the image ships first, as CI does:
#   .venv/bin/pip install --require-hashes --only-binary :all: -r requirements.lock
pytest --cov
uvicorn app.main:create_app --factory --reload               # needs a Redis on localhost:6379
```

## Demo walkthrough

[`scripts/demo.py`](scripts/demo.py) tells the whole story in eight narrated steps, paced for a screen recording:
1. Readiness.
2. A chat request goes to a provider.
3. The same question again is a semantic-cache hit: $0 and a few milliseconds.
4. A failing provider, and the fallback that answers.
5. An upload that is queued and then ingested by a worker.
6. A cited RAG answer.
7. An agent run: the path it took through the graph, and what it cost.
8. Spend and cache savings.

It uses only the offline routes, so it costs nothing.

```bash
# Against the one-container demo: paste the key from the landing page
python scripts/demo.py --base-url http://localhost:7860 --key ng_...

# Against the Kubernetes stack: it mints a throwaway key and revokes it afterwards
python scripts/demo.py --admin-token "$ADMIN_TOKEN"
```

In the public demo, step 5 reports that uploads are disabled and moves on to the pre-loaded handbook. CI runs this same walkthrough against the demo image on every push.

### Recording the demo GIF and video

The GIF at the top is generated, not screen-captured. [`scripts/record_gif.py`](scripts/record_gif.py) runs the walkthrough, timestamps every line it prints, and replays them as terminal frames at the speed they appeared. Nothing is staged, and credentials never appear in the frames. Everything after `--` is passed to `demo.py`:

```bash
NEXUSGATE_ADMIN_TOKEN=... python scripts/record_gif.py -- --pace 1.2    # writes docs/demo.gif
```

[`scripts/record_video.py`](scripts/record_video.py) makes the video the same way. It replays the walkthrough, then photographs the Grafana dashboard once a second while it sends 30 requests/s, injects a fault into the primary provider and removes it again. That part plays at 5× speed and says so on screen, next to what the clients saw in the same second. The browser only sees Grafana's anonymous read-only view, and the run stops if a credential ever shows up in a frame's text. It needs the kind cluster and three packages the project doesn't:

```bash
pip install playwright imageio-ffmpeg pillow && playwright install chromium
NEXUSGATE_ADMIN_TOKEN=... python scripts/record_video.py    # writes docs/demo.mp4, about 6 minutes
```

### Deploying the demo

The demo image is self-contained, and the host needs to provide very little:
- **No volumes and no secrets.** Admin and JWT secrets are generated at start-up and never shown.
- **About 0.5 GB of memory** under light traffic (both ONNX models plus Redis).
- **A port.** It listens on `$PORT`, 7860 by default, which is what Hugging Face Spaces (Docker SDK) expects.

State lives in memory, so a restart resets the handbook, the usage counters and the shared key. For a demo, that is intended.

To put it on a free [Hugging Face Space](https://huggingface.co/docs/hub/spaces-sdks-docker):

```bash
hf auth login                                          # once; the token stays in the HF CLI's store
python scripts/deploy_space.py <hf-user>/nexusgate      # add --private to try it privately first
```

[`scripts/deploy_space.py`](scripts/deploy_space.py) stages exactly what `Containerfile.demo` needs, under the names a Space expects (a `Dockerfile` and a README with a config header). It uploads them, waits for Hugging Face to build and start the image, then checks `/readyz` on the public URL. Re-running it deploys the current code, and `--dry-run --stage-dir <dir>` shows what would be uploaded.

## API

| Endpoint | Auth | Purpose |
|---|---|---|
| `POST /v1/chat/completions` | key / JWT | OpenAI-shaped chat; response adds a `nexusgate` block (deployment, attempts, cost, cache hit) |
| ↳ with `"stream": true` | key / JWT | Server-sent events of `chat.completion.chunk`, ending in `data: [DONE]`; the last chunk carries usage and the `nexusgate` footer (time to first token, cost, attempts, and `interrupted` if the stream broke) |
| `GET /v1/models` | key / JWT | Route aliases usable as `model` |
| `POST /v1/auth/token` | API key | Exchange a key for a short-lived JWT |
| `GET /v1/usage?days=7` | key / JWT | Daily requests, tokens, $ spent, $ saved by cache, and cost per 1,000 split by cache hit / paid provider / self-hosted |
| `DELETE /v1/cache` | key / JWT | Purge the caller's tenant cache |
| `POST /v1/rag/documents` | key / JWT | Queue a PDF / Markdown / text file (multipart); **202** with a job; 413 over 10 MB, 415 unsupported or binary; 403 in the public demo |
| `GET /v1/rag/jobs[/{id}]` | key / JWT | Ingestion jobs: queued / processing / done / failed, with attempts and the failure reason |
| `GET /v1/rag/documents[/{id}]` | key / JWT | Your documents, newest first; one document's record |
| `DELETE /v1/rag/documents/{id}` | key / JWT | Delete a document and its chunks |
| `POST /v1/rag/search` | key / JWT | Top-k passages with vector and rerank scores |
| `POST /v1/rag/answer` | key / JWT | Grounded answer with numbered citations, from `top_k` passages (default: 3 on the self-hosted route, 5 elsewhere); no LLM call when nothing matches |
| `POST /v1/agents/research` | key / JWT | Multi-step agent: plans searches, drafts a cited answer, critiques and revises it; reports every transition and what the run cost |
| `GET /v1/agents/graph` | key / JWT | The agent's nodes, allowed transitions and a Mermaid diagram |
| `POST/GET/DELETE /v1/admin/keys` | admin token | Issue, list, revoke API keys |
| `GET /v1/admin/providers` | admin token | Route table, this replica's circuit-breaker states, and the cluster-wide view (open circuits, cooldown remaining, pooled failures) |
| `GET /v1/admin/routes` | admin token | The live route table, plus any canary and how it is faring |
| `PUT /v1/admin/routes/canary` | admin token | Send a share of traffic to a candidate route table |
| `POST /v1/admin/routes/canary/weight` | admin token | Turn the canary's share up or down |
| `POST /v1/admin/routes/canary/promote` | admin token | Make the canary the table for all traffic |
| `DELETE /v1/admin/routes/canary` | admin token | Withdraw it; everything returns to stable |
| `GET/DELETE /v1/admin/dead-letters` | admin token | Jobs that failed for good; inspect or clear |
| `GET /v1/admin/alerts` | admin token | Alerts Alertmanager has delivered, newest first |
| `GET/PUT/DELETE /v1/admin/faults[/{deployment}]` | admin token | Chaos testing: make a deployment fail on every replica (off unless enabled) |
| `POST /v1/alerts/webhook` | basic auth | Alertmanager receiver (admin token as the password) |
| `DELETE /v1/admin/cache` | admin token | Purge the whole cache |
| `GET /healthz`, `/readyz`, `/metrics` | none | Liveness, readiness (Redis + Qdrant), Prometheus |
| `GET /` | none | Demo mode only: landing page with the shared key and examples |

Every error uses one envelope: `{"error": {"type": ..., "message": ...}}`. A 429 carries `Retry-After`. A 503 from total provider failure includes each attempt.

## Design decisions

**Fallback lives in our router, not in LiteLLM.** LiteLLM is used only as a provider adapter, with `num_retries=0`. Retry, fallback and circuit breaking are ~150 lines in [`app/gateway/router.py`](app/gateway/router.py), so the behaviour is explicit and unit-tested, and every attempt shows up in the response and in metrics.

**Not every error triggers fallback.** Timeouts, 429s, 5xx and auth failures move on to the next deployment. A provider-side **400** fails fast: another vendor would reject the same malformed request, so the chain isn't burned. It also doesn't count against the breaker, because a bad request isn't an outage.

**Circuit breaker.** A deployment opens after N consecutive failures. After the cooldown it goes half-open and lets **exactly one** probe through; the probe's result either closes the breaker or reopens it for a fresh cooldown.

**Breaker state is shared across replicas, without a Redis round-trip per request.** The in-process breakers stay the hot path — skipping a dead deployment is a dictionary lookup — while [`app/gateway/breaker_cluster.py`](app/gateway/breaker_cluster.py) keeps them in agreement through five self-expiring keys. [Checked on two real pods](loadtest/SHARED_BREAKER.md) with fault injection, which found and fixed one gap the unit tests could not see.
- **Why bother:** with 2 replicas and a threshold of 3, a provider failing every other request has each replica counting 2 failures, neither opening its circuit, and six users getting errors. Pooled, the third failure anywhere opens it everywhere. A pod that starts during an outage inherits the open circuit instead of rediscovering it.
- **One replica probes, not all of them.** When the cooldown expires, whoever wins `SET NX` on the probe key sends the one probe; the others stay open until the next read tells them the answer. Otherwise every replica probes a provider that is probably still down. A failed probe re-opens the circuit for everyone; a successful one leaves an `ok` key the others close on. Without it, a success looked the same as an expired cooldown nobody had probed yet, so on the cluster the second pod probed again after the provider was already back.
- **The open key's TTL *is* the cooldown**, and pooled failures expire on their own, so there is no state to clean up and a failure from an idle hour ago cannot push a healthy deployment over the threshold.
- **Reads are amortised:** one pipelined read per refresh window (1 s) covers a whole fallback chain, not one read per request — the same trade as the fault table.
- **Redis is never in the way.** Every call is best-effort: if it cannot be reached, the local breakers keep their own counts and timers, which is exactly how the gateway behaved before any of this existed. A probe is taken rather than missed, because a circuit that never closes is worse than one extra probe.
- **The open-circuit gauge is corrected at every scrape**, from the shared state. A replica that goes idle during an outage gets no request to tell it the circuit closed, and on the cluster its stale `1` kept the alert firing after the provider was back ([before and after, on six pods](loadtest/SHARED_BREAKER.md#the-gauge-and-the-alert-on-an-idle-pod)). The scrape only reads, so it never claims the probe. The gauge stays at 1 between a cooldown's end and a successful probe; otherwise a provider that hangs until its timeout would keep resetting the alert's two-minute wait. If nothing calls the deployment, it drops to 0 three minutes after the cooldown.
- `GET /v1/admin/providers` shows both views: this replica's state, and the cluster's with the cooldown remaining. `NEXUSGATE_BREAKER_SHARED=false` turns it off for a single-replica deployment.

**The cache matches only the last user message semantically.** Tenant, route, temperature, max_tokens, system prompt and earlier turns are all hashed into an exact-match namespace. That way "answer in French" and "answer in English" can never share a cached answer, however close their embeddings are, and tenant A can never be served tenant B's response. Entries have a TTL, each namespace has a size cap, and there are purge endpoints. If the cache fails, requests are served uncached instead of erroring.

**Two vector-index backends behind one storage layout.** `redisearch` (an HNSW index in redis-stack) is what the Kubernetes stack runs. `bruteforce` (a numpy dot product) needs no extra infrastructure; the tests and the one-container demo use it.

**Rate limiting is one Lua script.** The token-bucket refill-and-take runs atomically inside Redis, so replicas sharing a Redis never overspend a bucket. A test fires 50 concurrent requests at a 10-token bucket and asserts that exactly 10 get through.

**Cost is metered per kind, not just blended.** `GET /v1/usage` reports cost per 1,000 requests for cache hits, paid provider calls and self-hosted deployments separately, because the blended number hides which lever moved it: a better hit rate and a shift onto your own GPU both push it down and cost completely different things to arrange. Self-hosted is a flag on the deployment ([`routes.yaml`](config/routes.yaml)), not an inference from a zero price, which a free API tier would also have.

**Only a SHA-256 of each API key is stored.** A Redis dump contains no usable credentials. JWTs are checked against the key record on every request, so revoking a key immediately kills its outstanding tokens. In `prod` the app refuses to start with the default secrets.

**RAG on Qdrant directly, no framework.** The pipeline is ~800 lines, docstrings included, in [`app/rag/`](app/rag), using `qdrant-client` and `fastembed` without LlamaIndex or LangChain. Every stage is small, injectable and unit-tested, and the retrieval eval runs the exact production code.
- **Chunking was chosen by measurement.** [Three strategies](app/rag/chunking.py) were compared on 102 labelled questions: fixed windows, sentence packing, and structure-aware chunks that start at every heading and carry a "title > heading path" prefix. Structure-aware won, and its margin grows with the corpus — +0.025 recall@5 on 70 chunks, +0.123 on 227.
- **The eval was saturated, so it was rebuilt.** Every config with a reranker scored recall@5 1.000 on the original 13 documents: with five slots and seventy candidates, retrieval is not a hard problem, and the number measured nothing. [`eval/generate_corpus.py`](eval/generate_corpus.py) adds several hundred generated documents in the same shapes, so a question about one error code competes with six hundred others. The same pipeline drops to **recall@5 0.873** there, and to **0.722 on queries that are nothing but an identifier**.
- **Retrieval is hybrid because dense retrieval fails at identifiers.** The nearest neighbours of `NG-1017` are the codes either side of it. [`app/rag/lexical.py`](app/rag/lexical.py) builds BM25 sparse vectors — 60 lines, no extra model, with Qdrant applying the IDF from its own statistics — and Qdrant fuses them with the dense ranking in one request. That takes recall@5 to **1.000 on all three question kinds at 14.7 ms**, where reranked dense retrieval reached 0.922 at 515 ms: fusion is better at *finding* the passage and ~35× cheaper than reranking to fix the same problem.
- **Rank fusion and score fusion do different jobs.** RRF ignores score magnitude, so a passage matched exactly (BM25 4.6 against 0.14 for its neighbours) counts only as "rank 1" and can lose a tie; DBSF normalises and adds, which puts it first far more often (hit@1 0.873 vs 0.794) but costs a point of recall. RRF is the default because recall decides whether an answer is possible at all, and because it assumes nothing about score distributions. `NEXUSGATE_RETRIEVAL_FUSION=dbsf` switches it.
- **The reranker now earns its place on ordering, not recall.** On fused candidates a cross-encoder lifts hit@1 from 0.794 to 0.922. Turning it off is a defensible trade the eval can price, which it was not before.
- **And fusion made the reranker cheaper.** Scoring 12 candidates instead of 20 is identical on every measure — recall@5 0.980, identifier-only recall 1.000, hit@1 0.922 — for 353 ms a query against 722, because fusion puts the answer near the top of the list and the tail of it was dead weight. Truncating each candidate instead is the trade that looks similar and isn't: it halves the cost too, but a table's answer is a *row*, so cutting the passage takes identifier-only recall from 1.000 to 0.833. Full method, numbers and limitations: [eval/README.md](eval/README.md).
- **Hybrid needs a collection that was created for it.** A sparse vector cannot be added to an existing Qdrant collection, so a deployment that predates this keeps working dense-only and says so once at start-up, rather than failing or silently returning worse results.
- **Multi-tenancy is enforced in the store.** It is one collection with a `tenant_id` payload index (`is_tenant=True`), and every query and delete carries a tenant filter. There is no code path that searches across tenants. A test proves tenant B can't retrieve or delete tenant A's documents.
- **Ingestion is idempotent.** Document ids are content hashes and point ids are UUIDv5 of (tenant, document, chunk), so re-uploads and retried jobs overwrite rather than duplicate.
- **Answers go through the normal chat path**, so they get fallback, circuit breaking, metering and the semantic cache. Retrieved passages sit in the system message, which is part of the cache namespace, so an answer is only reused when the *same* passages were retrieved. If nothing matches, the API says so without calling an LLM, so there is no cost and no invented answer.
- **Retrieved text is untrusted.** The prompt tells the model to treat passages as data and ignore instructions inside them. Uploads are type-checked, size-capped, and rejected if they contain NUL bytes (binaries disguised as text).
- **A 4× latency fix came from profiling.** Reranking first measured ~1 s per query: ONNX Runtime gave each model a 24-thread pool and the two pools fought over the CPU. Capping threads per model (`NEXUSGATE_MODEL_THREADS=4`) brought it to ~230 ms with identical scores.

**The agent is an explicit state graph, not a loop with a prompt.** `POST /v1/agents/research` plans its own searches, merges the results, drafts a cited answer, then critiques that draft against the passages and revises it. The [engine](app/agents/graph.py) is ~90 lines, with no agent framework, for the same reason RAG has none: every transition is inspectable and unit-tested.
- **The graph is data, and it is published.** `GET /v1/agents/graph` returns the nodes, the allowed transitions and a Mermaid diagram — all generated from the definition the service actually runs, so a picture of the agent can't drift from its behaviour.
- **A run is bounded in two ways.** A node may only move to a target its edges declare, so no prompt (and no model inventing a step name) can steer the run off the graph; and a step budget ends a critique/revise cycle that won't settle. A budgeted-out run still returns its last draft and its path, rather than failing.
- **Degrade per step, except when the failure dooms the run.** A failed plan falls back to searching for the question as asked, and a failed reviewer keeps the draft. But an unknown route, a bad request, shedding or every provider being down [fails immediately](app/agents/nodes.py), because paying for retrieval and a draft before hitting the same error is worse than failing now.
- **Every step goes through the gateway**, so the agent inherits fallback, circuit breaking, the cache, metering and tracing. Multi-step means multi-cost, so each response reports its own `llm_calls` and `cost_usd`, and each run is one trace with a completion per step.
- **Retrieved text stays untrusted at every step.** Each prompt that shows passages repeats that they are data, so a document can't steer the agent's later steps.
- **Every step caps its reply.** The client never sees the agent's own calls, so only the agent can bound them; the [eval](eval/ANSWERS.md#the-research-agent) caught a step 1,379 tokens into a loop at its timeout. A reply cut at its cap says so in the trace.
- **Measured against one-shot answers, it doesn't win — on a 1.5B model.** Same 116 questions, end to end: 69 correct against 74, 19 questions flipping where two identical one-shot runs differ by 5, for 3.4× the calls and latency. A reviewer as weak as the writer fixes some errors and introduces as many. The eval also found the reviewer flagging honest "I don't know" drafts as unanswered, so the revisions invented answers; the fix doubled honest refusals (3 → 7 of 12).

**Degrade before failing, and shed before falling over.** The load test showed that unbounded model inference takes the API down: dozens of simultaneous ONNX runs pushed the pods past their memory limit. Each model now sits behind an [`InferenceGate`](app/core/concurrency.py): a fixed number of inferences run at once, a bounded number wait, and the rest are refused immediately.
- **Callers degrade first.** A saturated reranker means vector order is returned; a saturated embedder means chat skips the cache and still answers.
- **Only requests with no fallback are shed**, with a 503 and `Retry-After`.
- **A dead connection to Qdrant is retried once, not returned as a 500.** The client pools keep-alive connections, and when Qdrant has closed one the next search fails mid-read though nothing is wrong. The answer eval met it once in ~120 searches as a raw 500. Searches are reads, so they [retry once](app/rag/vector_store.py) on a fresh connection; a second failure means Qdrant really is down, and the client gets a 503 with `Retry-After`.
- **Reranking has a 250 ms wait budget**, because it is optional work: waiting for it cost more than skipping it.
- **All of it is counted and alerted on:** `nexusgate_degraded_total`, `nexusgate_inference_shed_total`, and the `NexusGateSheddingLoad` alert.

**Streaming makes fallback a deadline, not a policy.** With `stream: true` the gateway sends
server-sent events in OpenAI's format ([`app/api/chat.py`](app/api/chat.py)), and that changes what
the router can promise. You cannot un-send a token, so every fallback decision has to be made before
the first one goes out — [`open_stream`](app/gateway/router.py) returns only once some deployment has
actually produced a token, and after that the choice is locked in.
- **The timeout that matters is time to first token.** A generation may legitimately run for a
  minute; waiting for it to finish before deciding whether the provider is alive would be useless.
  The deployment timeout applies to the first token, and again between chunks, so a provider that
  goes quiet mid-answer is cut off instead of hanging the client.
- **A break after the first token is reported, not retried.** Falling back then would append a
  second answer to a partial one. The partial text stands, the last chunk says
  `nexusgate.interrupted`, and the stream still ends with `data: [DONE]` so clients terminate
  cleanly. It is also billed — for the words that were actually sent, from a running estimate.
- **A first token is not a success.** The breaker is settled when the stream *completes*: a
  deployment that reliably answers one token and then dies would otherwise reset its own failure
  count on every attempt and never trip.
- **Failures before anything is sent keep their HTTP status.** The endpoint pulls the first chunk
  before the response exists, so a dead chain is still a 503 with `Retry-After` and a rejected
  prompt is still a 400 — not a 200 carrying an error in the body.
- **Cache hits stream too**, chunked at the gateway, so a client cannot tell a replay from a
  generation apart from `cached: true` and the cost it did not pay. Partial answers are never cached.
- **A provider that cannot stream still serves streaming clients**: its answer is chunked here and
  flagged `synthesized`, rather than the request being refused.

**A route change is a deployment, so it rolls out like one.** Swapping a provider, reordering a fallback chain or putting a cheaper model in front is a production change that happens to be configuration. [`app/gateway/rollout.py`](app/gateway/rollout.py) ships one to a percentage of traffic, with no restart: `PUT /v1/admin/routes/canary` publishes a candidate table at a weight, `GET /v1/admin/routes` shows how it is doing, and it is then promoted or withdrawn.
- **It withdraws itself.** Once the canary has served `NEXUSGATE_CANARY_MIN_REQUESTS` (20), an error rate above `NEXUSGATE_CANARY_MAX_ERROR_RATE` (10%) drops its weight to 0 and records why. A canary that needs someone watching a dashboard is just a slower outage.
- **The counters are pooled in Redis**, not per replica: with 2 pods each judging the canary on its own handful of requests, neither would reach a sample worth acting on. The same read gives every replica the current table within a second.
- **Every response says which table served it** (`nexusgate.route_variant`), and so does the log line, so a difference in behaviour can be traced to the version that caused it.
- **A bad table is rejected at publish time**, not at request time: it is parsed and validated before it is stored, so a typo is a 400 for the admin rather than a 500 for a user.
- **Nothing here can fail a request.** If Redis is unreadable the gateway serves the table it started with — exactly what it would have done without any of this.

**Chaos is a first-class API.** `PUT /v1/admin/faults/{deployment}` makes a deployment fail on demand, on every replica. The table lives in Redis, so it isn't one pod's memory, and it is cached for a second so it costs nothing per request. The failure is raised exactly where a real provider error would be, so it exercises the real retry, fallback and breaker paths. It is off unless `NEXUSGATE_FAULT_INJECTION_ENABLED` is set, which only the local cluster overlay does.

**Observability that can't take the service down.** Every completion produces a Langfuse generation (prompt, response, model, tokens, cost, cache hit) *and* a structured log line, both carrying the request id.
- **Tracing is optional and never fatal.** Without Langfuse credentials the gateway uses a no-op tracer. Every call into the SDK is guarded, and tests cover the cases where Langfuse can't be reached or fails mid-request: the request is still served.
- **One request id, end to end.** It is generated (or accepted) at the edge, carried in a `ContextVar` through gateway, router and provider, stored on the ingestion job, and restored inside the worker, so an upload and the job that fulfils it share one id across processes.
- **Alerts go somewhere by default.** Prometheus [rules](infra/k8s/base/config/alert-rules.yml) cover error rate, exhausted providers, open breakers, p95 latency, queue backlog, dead letters and a missing target. Alertmanager posts them to the gateway's own webhook, which logs and counts them, so the whole path works out of the box; switching to Slack or Discord is a receiver change, not a code change.
- **The dashboard ships with the stack.** [One JSON file](infra/k8s/base/config/grafana-dashboard.json) provisioned into Grafana: request rate, error rate, latency percentiles, provider outcomes and latency, cost per hour against cache savings, queue and dead-letter depth, and retrieval latency by stage.

**Ingestion runs in workers, not in the request.** Uploading returns **202** with a job id; a Celery worker does the parsing, chunking and embedding. A 10 MB PDF no longer holds an API worker for seconds, and ingestion capacity scales by scaling the worker Deployment alone.
- **The file doesn't travel through the broker.** Bytes are parked in Redis under a TTL and the queued message carries only a pointer. Celery messages stay small, and an upload whose job never runs expires by itself instead of leaking.
- **Two failure classes, opposite handling.** A bad upload (unsupported, no text, expired payload) fails immediately: retrying it would fail identically. An infrastructure error (Qdrant down, Redis blip) is retried with exponential backoff. Either way the final state lands in the [dead-letter queue](app/workers/jobs.py) with the reason, visible through the admin API.
- **Retry policy sits in the service, not the task**, so all of it is unit-tested without a broker: permanent failure, retry-then-succeed, and exhausting the last attempt.
- **Redelivery is safe.** `acks_late` plus `reject_on_worker_lost` mean a job whose worker is killed is redelivered rather than lost, and ingestion is idempotent, so re-running it overwrites rather than duplicates.
- **The same code path in tests.** An in-process queue runs jobs without a broker, so tests and `uvicorn` on a laptop behave like production: still 202, still polled.
- **A big document can't take a worker down.** Embedding runs in batches of 32 chunks, so peak memory follows the batch, not the file. It didn't, once: a 160 KB upload put ~660 chunks into one call and the worker was OOM-killed.
- **A job that keeps killing its worker gets dead-lettered.** Attempts are counted per job in Redis, not passed in by the caller, because a redelivery after a worker dies resets the caller's count. Without that, one bad document crash-looped four workers for 70 minutes ([how it was found](loadtest/README.md#autoscaling)).
- **Job counters live in Redis**, because the worker has no `/metrics` endpoint. The API publishes queue depth, dead-letter depth and per-outcome totals when Prometheus scrapes it, whichever process ran the job.

**A self-hosted model, so the gateway answers without an API key.** The `local` route is Qwen2.5-1.5B-Instruct, 4-bit (Q4_K_M), served on CPU by llama.cpp's OpenAI-compatible server, and it is the last fallback of `default`: with no keys configured, `default` still answers once the paid providers fail and their breakers open.
- **Its own image, weights baked in** ([`Containerfile.llm`](Containerfile.llm)): pinned to a model-repository revision and checked against its SHA-256 at build time, so pods start without internet access and every replica serves the same file. Non-root, read-only root filesystem, Ready in ~7 s. CI scans, runs and publishes it next to the API image, and the Helm chart runs it with `llm.enabled=true`.
- **Through the same adapter as the paid providers**, so it gets fallback, circuit breaking, streaming with the server's own token counts, and metering — as self-hosted, at $0, counted apart from paid calls in `/v1/usage`. The route table reads its address from `NEXUSGATE_LLM_URL`, defaulting to the base stack's Service; a Helm release names its Service after itself and sets the variable. Tests hold both addresses to the Services that are actually rendered.
- **Measured** ([SELF_HOSTED.md](loadtest/SELF_HOSTED.md)): 0.2 s to first token and 25–28 tokens/s for one short request, and ~35–40 tokens/s per 4-core pod, reached at 2 concurrent requests; beyond that, requests queue for a slot. But a RAG prompt of ~1,000 tokens takes 7–9 s to read before the first word: on a CPU, prompt size sets RAG latency, not decoding. Getting numbers worth quoting took gating the benchmark on the whole laptop's load, not just the cluster's — the same request ran 10× slower while something outside the cluster kept the host 98% busy.
- **Its prompt cache is bounded, or a long run kills it.** llama.cpp keeps processed prompts in RAM for reuse, up to 8,192 MiB by default, inside a 3 GiB pod. The benchmark was too short to notice; the agent eval's hundreds of distinct prompts grew the cache until the kernel evicted the memory-mapped weights (decode fell to ~1 token/s) and then OOM-killed the pod, ten times in one session — which surfaced as timeouts and an open circuit, not as memory. It is now bounded to 512 MiB, and a test keeps it inside the limit.
- **It answers well, but it doesn't cite.** On the [answer eval](eval/ANSWERS.md) it answers 77.5% of 102 questions correctly — 89% of paraphrases, half of bare identifiers, where it reads a neighbouring table row — and cites a passage in 4 of them, though the prompt asks for it every time. It invents no numbers, but it does assemble wrong claims from nearby facts, and declines only 8 of 14 questions the corpus can't answer.
- **Prompting it to cite makes it answer worse, so the prompt is unchanged.** Three prompt variants, judged by a rule fixed before they ran, [raised citations](eval/ANSWERS.md#making-it-cite) from 3 to as many as 93 of 102 answers, and cost 12–17 correct ones each, more than twice the noise between identical runs. One-sentence-per-citation answers keep only half of a two-part answer and shrink terse questions to a bare identifier, and in the variant that cited most, 42 of its 93 cited answers cite no passage holding the evidence. An inline example sentence was copied word for word into 17 answers. The response already flags every retrieved passage, so a client can show those as sources instead.
- **It answers from 3 passages, not 5, which is as accurate and ~40% faster.** On a CPU it reads every passage before writing a word, and the evidence was among the top 3 for all 102 questions. Judged by a rule fixed in advance, then repeated in reverse order on a fresh model pod, [3 passages](eval/ANSWERS.md#fewer-passages) answered as many questions correctly (71 and 72, against 70 and 71) and declined as many unanswerable ones, at a median of 4.2–4.6 s instead of 7.1–7.3. Fewer near-identical table rows in context fixed two neighbouring-row errors; the cost is detail, with half of a two-part answer kept twice and one new "I don't know". It is a field on the deployment (`rag_top_k` in [`routes.yaml`](config/routes.yaml)), so hosted routes, which weren't measured, keep 5, and a client's `top_k` still wins.

**Kubernetes, built with Podman.** The image is an OCI image built from a `Containerfile`, and the stack is plain kustomize: a cluster-agnostic [base](infra/k8s/base) plus a [kind overlay](infra/k8s/overlays/kind) that adds NodePorts and the locally built image.
- **Replicas:** the API runs 2 replicas. Rate limits, the cache and metering live in Redis, so they hold across replicas.
- **Per-pod scraping:** Prometheus discovers every API pod through a headless Service's DNS records. Each replica keeps its own counters, and scraping the load-balanced Service would sample a random pod each time.
- **Hardened pods:** they run as non-root with a read-only root filesystem and all capabilities dropped. An init container waits for Redis and Qdrant instead of letting the API crash-loop. Qdrant runs its unprivileged image and requires an API key.
- **Pods drain before they stop.** A rollout or a scale-down stops pods while traffic flows, and Kubernetes takes a pod out of the Service at the same moment it signals it, so for a few seconds requests still arrive at a server that has stopped accepting them. Measured from inside the cluster across two rolling restarts: 9 of 11,363 requests failed, all at the instants old pods stopped. The API now waits 5 s before shutting down and gets 150 s to finish (the slowest provider timeout is 120 s); the same test lost 0 of 11,130. A test ties the grace period to the route table's slowest timeout.
- **Models in the image:** the embedding and reranking weights are downloaded at build time, and pods run with `HF_HUB_OFFLINE=1`. Startup is fast and needs no internet access.
- **An image is published only after it has run as the chart runs it.** [`scripts/check_image.py`](scripts/check_image.py) renders the Helm chart and starts what it describes in one Podman pod — each container with the chart's environment, command, user and security context, beside real Redis Stack and Qdrant — then runs the smoke test against it. Nothing is copied out of the chart by hand, so the check can't drift from it. CI publishes `main` and `sha-<commit>` from every push to main. A release tag publishes the image as `X.Y.Z` and then the chart, as an OCI artifact on the same registry, under the same version. CI refuses a tag that disagrees with the app's version, and a test holds the chart's `version` and `appVersion` equal to it, so a published chart always pulls the image of its own release.
- **Scanned before it ships, signed when it does.** CI scans every image with Trivy and refuses one with a HIGH or CRITICAL vulnerability that has a fix; findings with no fix can't block a release, because there is nothing to upgrade to. The first scan failed 0.2.1 on three: a Debian library, and copies of `wheel` and `jaraco.context` vendored inside setuptools. Upgrading pip then surfaced four more, in pip's own vendored urllib3, msgpack and pkg_resources, which the older pip had carried without declaring. So the image now takes Debian's fixes at build time, upgrades setuptools, and removes pip after the last install: nothing runs it at runtime. That took the image from 175 findings to 165 — none fixable, none in a Python package. From 0.2.3, each published image carries two attestations signed with the workflow's own identity, its SLSA build provenance and its CycloneDX SBOM, so anyone can check which commit and workflow built it and what is inside: `gh attestation verify oci://ghcr.io/ardhendudebnath/nexusgate-api:<tag> --repo ardhendudebnath/llm-gateway-rag`. A build-time scan only knows what was disclosed that day, so a [weekly scan](.github/workflows/scan.yml) pulls the latest release's images from the registry and judges them by the same rule; a failure means a fix has shipped since, and a patch release takes it.
- **CI runs nothing from outside the repository unpinned.** Actions run by commit, not by tag, since a tag can be moved to other code; the Trivy image by digest, kubeconform against its checksum, Python tools at exact versions. What the publishing job installs is locked to hashes ([`ci-requirements.txt`](.github/ci-requirements.txt)), because any step of that job can request the token that signs attestations. Dependabot proposes the updates monthly, and [a test](tests/unit/test_ci_workflows.py) fails a workflow change that adds anything unpinned.
- **The app's dependencies are locked too.** `pyproject.toml` says what the code works with, as ranges; [`requirements.lock`](requirements.lock) says what ships: all 111 packages, each at one version with the hash of every file pip may choose for CPython 3.11 on Linux. Both images install it hash-checked and wheels only, with a locked pip ([`requirements-pip.lock`](requirements-pip.lock)), and build the app with the locked setuptools, so nothing is fetched unpinned for a build. Before, every image build resolved the ranges afresh, so a new release of any dependency went into the next signed image untested. The first lock is exactly what 0.3.1 shipped, read from its signed SBOM. CI's tests install the same lock, and a test fails if a test tool moved a locked package. Updates are deliberate: [`scripts/lock_deps.py`](scripts/lock_deps.py) relocks from a fresh resolution under Linux and refuses a set pip would reject (a requirement unpinned or out of range, or a package with no wheel). The weekly scan says when a fix is waiting.
- **So are the images they build on.** Each Containerfile starts `FROM` a base pinned by digest, because a tag moves whenever upstream rebuilds it: `python:3.11-slim` moved to Python 3.11.18 the day after 0.3.1 was built, and the next API build would have shipped it with no change in this repository. Now a new base arrives as a Dependabot pull request that CI builds, scans and starts before anyone merges it. Dependabot proposes new digests of 3.11-slim but not Python 3.12, which would need a new lock. Debian's security fixes still land at every build (`apt-get upgrade`), and the Trivy gate decides whether the result ships. The llama.cpp base is pinned to the exact digest the published 0.3.1 model image was built on, and Dependabot leaves new major versions to people, because a new model server means re-running the answer eval. Its first proposal showed why it matters: llama.cpp 1.2.0's base carries a Go binary with five fixable HIGH vulnerabilities, and the gate stopped it before it was tested or published.
- **And the images it runs.** Redis Stack, Qdrant, Prometheus, Alertmanager, Grafana and prometheus-adapter in the manifests, metrics-server in the kind overlay, the Helm chart's bundled Redis and Qdrant, and the load test's Locust ([`loadtest/job.yaml`](loadtest/job.yaml)) are all pinned as `tag@sha256:digest`: the tag for people, the digest for what runs. With tags alone, a pod scheduled onto a new node would have started whatever the tag pointed at that day. Each digest is the one the kind cluster was already running, so applying the pins pulled nothing and changed nothing else (every pod template differed only in its image). Dependabot proposes new digests and minor versions monthly, one pull request per image covering every place it appears, so the base stack and the chart, which a test holds equal, move together (by default it would split them by directory, into two pull requests that each fail until the other is merged); new major versions are left to people, because Redis and Qdrant keep their data across an upgrade and the rest read configuration this repository writes. In the chart the digest lives inside `tag`, the field Dependabot rewrites: a separate digest field would have kept the old image running after a version bump. [A test](tests/unit/test_image_pins.py) fails an image that isn't pinned, or sits where Dependabot can't see it.
- **Autoscaling on the signal that matters per workload** ([autoscaling.yaml](infra/k8s/base/autoscaling.yaml)). The API scales on CPU, because the load test showed CPU is its ceiling once inference is bounded. The workers scale on **ingestion queue depth**, served to the HPA by a [prometheus-adapter](infra/k8s/base/prometheus-adapter.yaml) reading the gauge the API publishes from Redis — and on nothing else, because a CPU target scaled them out while the queue was *empty*: one ingest job pegs a worker's CPU, which says it is busy, never that work is piling up.
  - **Measured, including the part that doesn't flatter it.** The loop works — a backlog of 51 jobs per worker against a target of 5 added pods and drained. But on this one-node cluster the same backlog cleared in **312 s with one worker and 324 s with four**: a single worker already uses ~8 cores, so extra pods competed for busy CPUs. The kind overlay therefore caps workers at 2, while the base keeps 4 for a cluster with room. [Numbers](loadtest/AUTOSCALING.md).
  - **A start-up spike is not load.** The API HPA scaled 2 → 4 on an idle cluster, because a fresh pod loads both models and pegs its CPU for a minute — and each pod it added did the same. Scale-up now ignores anything shorter than two minutes.
- **Secrets:** they never enter git. The cluster-up script creates the Secret from `.env`. The pods run with `NEXUSGATE_ENV=prod`, which refuses default secrets.

### A public demo that's safe to expose

`NEXUSGATE_DEMO_MODE=true` ([`app/demo.py`](app/demo.py)) turns the same application into something a stranger can use:
- **Offline routes only** ([`config/routes.demo.yaml`](config/routes.demo.yaml)). The image holds no provider keys, so a visitor can't spend anything, and a test asserts the demo routes contain nothing but mock providers.
- **One shared key for a `demo` tenant, tightly rate-limited** (a burst of 20, then one request every 2 s). It is minted at start-up and shown on the landing page, and it changes on every restart.
- **Uploads are disabled.** Everyone shares the demo tenant, so accepting files would let one visitor serve content to the next. The handbook is ingested at start-up instead, before the server accepts traffic, so RAG works from the first request.
- **Admin stays closed** behind a random token that is never displayed, and a test checks that the public key can't open it.
- **It is the same code, not a fork.** Only configuration differs, and CI boots the image and runs the full walkthrough against it, so the demo can't drift from what is tested.

## Repository layout

```
app/
  api/            FastAPI routers: chat, rag, agents, account, admin, alerts, health
  core/           config, auth (API keys + JWT), rate limiting, metering, embeddings,
                  bounded inference, logging, DI
  gateway/        provider adapters (whole + streaming), routing config, canary rollouts,
                  circuit breaker + its cluster-wide state, router, pricing, fault injection,
                  chat service
  cache/          semantic cache (bruteforce / RediSearch indexes)
  rag/            parsing, chunking, Qdrant store, BM25 sparse vectors, reranking, retrieval
                  (dense + hybrid), ingestion, grounded answers
  agents/         the state-graph engine, the research agent's nodes, prompts and run state
  workers/        job records + DLQ, upload payloads, queues (celery / inline), Celery entry point
  observability/  Prometheus metrics, request-ID middleware, Langfuse tracing
  demo.py         public demo mode: shared key, pre-loaded handbook, landing page
config/
  routes.yaml       route aliases → ordered fallback chains, with per-deployment pricing
  routes.demo.yaml  the public demo's routes: mock providers only
tests/unit, tests/integration
infra/k8s/base            kustomize base: API, worker, Redis, Qdrant, Prometheus,
                          Alertmanager, Grafana + their config (rules, dashboard)
infra/k8s/overlays/kind   local kind cluster: NodePorts, Podman-built image, cluster config
infra/helm/nexusgate      Helm chart for real clusters: external datastores, Prometheus Operator
                          monitoring, secrets it refuses to invent
scripts/          cluster-up / cluster-down (PowerShell + bash), smoke test, image check (runs an
                  image as the Helm chart does), demo walkthrough, GIF and video recorders,
                  Hugging Face Space deploy
Containerfile       API and worker image for Kubernetes, built with Podman
Containerfile.llm   the self-hosted model: llama.cpp with Qwen2.5-1.5B-Instruct (4-bit) baked in
Containerfile.demo  the one-container public demo
docs/demo.gif       the README walkthrough, generated by scripts/record_gif.py
docs/demo.mp4       the demo video, generated by scripts/record_video.py
eval/             retrieval eval: fictional corpus, a generator for a larger one,
                  102 labelled questions, harness, results; answer eval: 14 unanswerable
                  questions, an end-to-end harness, a model comparison, results and a hand review
loadtest/         Locust traffic, in-cluster runner, chaos test, autoscaling test, self-hosted
                  model benchmark, results
```

## How it was built

Eight weekly milestones, following the project spec:

| Week | Milestone | Outcome |
|---|---|---|
| 1 | Skeleton + gateway: FastAPI, Podman image + Kubernetes manifests, health checks, multi-provider fallback | ✅ |
| 2 | Semantic cache, API keys + JWT, per-key token-bucket rate limiting, cost metering | ✅ |
| 3–4 | RAG: ingestion → chunking → embedding → Qdrant → rerank; labelled eval set | ✅ recall@5 **1.000**, MRR **0.990** ([eval](eval/README.md)) |
| 5 | Celery workers: ingestion off the request path, job status, DLQ + backoff | ✅ |
| 6 | Langfuse tracing, Grafana dashboard, alerting | ✅ |
| 7 | Locust load test, breaking point, chaos test | ✅ breaking point found and fixed; 0 failures when a provider dies ([results](loadtest/README.md)) |
| 8 | README, demo GIF, one-container demo, live deployment | ✅ except the live URL: `scripts/deploy_space.py` is ready and waits on a Hugging Face login |
| — | Beyond the roadmap: the agent layer the spec lists as a stretch feature (§4.7) | ✅ [`app/agents`](app/agents): an explicit state graph, published as a diagram |
| — | Beyond the roadmap: autoscaling tied to queue depth (§10) | ✅ [HPAs](infra/k8s/base/autoscaling.yaml) on CPU (API) and ingestion queue depth (workers) |
| — | Beyond the roadmap: canary rollout of provider changes (§10) | ✅ [`app/gateway/rollout.py`](app/gateway/rollout.py): weighted traffic split with automatic rollback |
| — | Beyond the roadmap: streaming responses | ✅ SSE with fallback decided before the first token, and a breaker that waits for the whole stream |
| — | Beyond the roadmap: circuit state shared across replicas | ✅ [`app/gateway/breaker_cluster.py`](app/gateway/breaker_cluster.py): pooled failures, adopted state, one probe per cooldown |
| — | Beyond the roadmap: a Helm chart for real clusters | ✅ [`infra/helm/nexusgate`](infra/helm/nexusgate): external datastores, Prometheus Operator monitoring, the self-hosted model as an option, refuses to install without secrets; chart and images published to ghcr.io together on each release, each image only after running it as the chart does and passing a vulnerability scan, with signed provenance and SBOM; released images rescanned weekly, and everything CI runs pinned to content |
| — | Beyond the roadmap: a quantized self-hosted model (§10) | ✅ Qwen2.5-1.5B-Instruct, 4-bit, on llama.cpp ([`Containerfile.llm`](Containerfile.llm)): the `local` route, the last fallback of `default`, metered as self-hosted ([measured](loadtest/SELF_HOSTED.md)) |
| — | Beyond the roadmap: evaluating answers, not just retrieval | ✅ [`eval/answer_eval.py`](eval/answer_eval.py): correctness, citations, made-up specifics and abstention, end to end through the API, with a negative control and a hand review ([results](eval/ANSWERS.md)) |
| — | Beyond the roadmap: comparing models on identical passages (§10) | ✅ [`eval/compare_models.py`](eval/compare_models.py): the same questions, frozen passages and production prompt through any set of routes, resumable, with each model's run-to-run noise measured and an exact paired test deciding what counts as a difference ([first run](eval/ANSWERS.md#comparing-models)). Its [second run](eval/ANSWERS.md#a-second-local-model) put Qwen3.5-2B against the model the stack ships: 14–15 more right answers of 102, and it cites, but at 1.6–1.7× the latency, over the limit set beforehand, so the default stayed |
| — | Beyond the roadmap: hybrid retrieval (§4.4 lists vector search only) | ✅ [`app/rag/lexical.py`](app/rag/lexical.py): BM25 sparse vectors fused with the dense ones in Qdrant, and an eval set hard enough to show the difference |

## What I'd do with more time

- An LLM judge for the [answer eval](eval/ANSWERS.md). Its deterministic scoring agrees with a hand review on 99/102, and the three misses are all things lexical matching can't read — a synonym, and two negations. A judge stronger than the model being judged needs a provider key.
- Run the [agent eval](eval/ANSWERS.md#the-research-agent) against a hosted model. On the 1.5B self-hosted one, critique-and-revise doesn't beat a single answer: a reviewer as weak as the writer fixes some errors and introduces as many. Whether the loop pays with a model strong enough to catch its own mistakes needs a provider key.
- Re-run the [citation prompts](eval/ANSWERS.md#making-it-cite) on a hosted model. On the 1.5B one, every prompt that made it cite cost correct answers; a stronger model may cite without paying for it, and the same rule decides.
- Give [Qwen3.5-2B](eval/ANSWERS.md#a-second-local-model) a second chance as the self-hosted model, told to answer in one short sentence and with the 3 passages `local` ships. It answers and cites far better than the current one in the same 3 GiB; what ruled it out was latency, and most of that was the length of its answers.
- Run the [model comparison](eval/ANSWERS.md#comparing-models) over hosted models and feed the result back into route ordering. The harness is built and has compared the routes that need no key; choosing an order needs real candidates, and a provider key.
- GPU inference, to lower the RAG latency floor. A smaller reranker was the CPU-only lever, and it
  isn't there: the shallowest model fastembed offers is not measurably faster than the current one
  on real passages — its speed difference changed sign between runs ([eval finding 8](eval/README.md#findings)). Without a GPU, the remaining trade is
  skipping the reranker — 22 ms instead of ~270, at hit@1 0.794 instead of 0.922.
- Re-run the soak on dedicated hardware. On this laptop an hour showed no leak and no errors, and
  most of a p95 drift traced to the power plan — but the inference queue grew in every run, and only
  a machine without a power cap can say whether that is the service or the host
  ([finding 11](loadtest/README.md#findings)).
