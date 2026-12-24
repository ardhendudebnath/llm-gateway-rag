"""The model-comparison harness: identical passages for every model, resumable runs, and a
comparison that knows its own noise. Run against a fake gateway; scoring is answer_eval's."""

import json
from collections import Counter
from pathlib import Path

import httpx
import pytest
import yaml

from app.gateway.routing_config import RoutingConfig
from app.rag.retrieval import RetrievedChunk
from app.rag.service import build_messages
from app.rag.vector_store import StoredChunk
from eval import compare_models
from eval.answer_eval import Gateway
from eval.compare_models import (
    Answer,
    AnswerLog,
    Item,
    PassageStore,
    compare,
    flips,
    items,
    log_path,
    mcnemar_p,
    report,
    verdict,
)

WANTED = [
    Item(
        "q1", "semantic", "How many replicas does the API run?", "Two replicas.", ("two replicas",)
    ),
    Item("q2", "terse", "NG-1017", "A revoked API key.", ("NG-1017 means a revoked API key",)),
    Item("u1", "unanswerable", "What is the parental leave policy?", None),
]
TEXTS = {
    "q1": "The API runs two replicas behind the load balancer.",
    "q2": "Error NG-1017 means a revoked API key; NG-1018 means an expired one.",
    "u1": "Holidays are booked through the HR portal.",
}
FILLER = "Lunch is served at noon in the canteen."


class FakeGateway:
    """Just enough of the API: keys, ingestion, search, answer and chat completions."""

    def __init__(self, answer_passages: dict[str, list[str]] | None = None):
        self.searches: Counter[str] = Counter()
        self.chats: list[dict] = []
        self.fail_chat_for: set[str] = set()
        self.answer_passages = answer_passages  # what /v1/rag/answer serves, if not /search's
        self.unreranked_left = 0
        self.canary: dict | None = None
        self.routes_when_asked: list[str | None] = []

    def hits(self, question: str) -> list[dict]:
        (item,) = [i for i in WANTED if i.question == question]
        return [
            {"title": "Handbook", "chunk_index": n, "page": None, "heading": None, "text": text}
            for n, text in enumerate([TEXTS[item.id], FILLER])
        ]

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = (
            json.loads(request.content)
            if request.method in ("POST", "PUT") and path != "/v1/rag/documents"
            else {}
        )
        if path == "/v1/admin/routes":
            return httpx.Response(200, json={"canary": self.canary})
        if path == "/v1/admin/routes/canary":
            self.canary = body if request.method == "PUT" else None
            return httpx.Response(200, json={})
        if path == "/v1/admin/keys":
            return httpx.Response(200, json={"api_key": "k", "record": {"key_id": "key-1"}})
        if path == "/v1/rag/documents":
            return httpx.Response(202, json={"job_id": "job"})
        if path.startswith("/v1/rag/jobs/"):
            return httpx.Response(200, json={"status": "done", "doc_id": "doc"})
        if request.method == "DELETE":
            return httpx.Response(204)
        if path == "/v1/rag/search":
            self.searches[body["query"]] += 1
            reranked = self.unreranked_left == 0
            self.unreranked_left = max(0, self.unreranked_left - 1)
            hits = [
                {**h, "doc_id": "doc", "vector_score": 0.5, "rerank_score": 1.0}
                for h in self.hits(body["query"])
            ]
            return httpx.Response(200, json={"reranked": reranked, "hits": hits})
        if path == "/v1/rag/answer":
            (item,) = [i for i in WANTED if i.question == body["question"]]
            texts = (self.answer_passages or {}).get(item.id) or [
                h["text"] for h in self.hits(body["question"])
            ]
            return httpx.Response(
                200, json={"answer": "x", "citations": [{"text": t} for t in texts]}
            )
        if path == "/v1/chat/completions":
            return self.chat(body)
        return httpx.Response(404)

    def chat(self, body: dict) -> httpx.Response:
        self.chats.append(body)
        self.routes_when_asked.append(self.canary and self.canary["config"])
        question = body["messages"][-1]["content"]
        (item,) = [i for i in WANTED if i.question == question]
        if item.id in self.fail_chat_for:
            return httpx.Response(500, text="boom")
        model = body["model"]
        if model == "echo":
            content = question
        else:
            content = f"{item.gold} [1]" if item.gold else "I don't know."
        attempts = [{"deployment": f"{model}-a", "outcome": "success"}]
        if model == "flaky":
            attempts = [
                {"deployment": "flaky-a", "outcome": "error"},
                {"deployment": "flaky-b", "outcome": "success"},
            ]
        meta = {
            "deployment": attempts[-1]["deployment"],
            "cached": False,
            "cost_usd": 0.001,
            "latency_ms": 5,
            "attempts": attempts,
        }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107},
                "nexusgate": meta,
            },
        )


def gateway(fake: FakeGateway) -> Gateway:
    gw = Gateway("http://test", "admin")
    gw.client = httpx.AsyncClient(
        transport=httpx.MockTransport(fake.handle), base_url="http://test"
    )
    return gw


@pytest.fixture
def store_path(tmp_path):
    return tmp_path / "passages-k2.json"


async def run(fake, store_path, out, models, repeats=1, **options):
    store = PassageStore(store_path, 2, corpus="corpus-1")
    await compare(gateway(fake), WANTED, store, out, models, repeats, concurrency=2, **options)
    return store


async def test_every_model_gets_the_prompt_rag_answer_would_build(store_path, tmp_path):
    fake = FakeGateway()
    await run(fake, store_path, tmp_path / "run", ["good", "echo"])

    for item in WANTED:
        hits = [
            RetrievedChunk(
                StoredChunk("doc", h["chunk_index"], h["text"], h["title"], None, None, 0.5), 1.0
            )
            for h in fake.hits(item.question)
        ]
        expected = [m.model_dump() for m in build_messages(item.question, hits)]
        sent = [c for c in fake.chats if c["messages"][-1]["content"] == item.question]
        assert [c["model"] for c in sent] == ["good", "echo"]
        assert all(c["messages"] == expected for c in sent)
        assert all(c["temperature"] == 0 and c["cache"] is False for c in sent)


async def test_retrieval_runs_once_for_every_model_run_and_resumed_run(store_path, tmp_path):
    fake = FakeGateway()
    await run(fake, store_path, tmp_path / "run", ["good", "echo"], repeats=2)
    await run(fake, store_path, tmp_path / "other", ["good"])  # a new comparison, same passages

    assert fake.searches == {i.question: 1 for i in WANTED}
    assert len(fake.chats) == 3 * 2 * 2 + 3


async def test_a_stopped_run_asks_only_what_it_has_not_answered(store_path, tmp_path):
    out = tmp_path / "run"
    fake = FakeGateway()
    fake.fail_chat_for = {"q2"}
    await run(fake, store_path, out, ["good"])
    first = AnswerLog(log_path(out, "good", 1)).load()
    assert first["q2"].error and not first["q1"].error

    fake.fail_chat_for = set()
    fake.chats.clear()
    await run(fake, store_path, out, ["good"])

    assert [c["messages"][-1]["content"] for c in fake.chats] == [WANTED[1].question]
    answers = AnswerLog(log_path(out, "good", 1)).load()
    assert not any(a.error for a in answers.values())
    assert answers["q2"].correct


async def test_passages_are_checked_against_what_rag_answer_serves(store_path, tmp_path):
    fake = FakeGateway(answer_passages={"q1": [FILLER, TEXTS["q1"]]})  # same passages, reordered
    with pytest.raises(RuntimeError, match="other passages"):
        await run(fake, store_path, tmp_path / "run", ["good"])
    assert not store_path.exists(), "nothing unchecked is frozen"


async def test_a_search_that_skipped_reranking_is_asked_again(store_path, tmp_path, monkeypatch):
    async def no_wait(_):
        return None

    monkeypatch.setattr(compare_models.asyncio, "sleep", no_wait)
    fake = FakeGateway()
    fake.unreranked_left = 2
    await run(fake, store_path, tmp_path / "run", ["good"])

    assert sum(fake.searches.values()) == len(WANTED) + 2


def test_a_passage_store_from_another_corpus_or_passage_count_is_refused(store_path):
    store = PassageStore(store_path, 2, corpus="corpus-1")
    store.put(WANTED[0], [])
    store.save()

    assert PassageStore(store_path, 2, corpus="corpus-1").questions
    for top_k, corpus in ((3, "corpus-1"), (2, "corpus-2")):
        with pytest.raises(SystemExit, match="delete it"):
            PassageStore(store_path, top_k, corpus=corpus)


def test_a_reworded_question_is_retrieved_again(store_path):
    store = PassageStore(store_path, 2, corpus="corpus-1")
    for item in WANTED:
        store.put(item, [])
    reworded = Item("q1", "semantic", "How many API replicas are there?", "Two replicas.")
    assert store.missing([reworded, *WANTED[1:]]) == [reworded]


async def test_answers_that_came_from_another_deployment_are_counted(store_path, tmp_path):
    out = tmp_path / "run"
    await run(FakeGateway(), store_path, out, ["flaky"])
    markdown, data = report(out, WANTED, ["flaky"], 1)

    assert data["runs"]["flaky"]["fell_back"] == 3
    assert data["runs"]["flaky"]["deployments"] == {"flaky-b": 3}
    assert "| Fell back to another deployment | 3 |" in markdown


async def test_the_report_puts_models_side_by_side_with_their_noise(store_path, tmp_path):
    out = tmp_path / "run"
    await run(FakeGateway(), store_path, out, ["good", "echo"], repeats=2)
    markdown, data = report(out, WANTED, ["good", "echo"], 2)

    assert "| | good #1 | good #2 | echo #1 | echo #2 |" in markdown
    assert "| Correct (all gold facts) | 2/2 | 2/2 | 0/2 | 0/2 |" in markdown
    assert "| Declines unanswerable questions | 1/1 | 1/1 | 0/1 | 0/1 |" in markdown
    assert "| Evidence among the passages given | 2/2 | 2/2 | 2/2 | 2/2 |" in markdown, (
        "same passages"
    )
    assert data["noise"]["good"] == {"Correct": 0, "Cites a passage": 0, "Declines unanswerable": 0}
    (between,) = [c for c in data["comparisons"] if c["between"] == "echo vs good"]
    assert between["cells"][0].startswith("+0 / \u22122, p = 0.500; +0 / \u22122, p = 0.500")
    assert between["cells"][0].endswith("within noise"), "two questions can't show a difference"


def test_mcnemar_exact_p_values():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(3, 3) == 1.0
    assert mcnemar_p(0, 5) == mcnemar_p(5, 0) == pytest.approx(0.0625)
    assert mcnemar_p(1, 12) == pytest.approx(2 * 14 / 2**13)


def test_a_difference_counts_only_when_significant_in_every_run_and_bigger_than_noise():
    assert verdict([(0, 20)], noise=5) == "**beyond noise**"
    assert verdict([(0, 20), (0, 19)], noise=5) == "**beyond noise**"
    assert verdict([(0, 20), (4, 9)], noise=5) == "within noise", "not significant in run 2"
    assert verdict([(0, 8)], noise=8) == "within noise", "significant, but no bigger than noise"
    assert verdict([(5, 5)], noise=None) == "within noise"
    assert "not measured" in verdict([(0, 20)], noise=None)


def test_flips_compare_only_questions_both_answered_in_the_group():
    def answer(qid, kind, correct, error=None):
        return Answer(qid, kind, "?", "gold", correct=correct, error=error)

    a = {
        "q1": answer("q1", "semantic", True),
        "q2": answer("q2", "semantic", False),
        "q3": answer("q3", "semantic", True),
        "u1": answer("u1", "unanswerable", True),
    }
    b = {
        "q1": answer("q1", "semantic", False),
        "q2": answer("q2", "semantic", True),
        "q3": answer("q3", "semantic", False, error="500"),  # not compared: b has no answer
        "u1": answer("u1", "unanswerable", False),
    }

    assert flips(a, b, "answerable", "correct") == (1, 1)
    assert flips(a, b, "unanswerable", "correct") == (0, 1)


def test_it_asks_the_answer_evals_questions():
    every = items()
    assert len(every) == len({i.id for i in every}) == 116
    assert Counter(i.kind for i in every)["unanswerable"] == 14
    assert [i.id for i in items(ids={"q01", "u01"})] == ["q01", "u01"]


ROUTES = "routes: {}"


async def test_its_own_routes_are_live_for_the_run_only(store_path, tmp_path):
    fake = FakeGateway()
    await run(fake, store_path, tmp_path / "run", ["good"], routes=ROUTES)
    assert fake.routes_when_asked == [ROUTES] * 3
    assert fake.canary is None, "withdrawn afterwards"


async def test_a_run_that_breaks_leaves_no_routes_behind(store_path, tmp_path, monkeypatch):
    async def broken(*_):
        raise RuntimeError("stopped")

    monkeypatch.setattr(compare_models, "answer_all", broken)
    fake = FakeGateway()
    with pytest.raises(RuntimeError, match="stopped"):
        await run(fake, store_path, tmp_path / "run", ["good"], routes=ROUTES)
    assert fake.canary is None


async def test_it_never_replaces_somebody_elses_rollout(store_path, tmp_path):
    fake = FakeGateway()
    fake.canary = theirs = {"config": "theirs", "weight": 10, "note": "new provider"}
    with pytest.raises(SystemExit, match="rollout is in progress"):
        await run(fake, store_path, tmp_path / "run", ["good"], routes=ROUTES)
    assert fake.canary == theirs
    assert not fake.chats

    fake.canary = {"config": "old", "weight": 100, "note": compare_models.ROUTES_NOTE}
    await run(fake, store_path, tmp_path / "run", ["good"], routes=ROUTES)
    assert fake.routes_when_asked == [ROUTES] * 3, "its own, left by a killed run"


ROOT = Path(__file__).resolve().parents[2]
CANDIDATE = ROOT / "eval" / "candidate"


def test_the_candidate_routes_measure_one_model_each():
    config = RoutingConfig.from_text((CANDIDATE / "routes.yaml").read_text("utf-8"))
    chains = {alias: len(chain) for alias, chain in config.routes.items()}
    assert chains == {"local": 1, "candidate": 1, "mock": 1}, "a fallback is another model"
    shipped = RoutingConfig.from_yaml(ROOT / "config" / "routes.yaml").routes["local"]
    assert config.routes["local"] == shipped, "the baseline is the route as it ships"


def test_the_candidate_gets_the_settings_and_resources_of_the_model_it_challenges():
    def server(path):
        docs = yaml.safe_load_all(path.read_text("utf-8"))
        (deployment,) = [d for d in docs if d and d["kind"] == "Deployment"]
        (container,) = deployment["spec"]["template"]["spec"]["containers"]
        return {e["name"]: e["value"] for e in container["env"]}, container["resources"]

    shipped_env, shipped_resources = server(ROOT / "infra" / "k8s" / "base" / "llm.yaml")
    env, resources = server(CANDIDATE / "llm.yaml")
    assert resources == shipped_resources
    assert {name: env.get(name) for name in shipped_env} == shipped_env
    assert env["LLAMA_ARG_REASONING"] == "off"
