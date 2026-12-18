"""How many passages a RAG answer is given: the client's choice, else the route's, else 5."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.security import Principal
from app.gateway.routing_config import Deployment, RoutingConfig
from app.gateway.service import ChatService
from app.rag.schemas import AnswerRequest
from app.rag.service import DEFAULT_TOP_K, NO_CONTEXT_ANSWER, RagService
from tests.conftest import RecordingTracer

REPO_ROOT = Path(__file__).resolve().parents[2]
PRINCIPAL = Principal(tenant_id="acme", key_id="k1")


def deployment(name: str, rag_top_k: int | None = None) -> Deployment:
    return Deployment(name=name, provider="fake", model=f"fake/{name}", rag_top_k=rag_top_k)


def routing(local_top_k: int | None = 3) -> RoutingConfig:
    hosted, local = deployment("hosted"), deployment("local", local_top_k)
    # As in config/routes.yaml: the self-hosted model alone, and last behind a hosted one.
    return RoutingConfig(routes={"default": [hosted, local], "local": [local]})


class Retriever:
    """Finds nothing, so no model is called; keeps how many passages it was asked for."""

    def __init__(self):
        self.asked: list[int] = []

    async def search(self, tenant_id, query, top_k, *, rerank=True):
        self.asked.append(top_k)
        return []


class Rollout:
    def __init__(self, stable: RoutingConfig):
        self._stable = stable

    async def stable(self):
        return "v2", self._stable


def chat_service(config: RoutingConfig, rollout: Rollout | None = None) -> ChatService:
    return ChatService(SimpleNamespace(config=config), cache=None, meter=None, rollout=rollout)


@pytest.mark.parametrize(
    ("route", "top_k", "passages"),
    [
        ("local", None, 3),  # the route's choice
        ("local", 5, 5),  # the client's wins
        ("local", 1, 1),
        ("default", None, DEFAULT_TOP_K),  # led by a hosted model: the self-hosted one is last
        ("nope", None, DEFAULT_TOP_K),  # an unknown route is refused later, by the chat path
    ],
)
async def test_the_route_picks_the_passage_count_unless_the_client_does(route, top_k, passages):
    retriever, tracer = Retriever(), RecordingTracer()
    rag = RagService(retriever, chat_service(routing()), tracer)

    answer = await rag.answer(PRINCIPAL, AnswerRequest(question="q", model=route, top_k=top_k))

    assert answer.answer == NO_CONTEXT_ANSWER
    assert retriever.asked == [passages]
    assert tracer.spans == [("rag.retrieve", {"question": "q", "top_k": passages, "rerank": True})]


async def test_a_route_that_names_no_count_gets_the_default():
    retriever = Retriever()
    rag = RagService(retriever, chat_service(routing(local_top_k=None)))
    await rag.answer(PRINCIPAL, AnswerRequest(question="q", model="local"))
    assert retriever.asked == [DEFAULT_TOP_K]


async def test_the_count_comes_from_the_route_table_in_force():
    """A table published through the rollout API replaces the one on disk; until one is, the
    rollout falls back to it (a canary may serve the request, but the passages come first)."""
    published = routing(local_top_k=4)
    assert (await chat_service(routing(), Rollout(published)).route("local"))[0].rag_top_k == 4
    assert (await chat_service(routing()).route("local"))[0].rag_top_k == 3
    assert await chat_service(routing()).route("nope") is None


def test_the_shipped_routes_give_only_the_self_hosted_model_fewer_passages():
    """3 passages answered as well as 5 on the self-hosted model, in ~40% less time; no hosted
    model was measured (eval/ANSWERS.md), so a route led by one keeps the default."""
    config = RoutingConfig.from_yaml(REPO_ROOT / "config" / "routes.yaml")
    leads = {alias: chain[0] for alias, chain in config.routes.items()}
    assert {alias: d.rag_top_k for alias, d in leads.items() if d.rag_top_k} == {"local": 3}
    assert leads["local"].self_hosted
