"""Model comparison: the answer eval's questions through several routes, on identical passages.

    python -m eval.compare_models --models local,mock --label local-vs-mock --repeats 2
    python -m eval.compare_models --models local,mock --label local-vs-mock --repeats 2  # resumes
    python -m eval.compare_models --label local-vs-mock --report-only   # tables from saved answers

Scoring is answer_eval.py's, unchanged. What differs, and why:

* Retrieval runs once. Each question's passages come from /v1/rag/search, reranked, and are frozen
  to answers/compare/passages-k<top_k>.json. Every model then gets the prompt /v1/rag/answer would
  build from them (the app's own `build_messages`), through /v1/chat/completions. A difference
  between two columns is the models', not retrieval's, and latency is the model's alone. Before
  the passages are used, a few questions are put to /v1/rag/answer to check it serves the same ones.
* It resumes. Every answer is appended to answers/compare/<label>/<model>.r<n>.jsonl as it
  arrives. A re-run asks only what has no answer yet, or failed, so a stopped run carries on.
* It measures its own noise. With --repeats 2, each model answers every question twice, and the
  questions whose score changes between its own runs are the noise floor. A difference between
  two models counts only if a paired test says so (exact McNemar, p < 0.05) and it is bigger than
  that floor, in every pair of runs.
* It can bring its own routes. --routes names a route table that is live for the run only, as a
  canary taking all traffic, so a candidate model needs no change to config/routes.yaml. Routes it
  leaves out don't answer meanwhile: for a test cluster, not one that is serving people.
* It says who answered. A route that fell back to another deployment is not measuring its own
  model, so the report counts answers per deployment and how many fell back.
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

from app.rag.retrieval import RetrievedChunk
from app.rag.service import DEFAULT_TOP_K, NO_CONTEXT_ANSWER, build_messages, cited_numbers
from app.rag.vector_store import StoredChunk
from eval.answer_eval import (
    MAX_RETRIES,
    RESULTS_DIR,
    Gateway,
    Result,
    load_unanswerable,
    score,
    wait_for_quiet_host,
)
from eval.retrieval_eval import load_corpus, load_questions
from loadtest.self_hosted import BUSY_HOST, HostCPU

COMPARE_DIR = RESULTS_DIR / "compare"
PARITY_CHECKS = 3  # questions put to /v1/rag/answer to check it serves the frozen passages
SIGNIFICANCE = 0.05
KINDS = ("semantic", "lexical", "terse")
# The server's default is 60 requests a key; the mock route answers in 80 ms, and waiting out a
# rate limit would be counted as its latency.
KEY_LIMITS = {"rate_limit_capacity": 1000, "rate_limit_refill_per_sec": 100.0}


# --- what is asked ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Item:
    id: str
    kind: str  # semantic / lexical / terse, or "unanswerable"
    question: str
    gold: str | None
    evidence: tuple[str, ...] = ()


def items(limit: int | None = None, ids: set[str] | None = None) -> list[Item]:
    """The answer eval's questions: the labelled ones, then the unanswerable ones."""
    out = [
        Item(q.id, q.kind, q.question, q.answer, tuple(q.evidence))
        for q in load_questions()[: limit or None]
    ] + [Item(u.id, "unanswerable", u.question, None) for u in load_unanswerable()[: limit or None]]
    return [i for i in out if i.id in ids] if ids else out


# --- passages, retrieved once -------------------------------------------------------------------


@dataclass(frozen=True)
class Passage:
    title: str
    chunk_index: int
    page: int | None
    heading: str | None
    text: str

    @property
    def key(self) -> str:
        """Title and position for a reader, and the text's hash, since two documents can share a
        title: keyed by position alone, one question's passage could overwrite another's."""
        digest = hashlib.sha256(self.text.encode()).hexdigest()[:12]
        return f"{self.title}#{self.chunk_index}#{digest}"

    def as_hit(self) -> RetrievedChunk:
        """What build_messages reads: the title, page and text of a retrieved chunk."""
        chunk = StoredChunk("", self.chunk_index, self.text, self.title, self.page, self.heading, 0)
        return RetrievedChunk(chunk)


def corpus_fingerprint() -> str:
    digest = hashlib.sha256()
    for name, data in load_corpus().items():
        digest.update(name.encode() + b"\0" + data + b"\0")
    return digest.hexdigest()


class PassageStore:
    """Each question's passages, retrieved once and reused by every model and every run. Chunks
    are stored once and referenced by `title#chunk_index`, since questions share them. A store
    retrieved from another corpus, or with another passage count, is refused rather than mixed."""

    def __init__(self, path: Path, top_k: int, corpus: str | None = None):
        self.path, self.top_k = path, top_k
        self.corpus = corpus or corpus_fingerprint()
        self.chunks: dict[str, Passage] = {}
        self.questions: dict[str, dict] = {}
        self.parity_checked: list[str] = []
        if path.exists():
            data = json.loads(path.read_text("utf-8"))
            if data["top_k"] != top_k or data["corpus"] != self.corpus:
                raise SystemExit(
                    f"{path} holds passages for another corpus or passage count; "
                    "delete it to retrieve them again"
                )
            self.chunks = {key: Passage(**c) for key, c in data["chunks"].items()}
            self.questions = data["questions"]
            self.parity_checked = data.get("parity_checked", [])

    def missing(self, wanted: list[Item]) -> list[Item]:
        """Questions with no passages yet, or whose wording changed since they were retrieved."""
        return [i for i in wanted if self.questions.get(i.id, {}).get("question") != i.question]

    def put(self, item: Item, passages: list[Passage]) -> None:
        for p in passages:
            self.chunks[p.key] = p
        self.questions[item.id] = {"question": item.question, "passages": [p.key for p in passages]}

    def get(self, item: Item) -> list[Passage]:
        return [self.chunks[key] for key in self.questions[item.id]["passages"]]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "top_k": self.top_k,
            "corpus": self.corpus,
            "parity_checked": self.parity_checked,
            "questions": dict(sorted(self.questions.items())),
            "chunks": {key: asdict(p) for key, p in sorted(self.chunks.items())},
        }
        self.path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", "utf-8")


async def retrieve(gw: Gateway, item: Item, top_k: int, attempts: int = 5) -> list[Passage]:
    """/v1/rag/search, reranked. Under load the server may skip reranking, which /v1/rag/answer
    would have done on a quiet one: those results are retried, not frozen."""
    for attempt in range(1, attempts + 1):
        r = await gw.call(
            "POST",
            "/v1/rag/search",
            headers=gw.auth,
            json={"query": item.question, "top_k": top_k, "rerank": True},
        )
        r.raise_for_status()
        data = r.json()
        if data["reranked"] or not data["hits"]:
            return [
                Passage(h["title"], h["chunk_index"], h["page"], h["heading"], h["text"])
                for h in data["hits"]
            ]
        await asyncio.sleep(5 * attempt)
    raise RuntimeError(f"{item.id}: the server skipped reranking {attempts} times")


async def check_parity(gw: Gateway, store: PassageStore, wanted: list[Item], model: str) -> None:
    """The frozen passages must be the ones /v1/rag/answer hands a model, in the same order."""
    for item in wanted:
        r = await gw.call(
            "POST",
            "/v1/rag/answer",
            headers=gw.auth,
            json={"question": item.question, "model": model, "top_k": store.top_k, "cache": False},
        )
        r.raise_for_status()
        served = [c["text"] for c in r.json()["citations"]]
        if served != [p.text for p in store.get(item)]:
            raise RuntimeError(f"{item.id}: /v1/rag/answer serves other passages than /search")
        store.parity_checked.append(item.id)


# --- routes that exist for the run only ---------------------------------------------------------

ROUTES_NOTE = "eval.compare_models"  # tells a canary left by a killed run from someone's rollout


async def publish_routes(gw: Gateway, config: str) -> None:
    """Serve the comparison's own route table, as a canary at 100%. A rollout that is somebody
    else's is never replaced."""
    r = await gw.call("GET", "/v1/admin/routes", headers=gw.admin)
    r.raise_for_status()
    canary = r.json()["canary"]
    if canary and canary["note"] != ROUTES_NOTE:
        raise SystemExit("a canary rollout is in progress; promote or withdraw it first")
    r = await gw.call(
        "PUT",
        "/v1/admin/routes/canary",
        headers=gw.admin,
        json={"config": config, "weight": 100, "note": ROUTES_NOTE},
    )
    r.raise_for_status()
    await asyncio.sleep(1.5)  # each replica re-reads the table within a second


async def withdraw_routes(gw: Gateway) -> None:
    await gw.call("DELETE", "/v1/admin/routes/canary", headers=gw.admin)


# --- answers, one line each as they arrive ------------------------------------------------------


@dataclass
class Answer(Result):
    model: str = ""
    repeat: int = 1
    completion_tokens: int | None = None
    cost_usd: float | None = None
    # Another deployment was tried first: the answer is not the route's own model's.
    fell_back: bool = False


class AnswerLog:
    """One model's answers for one run, appended as they arrive. The last line for a question
    wins, and only an answer without an error counts as done."""

    def __init__(self, path: Path):
        self.path = path

    def load(self) -> dict[str, Answer]:
        if not self.path.exists():
            return {}
        answers = {}
        for line in self.path.read_text("utf-8").splitlines():
            if line.strip():
                a = Answer(**json.loads(line))
                answers[a.id] = a
        return answers

    def append(self, answer: Answer) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(answer), ensure_ascii=False) + "\n")


def log_path(out: Path, model: str, repeat: int) -> Path:
    safe = re.sub(r"[^\w.-]", "_", model)
    return out / f"{safe}.r{repeat}.jsonl"


async def generate(
    gw: Gateway, model: str, item: Item, passages: list[Passage], repeat: int
) -> Answer:
    """The prompt /v1/rag/answer would send, to one route, scored as answer_eval scores it."""
    answer = Answer(item.id, item.kind, item.question, item.gold, model=model, repeat=repeat)
    if not passages:  # what /v1/rag/answer says without calling a model
        answer.answer = NO_CONTEXT_ANSWER
        score(answer, [], set(), list(item.evidence))
        return answer
    messages = build_messages(item.question, [p.as_hit() for p in passages])
    body = {
        "model": model,
        "messages": [m.model_dump() for m in messages],
        "temperature": 0,
        "cache": False,
    }
    try:
        for attempt in range(1, MAX_RETRIES + 2):
            started = time.perf_counter()
            r = await gw.call("POST", "/v1/chat/completions", headers=gw.auth, json=body)
            if r.status_code != 503 or attempt > MAX_RETRIES:
                break
            # As answer_eval: wait out an open circuit, and count it, rather than score a refusal.
            answer.retries += 1
            await asyncio.sleep(max(float(r.headers.get("retry-after", 5)), 10.0 * attempt))
        answer.latency_s = round(time.perf_counter() - started, 2)  # the answered attempt only
        if r.status_code != 200:
            answer.error = f"{r.status_code}: {r.text[:200]}"
            return answer
        data = r.json()
    except httpx.HTTPError as e:
        answer.error = f"{type(e).__name__}: {e}"
        return answer
    meta = data.get("nexusgate") or {}
    usage = data.get("usage") or {}
    answer.answer = data["choices"][0]["message"]["content"]
    answer.prompt_tokens = usage.get("prompt_tokens")
    answer.completion_tokens = usage.get("completion_tokens")
    answer.cost_usd = meta.get("cost_usd")
    answer.deployment = meta.get("deployment")
    answer.llm_calls = 1
    answer.fell_back = any(a.get("outcome") != "success" for a in meta.get("attempts", []))
    cited = {n for n in cited_numbers(answer.answer) if 1 <= n <= len(passages)}
    score(answer, [p.text for p in passages], cited, list(item.evidence))
    return answer


async def answer_all(
    gw: Gateway,
    model: str,
    repeat: int,
    wanted: list[Item],
    store: PassageStore,
    log: AnswerLog,
    concurrency: int,
    host: HostCPU | None = None,
) -> int:
    """Ask what this run hasn't answered yet; returns how many were asked."""
    done = log.load()
    todo = [i for i in wanted if i.id not in done or done[i.id].error]
    sem = asyncio.Semaphore(concurrency)
    finished = 0

    async def one(item: Item) -> None:
        nonlocal finished
        async with sem:
            started_at = time.time()
            answer = await generate(gw, model, item, store.get(item), repeat)
            if host is not None:
                answer.host_busy_pct = host.mean(started_at, time.time())
        log.append(answer)
        finished += 1
        if finished % 10 == 0 or finished == len(todo):
            print(f"  {model} #{repeat}: {finished}/{len(todo)}", flush=True)

    await asyncio.gather(*(one(i) for i in todo))
    return len(todo)


async def compare(
    gw: Gateway,
    wanted: list[Item],
    store: PassageStore,
    out: Path,
    models: list[str],
    repeats: int,
    concurrency: int,
    parity_model: str = "mock",
    host: HostCPU | None = None,
    quiet_wait: float = 900,
    routes: str | None = None,
) -> None:
    published = False
    await gw.create_key(**KEY_LIMITS)
    try:
        if missing := store.missing(wanted):
            print(
                f"Retrieving passages for {len(missing)} question(s) into {store.path}", flush=True
            )
            await gw.ingest()
            for item in missing:
                store.put(item, await retrieve(gw, item, store.top_k))
            await check_parity(gw, store, missing[:PARITY_CHECKS], parity_model)
            store.save()
            await gw.delete_documents()  # answers need only the frozen passages
        # Once, as answer_eval does: waiting before every block cost up to 15 minutes each on a
        # busy host. Each answer records the host's load instead, and the report counts them.
        if host is not None:
            print(f"Waiting up to {quiet_wait:.0f} s for a quiet host", flush=True)
            await wait_for_quiet_host(host, timeout_s=quiet_wait)
        if routes:
            await publish_routes(gw, routes)
            published = True
        # Runs alternate between models, so a host that slows down mid-way doesn't fall on one.
        for repeat in range(1, repeats + 1):
            for model in models:
                log = AnswerLog(log_path(out, model, repeat))
                await answer_all(gw, model, repeat, wanted, store, log, concurrency, host)
    finally:
        if published:
            await withdraw_routes(gw)
        await gw.teardown()


# --- the comparison -----------------------------------------------------------------------------


def mcnemar_p(gains: int, losses: int) -> float:
    """Exact two-sided McNemar test: how often a split at least this uneven arises if every
    question that changed was as likely to change either way, which is what noise does."""
    n = gains + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(gains, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


# What the paired comparison looks at: (name, which questions, which score).
PAIRED = (
    ("Correct", "answerable", "correct"),
    ("Cites a passage", "answerable", "cited"),
    ("Declines unanswerable", "unanswerable", "abstained"),
)


def _in(group: str, answer: Answer) -> bool:
    return (answer.kind == "unanswerable") == (group == "unanswerable")


def flips(a: dict[str, Answer], b: dict[str, Answer], group: str, attr: str) -> tuple[int, int]:
    """(gains, losses): questions where b scores and a doesn't, and the reverse. Only questions
    both answered without an error count."""
    both = [
        q for q in a.keys() & b.keys() if not a[q].error and not b[q].error and _in(group, a[q])
    ]
    gains = sum(1 for q in both if getattr(b[q], attr) and not getattr(a[q], attr))
    losses = sum(1 for q in both if getattr(a[q], attr) and not getattr(b[q], attr))
    return gains, losses


def verdict(pairs: list[tuple[int, int]], noise: int | None) -> str:
    """Beyond noise: significant in every pair of runs, and each net difference bigger than the
    number of questions either model changes between its own runs."""
    worst_p = max(mcnemar_p(gains, losses) for gains, losses in pairs)
    smallest_net = min(abs(gains - losses) for gains, losses in pairs)
    if worst_p >= SIGNIFICANCE:
        return "within noise"
    if noise is None:
        return "significant; noise floor not measured (--repeats 2)"
    return "**beyond noise**" if smallest_net > noise else "within noise"


def _p(value: float) -> str:
    return "p < 0.001" if value < 0.001 else f"p = {value:.3f}"


def _percentile(values: list[float], q: float) -> float | None:
    values = sorted(values)
    return values[min(len(values) - 1, round(q * (len(values) - 1)))] if values else None


def run_summary(answers: list[Answer]) -> dict:
    ok = [a for a in answers if not a.error]
    answerable = [a for a in ok if a.kind != "unanswerable"]
    unanswerable = [a for a in ok if a.kind == "unanswerable"]

    def tally(group: list[Answer], attr: str) -> list[int]:
        return [sum(bool(getattr(a, attr)) for a in group), len(group)]

    busy = [a.host_busy_pct for a in ok if a.host_busy_pct is not None]
    return {
        "answered": len(ok),
        "errors": len(answers) - len(ok),
        "retries": sum(a.retries for a in answers),
        "correct": tally(answerable, "correct"),
        "correct_by_kind": {
            k: tally([a for a in answerable if a.kind == k], "correct") for k in KINDS
        },
        "retrieved": tally(answerable, "retrieved"),
        "cited": tally(answerable, "cited"),
        "cited_right": tally(answerable, "cited_right"),
        "declined_unanswerable": tally(unanswerable, "abstained"),
        "declined_answerable": tally(answerable, "abstained"),
        "unsupported": [sum(bool(a.unsupported) for a in ok), len(ok)],
        "latency_s": {
            "p50": statistics.median(a.latency_s for a in ok) if ok else None,
            "p95": _percentile([a.latency_s for a in ok], 0.95),
        },
        "prompt_tokens_p50": _median([a.prompt_tokens for a in ok]),
        "completion_tokens_p50": _median([a.completion_tokens for a in ok]),
        "tokens_total": sum((a.prompt_tokens or 0) + (a.completion_tokens or 0) for a in ok),
        "cost_usd": round(sum(a.cost_usd or 0 for a in ok), 6),
        "deployments": dict(Counter(a.deployment or "none" for a in ok).most_common()),
        "fell_back": sum(a.fell_back for a in ok),
        "host_busy_over_threshold": sum(b > BUSY_HOST for b in busy),
    }


def _median(values: list[int | None]) -> float | None:
    present = [v for v in values if v is not None]
    return statistics.median(present) if present else None


def _n(pair: list[int]) -> str:
    return f"{pair[0]}/{pair[1]}"


ROWS = (
    ("Correct (all gold facts)", lambda s: _n(s["correct"])),
    ("… paraphrases (semantic)", lambda s: _n(s["correct_by_kind"]["semantic"])),
    ("… naming an identifier (lexical)", lambda s: _n(s["correct_by_kind"]["lexical"])),
    ("… bare identifiers (terse)", lambda s: _n(s["correct_by_kind"]["terse"])),
    ("Evidence among the passages given", lambda s: _n(s["retrieved"])),
    ("Cites a passage", lambda s: _n(s["cited"])),
    ("Cites one holding the evidence", lambda s: _n(s["cited_right"])),
    ("Declines unanswerable questions", lambda s: _n(s["declined_unanswerable"])),
    ("Declines an answerable one", lambda s: _n(s["declined_answerable"])),
    ("Number or identifier found in no passage", lambda s: _n(s["unsupported"])),
    (
        "Latency p50 / p95",
        lambda s: (
            f"{s['latency_s']['p50']:.2f} s / {s['latency_s']['p95']:.2f} s"
            if s["answered"]
            else "-"
        ),
    ),
    (
        "Tokens p50, prompt / completion",
        lambda s: (
            f"{s['prompt_tokens_p50']:g} / {s['completion_tokens_p50']:g}"
            if s["prompt_tokens_p50"] is not None
            else "-"
        ),
    ),
    ("Cost of the run, gateway pricing", lambda s: f"${s['cost_usd']:.4f}"),
    ("Answered by", lambda s: ", ".join(f"{d} {n}" for d, n in s["deployments"].items())),
    ("Fell back to another deployment", lambda s: str(s["fell_back"])),
    ("Errors / 503s waited out", lambda s: f"{s['errors']} / {s['retries']}"),
    (
        f"Asked with the host over {BUSY_HOST:.0f}% busy",
        lambda s: str(s["host_busy_over_threshold"]),
    ),
)


def report(out: Path, wanted: list[Item], models: list[str], repeats: int) -> tuple[str, dict]:
    """The side-by-side table and the paired comparisons, as Markdown and as data."""
    ids = {i.id for i in wanted}
    runs = {
        (m, r): {q: a for q, a in AnswerLog(log_path(out, m, r)).load().items() if q in ids}
        for m in models
        for r in range(1, repeats + 1)
    }
    names = {(m, r): m if repeats == 1 else f"{m} #{r}" for m, r in runs}
    summaries = {key: run_summary(list(answers.values())) for key, answers in runs.items()}

    lines = ["| | " + " | ".join(names[k] for k in runs) + " |", "|---" * (len(runs) + 1) + "|"]
    for label, cell in ROWS:
        lines.append(f"| {label} | " + " | ".join(cell(summaries[k]) for k in runs) + " |")

    noise = {}
    comparisons = []
    for m in models:
        if repeats >= 2:
            noise[m] = {}
            for label, group, attr in PAIRED:
                noise[m][label] = sum(flips(runs[(m, 1)], runs[(m, 2)], group, attr))
            comparisons.append(
                {
                    "between": f"{m} #1 and {m} #2 (run-to-run noise)",
                    "cells": [f"{noise[m][label]} changed" for label, _, _ in PAIRED],
                }
            )
    for i, a in enumerate(models):
        for b in models[i + 1 :]:
            cells = []
            for label, group, attr in PAIRED:
                pairs = [
                    flips(runs[(a, r)], runs[(b, r)], group, attr) for r in range(1, repeats + 1)
                ]
                floor = max(noise[a][label], noise[b][label]) if repeats >= 2 else None
                shown = "; ".join(
                    f"+{gains} / \u2212{losses}, {_p(mcnemar_p(gains, losses))}"
                    for gains, losses in pairs
                )
                cells.append(f"{shown}: {verdict(pairs, floor)}")
            comparisons.append({"between": f"{b} vs {a}", "cells": cells})

    lines += ["", "| Question by question | " + " | ".join(p[0] for p in PAIRED) + " |"]
    lines.append("|---" * (len(PAIRED) + 1) + "|")
    lines += [f"| {c['between']} | " + " | ".join(c["cells"]) + " |" for c in comparisons]
    data = {
        "label": out.name,
        "models": models,
        "repeats": repeats,
        "questions": len(wanted),
        "runs": {names[k]: s for k, s in summaries.items()},
        "noise": noise,
        "comparisons": comparisons,
    }
    return "\n".join(lines) + "\n", data


def write_report(out: Path, wanted: list[Item], models: list[str], repeats: int) -> str:
    markdown, data = report(out, wanted, models, repeats)
    (out / "report.md").write_text(markdown, encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return markdown


# --- the command --------------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True, help="answers/compare/<label>/ holds the run")
    parser.add_argument("--models", help="route aliases, in order, e.g. local,mock")
    parser.add_argument("--routes", help="a route table (YAML) to serve for this run only")
    parser.add_argument("--repeats", type=int, default=1, help="2 measures run-to-run noise")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="passages per question")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--admin-token", default=os.environ.get("NEXUSGATE_ADMIN_TOKEN"))
    parser.add_argument("--concurrency", type=int, default=2, help="the model server has 2 slots")
    parser.add_argument("--limit", type=int, help="only the first N questions of each set")
    parser.add_argument("--ids", help="only these questions, e.g. q01,q02,u01")
    parser.add_argument(
        "--parity-model", default="mock", help="route used to check /v1/rag/answer's passages"
    )
    parser.add_argument(
        "--quiet-wait", type=float, default=900, help="seconds to wait for a quiet host, once"
    )
    parser.add_argument("--report-only", action="store_true", help="tables from saved answers")
    args = parser.parse_args()

    out = COMPARE_DIR / args.label
    meta_path = out / "meta.json"
    if args.report_only:
        if not meta_path.exists():
            parser.error(f"no run at {out}")
        meta = json.loads(meta_path.read_text("utf-8"))
    else:
        if not args.models or not args.admin_token:
            parser.error("--models and --admin-token (or NEXUSGATE_ADMIN_TOKEN) are required")
        meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
        asked = {
            "models": args.models.split(","),
            "repeats": args.repeats,
            "top_k": args.top_k,
            "limit": args.limit,
            "ids": args.ids,
        }
        if meta and {k: meta[k] for k in asked} != asked:
            parser.error(f"{out} was started with {meta}; resume it with the same options")
        meta = meta or {**asked, "started": datetime.now(UTC).isoformat(timespec="seconds")}
        out.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    wanted = items(meta["limit"], set(meta["ids"].split(",")) if meta["ids"] else None)
    if not args.report_only:
        store = PassageStore(COMPARE_DIR / f"passages-k{meta['top_k']}.json", meta["top_k"])
        gw = Gateway(args.base_url, args.admin_token)
        with HostCPU() as host:
            asyncio.run(
                compare(
                    gw,
                    wanted,
                    store,
                    out,
                    meta["models"],
                    meta["repeats"],
                    args.concurrency,
                    args.parity_model,
                    host,
                    args.quiet_wait,
                    Path(args.routes).read_text("utf-8") if args.routes else None,
                )
            )
    print(write_report(out, wanted, meta["models"], meta["repeats"]))
    print(f"-> {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
