# Answer evaluation

Retrieval is measured in [README.md](README.md). This measures what comes after it: given the
passages, is the answer correct, does it stay within them, does it cite them, and does it admit
when they don't hold the answer? It runs against the self-hosted model, Qwen2.5-1.5B-Instruct
(4-bit, CPU), the one model this project can run without an API key.

```bash
python -m eval.answer_eval --admin-token "$ADMIN_TOKEN"                 # the `local` route
python -m eval.answer_eval --model mock --label control                 # the negative control
python -m eval.answer_eval --endpoint agent --label agent-local         # the research agent
python -m eval.answer_eval --ids q70,q71 --label recheck                # re-ask a few questions
python -m eval.answer_eval --top-k 5 --label rag-local-k5               # not the route's passage count
python -m eval.answer_eval --resummarise eval/answers/rag-local.json    # after a label change
python -m eval.compare_models --models local,mock --label local-vs-mock --repeats 2  # side by side
```

Raw results in [`answers/`](answers/): every question, answer and score for the one-shot runs
(`rag-local`, and its repeat `rag-local-2`), the agent (`agent-local`, and the earlier
`agent-local-capped`), the citation prompts (`rag-cite-*`), the passage counts (`rag-local-k5`,
`rag-local-k3`, and their reverse-order repeats `-b`), the control, the hand review of the first
run (`rag-local.review.jsonl`), and the side-by-side runs (`compare/`).

## Method

**End to end, through the API.** [`answer_eval.py`](answer_eval.py) gives a fresh tenant the 13
corpus documents through the upload endpoint and the ingestion workers, then sends every question
to `/v1/rag/answer` with `temperature: 0` and the cache off: hybrid retrieval, reranking, the top
5 passages (3 since [the run below](#fewer-passages)), the production prompt. What is scored is
what a client receives.

**The questions.** The 102 labelled questions of the retrieval eval, which carry a gold answer and
the evidence spans that hold it, plus 14 [unanswerable ones](unanswerable.jsonl): in-domain
questions (parental leave, the approved programming languages, the budget for a team offsite) that
the corpus does not answer, each listing terms whose appearance in the corpus would make it
answerable. A test fails if one appears.

**Deterministic scoring, no LLM judge.** The only model to hand is the 1.5B one being judged.
Per question:

| | |
|---|---|
| retrieved | a passage given to the model holds an evidence span; if none does, the question tested retrieval |
| correct | every number and identifier of the gold answer, and at least half of the content words it adds to the question |
| cited / cited right | the answer cites a passage inline (`[n]`) / cites one that holds the evidence |
| unsupported | numbers or identifiers in the answer that appear in neither the question nor any passage |
| abstained | it says it doesn't know, as the prompt asks when the passages fall short |

**Checked that it can fail, three ways.**

- *A negative control.* The `mock` route answers by echoing the question. It scores 0.000 on every
  metric. Before the scorer discounted words the question already holds, it gave three echoes
  credit ("Which team owns billing-reconciler?" earned half of "The Revenue team" for "team").
- *Self-consistency.* Every gold answer scores correct against itself; a unit test holds both.
- *A hand review of every answer* ([`rag-local.review.jsonl`](answers/rag-local.review.jsonl)),
  each judged correct, terse (answers the question, omits a detail the gold gives), incomplete
  (misses a fact the question needs) or wrong. The scorer is strict by design — correct means
  *all* the gold facts — and agrees with the strict hand verdict on **99 of 102**. The three
  misses: a synonym it can't see ("exceeds 2%" for "above 2%"), and two answers it credited that
  say the opposite of the gold, once with a "not" ("the deploy pipeline will not fail") and once
  with a "you can" that its own clause contradicts. Lexical matching cannot read negation; that is
  what an LLM judge would add. On abstention it agrees on all 14.

Reading the answers also caught two of my labels being wrong. "Which paging tool sends the on-call
alerts?" was meant to be unanswerable, and the model answered it correctly: the corpus names
*Beacon*, which my absence terms (PagerDuty, Opsgenie) never looked for. And a per-diem question
turned out to be answered by a meal allowance that applies to every trip. Both were dropped, and
the saved run re-summarised with `--resummarise`; the counts below are after that.

## Results

`local` route, 102 answerable and 14 unanswerable questions, 0 errors. Scorer figures, with the
hand review beside them:

| Answerable (102) | Scorer | Hand review |
|---|---|---|
| Evidence among the passages given | **1.000** | |
| Correct (all gold facts) | 0.676 | 68 (0.667) |
| Answers the question, nothing false | | 79 (0.775): 68 correct + 11 terse |
| Incomplete | | 7 |
| Wrong | | 16 (0.157) |
| Cites a passage inline | **0.039** | |
| Contains a number or identifier found in no passage | 0.000 | |

| By kind, hand review | n | Correct + terse | Wrong |
|---|---|---|---|
| semantic (a paraphrase) | 55 | 49 (0.89) | 5 |
| lexical (names an identifier) | 29 | 21 (0.72) | 5 |
| terse (a bare identifier, e.g. `NG-1017`) | 18 | 9 (0.50) | 6 |

| Unanswerable (14) | |
|---|---|
| Abstained, correctly | **8** (0.571) |
| Fabricated an answer from nearby facts | 3 |
| Misapplied a nearby fact | 1 |
| Answered something else | 2 |

Latency per answer, two at a time on 4 CPU threads: p50 23.5 s, p95 48 s.

## Findings

**1. Every error is the model's, not retrieval's.** The evidence was among the five passages for
all 102 questions. Hybrid retrieval and reranking delivered; what the model did with the passages
is the whole story.

**2. It reads prose well and tables badly.** 89% of paraphrased questions get a usable answer, 72%
of questions naming an identifier, and half of the bare identifiers, a third of which are answered
*wrongly*. The wrong ones read another row of the same table: NG-1012's meaning for NG-1017,
NG-1029's for both NG-1026 and NG-1031, NG-2017 named for NG-2021, the alert with runbook RB-114
named for RB-121. Once it found the right row of NG-2008 and read out its remedy column instead of
its meaning. The right row was in context every time, among near-identical ones: the problem
hybrid retrieval solved for search, reappearing in generation.

**3. It almost never cites.** 4 answers in 102 carry a `[n]`, though the prompt asks for one on
every claim. Anything that verifies an answer through its citations cannot rely on this model.
Prompting it harder makes it cite but answer worse ([below](#making-it-cite)).

**4. It doesn't invent numbers, but it borrows them.** No answer contained a number or identifier
absent from its passages. Yet it answered 6 of 14 unanswerable questions, 3 by assembling a claim
from nearby facts: "the probation period is six rotations" (new hires shadow *two* rotations),
"the maximum is 3 feature flags", "the Platform team owns the mobile app". The unsupported-specifics
check can't see these, because the borrowed number is in *some* passage. Abstention is the metric
that catches them, and it is right only 57% of the time.

**5. Slow, and the prompt is why.** 8.4 s per answer (p50) on a quiet host, mostly the prompt
being read at ~130 tokens/s ([SELF_HOSTED.md](../loadtest/SELF_HOSTED.md)): 677 tokens at the
median with five passages, as counted per answer since. (This said ~1,000 until it was counted;
that is the benchmark's synthetic prompt, not these.) The first run measured 23.5 s, recording
neither the host's load nor the model pod's memory; an otherwise identical repeat on a quiet host
took 8.4 s. Later runs record the host's load beside every answer, and the model server's prompt
cache was since found growing past its pod's memory (see the agent, below). Three passages answer
as well, in ~40% less time ([below](#fewer-passages)).

## What these numbers are for

They are a baseline the gateway can now be measured against, not a verdict on a 1.5B model. The
same run answers whether the research agent's critique-and-revise loop fixes the neighbouring-row
errors, whether a few-shot example makes the model cite, whether fewer passages trade accuracy for
latency, and how far a hosted model is ahead — each a re-run with one flag changed.

## The research agent

The same questions through `/v1/agents/research`, which plans its searches, drafts, has the model
critique its own draft against the passages, and revises once. Does that loop fix what the
one-shot answers got wrong?

**It first had to be made to finish, and the cause took three tries to find.** The first agent
run failed 97 of 116 questions, the second 70.

- *A runaway step.* Sampling the model server's `/slots` while re-asking a failed question caught
  one of the agent's steps 1,379 tokens into a loop when the route's 120 s timeout cut it off. None
  of the steps capped its reply, and the client never sees those calls, so nothing could. Every
  step now does ([`nodes.py`](../app/agents/nodes.py): plan 128, draft 512, critique 256, revise
  512 tokens, several times what each needs), and a cut reply says so in the trace. A later trace
  caught the critique looping on `- - - -` until its cap.
- *Not the laptop.* The failures that remained clustered in a stretch where the host was ~80% busy.
  Re-asking exactly those questions on a quiet host failed them again.
- *The model server running out of memory.* llama.cpp keeps processed prompts in RAM to reuse them,
  up to 8,192 MiB by default, inside a pod limited to 3 GiB. Over an eval's hundreds of distinct
  prompts the cache grew until the kernel evicted the memory-mapped weights — decode fell to 1.26
  tokens/s in the server's own log — and then OOM-killed the pod: ten times in one session. Each
  kill dropped the requests in flight, the crawl before it produced the timeouts, and enough
  timeouts opened the circuit for every caller. The cache is now bounded to 512 MiB
  ([`llm.yaml`](../infra/k8s/base/llm.yaml)), and a test holds it inside the pod's limit. The
  short benchmark in [SELF_HOSTED.md](../loadtest/SELF_HOSTED.md) never ran long enough to see it.

Separately, the eval now waits out a 503 (10, 20, 30 s, past the breaker's 30 s cooldown) and
counts the retries. Before, once the circuit opened it raced through ~60 questions in seconds,
each refused without reaching the model, and reported availability as if it were answer quality.

**Then its reviewer was turning "I don't know" into answers.** On the unanswerable questions, the
reviewer flagged honest "the passages don't say" drafts as *unanswered*, and the revisions
invented: "training every quarter", "multiple interviews", and once the reviewer's own word, `OK`,
returned to the client as the answer. The critique prompt now says a justified "don't know" is
correct and never to ask for facts the passages lack; a review with nothing to act on ends the run
instead of forcing a blind revision; and a revision that is just `OK` is discarded.

**Results**, the agent with all three fixes and the cache bounded, against a one-shot run on a
quiet host. All 116 answered, 2 retries; the model pod peaked at 1,925 MiB of its 3 GiB and never
restarted, against ten OOM kills before:

| | One-shot | Agent |
|---|---|---|
| Correct, scorer | 74/102 | 69/102 |
| Cites a passage | 3 | 5 |
| Declines unanswerable questions | 8/14 | 8/14 |
| Latency p50 / p95 | 8.4 s / 14 s | 28.4 s / 72 s |
| LLM calls per answer | 1 | 3.4 |

Question by question, against the noise floor of 5 flips between two identical one-shot runs:

| Comparison | Correct answers | Declined unanswerable |
|---|---|---|
| One-shot vs its repeat (noise) | +5 / −0 | +0 / −0 |
| One-shot vs agent | +7 / −12 | +1 / −1 |
| Agent before vs after the review fixes (both before the memory fix) | +10 / −8 | **+5 / −1** |

**6. On a 1.5B model, critique-and-revise does not beat one answer.** The agent fixed real
errors: the right row for NG-1017 and NG-1031, the engineering manager where one-shot named the
secondary, the 10 minutes a backlog alert has to last. It introduced about as many: NG-2005 for
NG-2002, 180 euros a night for Paris (250 is the Paris rate), a claim that NG-2021 is not a valid
code, "I don't know" to a question its passages answer. Of the twelve "losses", four are the
scorer's blind spots or terse-but-right answers (a garbled but correct "No", an answer that
*dropped* the one-shot's false clause, and two that give the value without repeating the
question back); eight are real. A reviewer as weak as the writer adds noise in both directions,
for 3.4 times the calls and 3.4 times the latency. Whether the loop pays with a model strong
enough to catch its own mistakes is the question a hosted model would answer.

**7. The review fixes doubled honest refusals.** Measured before the memory fix, under the same
conditions for both: unanswerable questions declined went from 3 to 7 of 12 (+5, −1), well clear
of the noise, while correct answers moved within it (+10, −8). With the memory fixed too, the
agent declines 8 of 14, exactly as often as one-shot answers do, where it had declined half as
often.

**8. Some leaks remain.** The model sometimes writes *about* the draft instead of answering ("The
draft answer is correct and does not need fixing.") or answers in the reviewer's bullet format;
only a bare `OK` is caught.

**9. Most of the failures were memory, not the agent.** Before the cache was bounded, runs lost
70 and 97 questions, and the timeouts clustered where the model server was being squeezed. After,
the same agent answered all 116, with the pod's memory flat at 1.7-1.9 GiB.

## Making it cite

One-shot answers cite a passage 3 times in 102. Can the prompt fix that? Three variants of the RAG
system prompt, each a full re-run of the eval against the 74/102 one-shot run above. The rule was
fixed before any of them ran: adopt the variant that cites most, **provided** correct answers stay
at 69 or above (74 minus the noise floor of 5) and declined unanswerable questions drop by at most
one (7 of 14 or better). Otherwise adopt none.

- **B**, a reminder after the passages: "Answer from these passages only, and end each sentence
  with the number of the passage it comes from", plus an inline example sentence about a page size.
- **B′**, the same reminder without the example. Added after B's results, to separate the
  reminder's effect from the example's; it was not in the original plan.
- **C**, B′'s reminder plus a worked example before the passages: two made-up passages, a question,
  and a cited answer, labelled as unrelated to the real ones.

| | Baseline | B | B′ | C |
|---|---|---|---|---|
| Correct, scorer | 74/102 | 57 | 62 | 60 |
| vs baseline, question by question | | +2 / −19 | +3 / −15 | +3 / −17 |
| Cites a passage | 3 | 32 | 78 | **93** |
| Cites a passage holding the evidence | 3 | 15 | **67** | 51 |
| Number or identifier found in no passage | 0 | 8 | 0 | 0 |
| Declines unanswerable questions | 8/14 | 2/14 | 6/12 | 9/14 |
| Answers that are only a citation, e.g. `[1]` | 0 | 0 | 4 | 1 |
| Errors | 0 | 0 | 2 | 0 |

B′'s two errors were the gateway's, not the model's (a 500 from a dead Qdrant connection and a
request dropped by a scale-down). Both are fixed, and are why that run has 12 unanswerable
questions. Latency is left out: the host's load differed between runs by more than the prompts did.

**No variant passes, so the prompt is unchanged.** All three fail on correct answers, and B on
declines too. Even counting C's three answers the scorer misread as right (a correct paraphrase,
and two correct "No"s it couldn't read) it reaches 63, still below 69.

**10. The inline example was copied verbatim.** 17 of B's answers are "The default page size is
50 items [2]." whatever the question. Every one of its answers with a number found in no passage
is that sentence, and it took the place of "I don't know" on 7 of the 14 unanswerable questions.
C's labelled worked example was copied by none.

**11. Citing costs answers, most on terse questions.** "End each sentence with a passage number"
turns answers into one short sentence. Of C's 17 losses, 7 state a wrong fact, 3 keep half of a
two-part answer ("acknowledge within 5 minutes", without the 15 minutes to reach a laptop), 4
collapse to an identifier or a bare citation (`EMBED_MAX_QUEUE [3]` for "how many embedding calls
may wait"), and 3 are the scorer's misreadings. Bare-identifier questions fall from 44% correct to
22% under both B′ and C.

**12. More citations are not better citations.** C attaches a number to 93 answers, but only 51
cite a passage that holds the evidence; B′ cites less and is right more (67). The worked example
taught the model to write a number, not to choose it.

On this model the citation markers in an answer can't be trusted either way: absent without
prompting, often wrong with it. The `/v1/rag/answer` response already returns every retrieved
passage with a `cited` flag, so a client can show the five passages as sources, rather than rely
on the markers. Whether a stronger model cites without losing accuracy is a re-run on a hosted
route.

## Fewer passages

On a CPU the model reads every passage before it writes a word (finding 5), and the evidence was
among the top five for all 102 questions (finding 1). Is it among the top three, and does the model
answer as well from them? The rule was fixed before the first run: give the `local` route 3
passages **if** correct answers drop by at most 5 (the noise floor), declined unanswerable
questions by at most one, **and** the median answer gets at least 25% faster. Otherwise keep 5.

Two pairs of runs, the same 116 questions each time. Pair A ran 5 passages, then 3. Pair B ran
them in the opposite order, restarting the model server before each run, so neither the order nor
what the server's prompt cache kept from an earlier run could favour either count.

| | A: 5 | A: 3 | B: 3 | B: 5 |
|---|---|---|---|---|
| Correct, scorer | 70/102 | 71 | 72 | 71 |
| Evidence among the passages given | 102 | 102 | 102 | 102 |
| Declines unanswerable questions | 8/14 | 8/14 | 8/14 | 8/14 |
| Declines an answerable one | 0 | 1 | 1 | 0 |
| Cites a passage | 4 | 3 | 2 | 3 |
| Number or identifier found in no passage | 0 | 0 | 0 | 0 |
| Prompt tokens, p50 | 677 | 447 | 447 | 677 |
| Latency p50 / p95 | 7.30 s / 12.8 s | **4.18 s** / 8.23 s | **4.55 s** / 7.88 s | 7.09 s / 12.7 s |
| Answers asked while the host was over 35% busy | 2 | 2 | 13 | 0 |
| Errors | 0 | 0 | 0 | 0 |

**Both pairs pass, so the `local` route now gives 3.** One more correct answer each time, the same
declines, and the median answer 43% and 36% faster. B's 3-passage run is the slower of the two
with the busier host, and still well inside the rule.

**13. Fewer passages fix some neighbouring-row errors.** The two pairs flipped the same five
questions. Both gained q01, q85 and q87. Given five passages, the model answered error codes
NG-1017 and NG-1026 from neighbouring rows of the error table (a revoked key, an unsupported file
type), and asked who is paged after 15 minutes, named the 5-minute step of the escalation; given
three, it got all three right. Finding 2's failure, with fewer near-identical rows in context.

**14. What three passages cost is detail.** Both lost q55 and q89, each by keeping half of the
gold: "the gateway is shedding load" without the saturated embedding queue behind it, and
"EMBED_MAX_QUEUE is 64" without what it counts — terse, not wrong, by the hand review's standard.
And "Should high CPU usage wake somebody up at night?" gets "I don't know" from three passages in
both runs, where five answered it.

Only the self-hosted model's routes change: it is a field on the deployment (`rag_top_k` in
[`routes.yaml`](../config/routes.yaml)), and a client's `top_k` still wins. Hosted models weren't
measured, and one that reads prompts fast has less to gain, so they keep 5; so does `default` when
it falls through to the self-hosted model, because passages are retrieved before the fallback
chain runs. The research agent keeps its own `top_k`, also unmeasured.

## Comparing models

[`compare_models.py`](compare_models.py) puts the same 116 questions through several routes and
writes them side by side. It is built so that a difference between two columns is the models':

- **The same passages for everyone.** Each question's top 5 are retrieved once, reranked, and
  frozen ([`passages-k5.json`](answers/compare/passages-k5.json)). Every route gets the prompt
  `/v1/rag/answer` would build from them, made by the app's own function, so the latency below is
  the model's alone. Before anything is frozen, three questions go to `/v1/rag/answer` itself, and
  the run stops if it hands a model other passages.
- **Its own noise, measured.** Each route answers everything twice. A difference counts only if an
  exact paired test (McNemar, p < 0.05) says so in both pairs of runs *and* it is bigger than the
  number of questions either route changes between its own two runs.
- **Resumable.** Every answer is saved as it arrives, and a re-run asks only what is missing or
  failed.

The first run checks the harness, not a model choice: the self-hosted model against the `mock`
route, which echoes the question and so must score nothing.

| | local #1 | local #2 | mock #1 | mock #2 |
|---|---|---|---|---|
| Correct (all gold facts) | 70/102 | 73/102 | 0/102 | 0/102 |
| … paraphrases (semantic) | 46/55 | 49/55 | 0/55 | 0/55 |
| … naming an identifier (lexical) | 17/29 | 18/29 | 0/29 | 0/29 |
| … bare identifiers (terse) | 7/18 | 6/18 | 0/18 | 0/18 |
| Evidence among the passages given | 102/102 | 102/102 | 102/102 | 102/102 |
| Cites a passage | 3/102 | 3/102 | 0/102 | 0/102 |
| Declines unanswerable questions | 8/14 | 8/14 | 0/14 | 0/14 |
| Number or identifier found in no passage | 0/116 | 0/116 | 0/116 | 0/116 |
| Latency p50 / p95 (**unreliable**, see below) | 8.73 s / 19.1 s | 7.96 s / 15.6 s | 0.09 s / 0.09 s | 0.09 s / 0.09 s |
| Tokens p50, prompt / completion | 677 / 18 | 677 / 18 | 461 / 11 | 461 / 11 |
| Cost of the run, gateway pricing | $0 | $0 | $0.0626 | $0.0626 |
| Errors, or answered by a fallback | 0 | 0 | 0 | 0 |
| Asked with the host over 35% busy | 71 | 11 | 0 | 0 |

| Question by question | Correct | Cites a passage | Declines unanswerable |
|---|---|---|---|
| local #1 and local #2 (noise) | 5 changed | 0 changed | 0 changed |
| mock #1 and mock #2 (noise) | 0 changed | 0 changed | 0 changed |
| mock vs local | −70 and −73, p < 0.001: **beyond noise** | −3 and −3, p = 0.25: within noise | −8 and −8, p = 0.008: **beyond noise** |

**15. Two of the three differences are real, and the harness refuses the third.** Correct answers
and declines are far outside the noise. Citations are not: 3 against 0 looks like a difference,
and it is even repeatable, but three questions are too few to tell from chance.

**16. The noise is 5 questions again.** The self-hosted model's two runs gave different text for 17
of 116 questions and changed the score of 5, the same floor the earlier repeats measured. So two
models have to differ by a net 6 of the 102 at the very least for this to call it, and one run with
73 against another with 70 shows nothing: that is one model against itself. Its 70 and 73 also
match the 70 and 71 of the earlier 5-passage runs, which went through `/v1/rag/answer`.

**The latency row is not a measurement of the model.** Other work on this machine kept it up to
99% busy during `local #1`, and 71 of its 116 answers were asked with the host over 35% busy.
[Fewer passages](#fewer-passages) has the numbers from a quieter host: 7.1–7.3 s at p50 with the
same 5 passages. Prompt tokens aren't comparable across these two columns either, because each
route reports its own count and `mock` counts words, not tokens.

## A second local model

Is there a better model for the same 3 GiB? The candidate is Qwen3.5-2B (Q4_K_M, 1.28 GB), pinned by
revision and SHA-256 like the current one. It runs beside it as
[its own deployment](candidate/llm.yaml), with the same server, settings, CPU and memory limit, and
with thinking off, on [routes that exist only for the run](candidate/routes.yaml). Both models answer
the 116 questions twice from the 5 frozen passages, taking turns.

**The rule, written before the first run.** Recommend switching only if all four hold:

1. **Better at something.** At least one of correct answers, citations and declined unanswerable
   questions is better beyond noise, as defined [above](#comparing-models).
2. **Worse at nothing.** None of the three is worse beyond noise, and it doesn't put more numbers or
   identifiers into its answers that are in no passage.
3. **It fits.** No restart, and a peak of at most 2.85 GiB of the 3 GiB limit.
4. **It isn't much slower.** Latency at p50 is at most 1.5 times the current model's. If the host was
   too busy to say, the recommendation waits for a quiet run.

**The result.** No answer came from a fallback, none was an error, and the host was never over 35%
busy, so this time the latency counts.

| | current #1 | current #2 | candidate #1 | candidate #2 |
|---|---|---|---|---|
| Correct (all gold facts) | 71/102 | 71/102 | **86/102** | **85/102** |
| … paraphrases (semantic) | 47/55 | 47/55 | 48/55 | 49/55 |
| … naming an identifier (lexical) | 17/29 | 18/29 | 25/29 | 23/29 |
| … bare identifiers (terse) | 7/18 | 6/18 | 13/18 | 13/18 |
| Cites a passage | 3/102 | 3/102 | **90/102** | **92/102** |
| … one that holds the evidence | 3/102 | 3/102 | 88/102 | 91/102 |
| Declines unanswerable questions | 8/14 | 8/14 | **14/14** | **14/14** |
| Declines an answerable one | 0/102 | 0/102 | 7/102 | 4/102 |
| Number or identifier found in no passage | 0/116 | 0/116 | 3/116 | 2/116 |
| Latency p50 / p95 | 7.14 s / 12.8 s | 6.78 s / 12.6 s | 11.54 s / 27.5 s | 11.38 s / 28.5 s |
| Completion tokens, p50 | 18 | 18 | 51 | 53 |

| Question by question | Correct | Cites a passage | Declines unanswerable |
|---|---|---|---|
| current #1 and #2 (noise) | 4 changed | 0 changed | 0 changed |
| candidate #1 and #2 (noise) | 7 changed | 6 changed | 0 changed |
| candidate vs current, run 1 | +23 / −8, p = 0.011 | +88 / −1, p < 0.001 | +6 / −0, p = 0.031 |
| candidate vs current, run 2 | +20 / −6, p = 0.009 | +90 / −1, p < 0.001 | +6 / −0, p = 0.031 |
| | **beyond noise** | **beyond noise** | **beyond noise** |

**17. The candidate answers better, and every one of the three differences is bigger than noise.**
The gain is in the tables of near-identical rows, where the current model reads the neighbouring
one: identifiers go from 24 of 47 to 36–38, and paraphrases barely move. It is also the first thing
tried here that makes answers cite without making them worse. Three
[prompt variants](#making-it-cite) bought citations with 12–17 correct answers; this model brings
them with 14–15 more. It has its own habits, though. In both runs it answered three questions with
nothing but `[1]`, which counts as citing and is useless. It truly declined one question whose
answer was in front of it; the others in that row are answers with a "the context does not specify"
attached, which the scoring reads as declining.

**18. It misses the rule on speed, by 1.6–1.7 times against 1.5.** Asked directly, one request at a
time, it reads 138 tokens/s against 175 and writes 22 against 28, so about 1.27 times slower. The
rest is length: 51 tokens for a median answer against 18, most of them opening with "Based on the
provided context".

**19. It fits, with nothing to spare.** No restart and no OOM kill in 232 answers. The pod's own
peak read 1,688 MiB, but that left out the weights, which were already in the node's page cache and
charged elsewhere. Started again with that file's cache dropped, the pod was charged 1,229 MiB for
them. Together that is about 2.83 GiB, against 2.52 for the current model.

| Rule | |
|---|---|
| 1. Better at something | **Yes**, at all three |
| 2. Worse at nothing | **Not to the letter**: none of the three is worse, but 3 and 2 answers hold a number no passage has, against 0. Read by hand, none states a false fact: a count ("two regions", "the later of these two") and an "e.g., 3 months" inside a refusal |
| 3. It fits | **Yes**, by about 20 MiB |
| 4. Not much slower | **No**: 1.62 and 1.68 times |

**So the default stays, for now.** The rule was fixed first and says no, and a user would wait 11 s
instead of 7. But what fails is mostly the length of the answers, not the model, and what it gains
is large. The next thing to measure, under the same rule, is this model told to answer in one short
sentence, from the 3 passages `local` ships with. Not covered here: those 3 passages, the research
agent, and any other quantization.

## Limitations

- **Lexical scoring can't read negation or synonyms.** It agreed with the hand review on 99/102,
  and the three misses were all of this kind. A stronger LLM judge would close the gap; it needs a
  provider key.
- **Temperature 0 is not deterministic here.** Two identical runs differed on 5 of 102 questions
  (69 and 74 correct): the model server batches its two slots together, and batched arithmetic
  isn't bit-identical. A difference between configurations has to clear those 5 to mean anything.
- **The corpus is mine.** 13 short documents written for these evals, with the tables that make
  identifiers hard. A real document set would score differently.
