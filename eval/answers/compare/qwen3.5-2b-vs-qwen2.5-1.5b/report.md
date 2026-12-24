| | local #1 | local #2 | candidate #1 | candidate #2 |
|---|---|---|---|---|
| Correct (all gold facts) | 71/102 | 71/102 | 86/102 | 85/102 |
| … paraphrases (semantic) | 47/55 | 47/55 | 48/55 | 49/55 |
| … naming an identifier (lexical) | 17/29 | 18/29 | 25/29 | 23/29 |
| … bare identifiers (terse) | 7/18 | 6/18 | 13/18 | 13/18 |
| Evidence among the passages given | 102/102 | 102/102 | 102/102 | 102/102 |
| Cites a passage | 3/102 | 3/102 | 90/102 | 92/102 |
| Cites one holding the evidence | 3/102 | 3/102 | 88/102 | 91/102 |
| Declines unanswerable questions | 8/14 | 8/14 | 14/14 | 14/14 |
| Declines an answerable one | 0/102 | 0/102 | 7/102 | 4/102 |
| Number or identifier found in no passage | 0/116 | 0/116 | 3/116 | 2/116 |
| Latency p50 / p95 | 7.14 s / 12.84 s | 6.78 s / 12.63 s | 11.54 s / 27.53 s | 11.38 s / 28.51 s |
| Tokens p50, prompt / completion | 677 / 18 | 677 / 18 | 717 / 51 | 717 / 53 |
| Cost of the run, gateway pricing | $0.0000 | $0.0000 | $0.0000 | $0.0000 |
| Answered by | local-qwen 116 | local-qwen 116 | local-candidate 116 | local-candidate 116 |
| Fell back to another deployment | 0 | 0 | 0 | 0 |
| Errors / 503s waited out | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 0 |
| Asked with the host over 35% busy | 0 | 0 | 0 | 0 |

| Question by question | Correct | Cites a passage | Declines unanswerable |
|---|---|---|---|
| local #1 and local #2 (run-to-run noise) | 4 changed | 0 changed | 0 changed |
| candidate #1 and candidate #2 (run-to-run noise) | 7 changed | 6 changed | 0 changed |
| candidate vs local | +23 / −8, p = 0.011; +20 / −6, p = 0.009: **beyond noise** | +88 / −1, p < 0.001; +90 / −1, p < 0.001: **beyond noise** | +6 / −0, p = 0.031; +6 / −0, p = 0.031: **beyond noise** |
