| | local #1 | local #2 | mock #1 | mock #2 |
|---|---|---|---|---|
| Correct (all gold facts) | 70/102 | 73/102 | 0/102 | 0/102 |
| … paraphrases (semantic) | 46/55 | 49/55 | 0/55 | 0/55 |
| … naming an identifier (lexical) | 17/29 | 18/29 | 0/29 | 0/29 |
| … bare identifiers (terse) | 7/18 | 6/18 | 0/18 | 0/18 |
| Evidence among the passages given | 102/102 | 102/102 | 102/102 | 102/102 |
| Cites a passage | 3/102 | 3/102 | 0/102 | 0/102 |
| Cites one holding the evidence | 3/102 | 3/102 | 0/102 | 0/102 |
| Declines unanswerable questions | 8/14 | 8/14 | 0/14 | 0/14 |
| Declines an answerable one | 0/102 | 0/102 | 0/102 | 0/102 |
| Number or identifier found in no passage | 0/116 | 0/116 | 0/116 | 0/116 |
| Latency p50 / p95 | 8.73 s / 19.13 s | 7.96 s / 15.55 s | 0.09 s / 0.09 s | 0.09 s / 0.09 s |
| Tokens p50, prompt / completion | 677 / 18 | 677 / 18 | 461 / 11 | 461 / 11 |
| Cost of the run, gateway pricing | $0.0000 | $0.0000 | $0.0626 | $0.0626 |
| Answered by | local-qwen 116 | local-qwen 116 | mock-primary 116 | mock-primary 116 |
| Fell back to another deployment | 0 | 0 | 0 | 0 |
| Errors / 503s waited out | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Asked with the host over 35% busy | 71 | 11 | 0 | 0 |

| Question by question | Correct | Cites a passage | Declines unanswerable |
|---|---|---|---|
| local #1 and local #2 (run-to-run noise) | 5 changed | 0 changed | 0 changed |
| mock #1 and mock #2 (run-to-run noise) | 0 changed | 0 changed | 0 changed |
| mock vs local | +0 / −70, p < 0.001; +0 / −73, p < 0.001: **beyond noise** | +0 / −3, p = 0.250; +0 / −3, p = 0.250: within noise | +0 / −8, p = 0.008; +0 / −8, p = 0.008: **beyond noise** |
