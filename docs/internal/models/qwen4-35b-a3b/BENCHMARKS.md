# Qwen4 35B-A3B benchmarks

As of December 6, 2026 (Gufo columns; llama.cpp as of December 4).

`gufo bench -p 2048 -n 128 -r 2` (release build) against `llama-bench -fa 1`
at llama.cpp `59b71652`, ROCm 10.1, Strix Halo 128 GB.

| Depth | Gufo pp | llama.cpp pp | Gufo tg | llama.cpp tg |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 3633 | 1282 | 60.0 | 42.5 |
| 8,192 | 3501 | 1119 | 57.4 | 40.0 |
| 32,768 | 3296 | 752 | 57.2 | 35.4 |

MTP decodes 74–77 tok/s at depth 0 on the same bench text (47 of 93 drafts
accepted). An AR decode step reads about 3.0 GB of weights (about 170 GB/s at
58 tok/s).

MTP over the same bench text (`-p 2048 -n 128 -r 3`): the model file's own
Q5_K MTP block (re-encoded as Q8_0 at upload) 82.1 tok/s with 56 of 100
drafts accepted; the separate Q8_0 sidecar 75.9 tok/s, 47 of 93.

On December 6, 2026 (release build of this round against main 616aafff9 on
the same host): AR tg128 59.05 → 60.01 (depth 0), 56.53 → 57.39 (8,192),
56.25 → 57.15 (32,768); pp2048 3617 → 3633. The built-in MTP block on the
bench text: 82.9 → 86.7 tok/s (56 of 100 → 60 of 103 drafts accepted; the
Q6_K experts change the text). Served greedy MTP over the 11 prompts of
`docs/internal/models/qwen3.8-27b/artifacts/speculative-corpus.json`
(256 tokens, one session): geometric mean 93.7 → 94.5 tok/s.
