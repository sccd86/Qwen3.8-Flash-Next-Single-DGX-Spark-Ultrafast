# v1.4.0

Validated on one DGX Spark on 2026-11-30. This release makes the default profile faster at temperature 0 without changing its quality on our tests. Prose at temperature 0 rose from 121.5 to 144.1 tok/s and four requests at once from 273.5 to 337.4 tok/s total, measured against v1.3.0 in the same session. It also adds per-request JSON logging (patch 0010, #22). The engine image is now `hibana-flashnext-vision:d474b74d-v20`.

Upgrade with `git pull && docker compose up -d --build --wait`.

## What changed

- **Side-stream overlap inside CUDA graphs.** Three new patches run independent work at the same time in the captured decode graphs:
  - Patch 0012: the shared expert, next to routing and the routed experts.
  - Patch 0014: the attention QKV projection, next to the sparse indexer.
  - Patch 0016: the GDN `in_z` and `in_ba` projections, next to the verify convolution, in all 36 GDN layers. It also gives each CUDA stream its own split-K workspace for the 3-bit matrix multiply, so the overlapped calls can't collide.

  Outputs are bit-identical with and without these patches.
- **Faster sparse scorer (patch 0013).** Backport of upstream Hibana `75fba22b`. It spells out the FP32 multiply-add order in the QSA page scorer. Results are bit-identical, and it runs faster on Triton 3.7 and 3.8.
- **Gated sampled acceptance (patch 0011).** Backport of upstream Hibana `fa32d14c`. At temperature 1.0, near-miss acceptance now applies only to drafts in the model's top 3 within 2.0 nats of its best token. Other drafts get the exact test. `accept_soft` stays 0.35. The new `ACCEPT_SOFT_GATE` setting sets `K:M`, or `off` to remove the gate. `TUNING=v1.1-exact` sets it to `off`.
- **Rounding-rejection fix (patch 0015).** Backport of upstream Hibana `432311a3`. Sometimes the model and the draft both put all their probability on one token, and rounding still rejects the draft. The correction token is then drawn from the model's own distribution instead of an empty residual. This affects sampled requests only.
- **Draft step cost 0.045 (was 0.055).** With faster rounds, the adaptive drafter goes a little deeper per round. This is a tuning change, not a lossless one. Under the routing budget, the verify depth changes which experts are used, so default-mode outputs differ from v1.3.0 at the token level.
- **Request logging (patch 0010, #22).** Startup logs are unbuffered. Each HTTP request writes one JSON line to stdout, with timing, token counts and speculative acceptance. Set `LOG_REQUESTS=0` to turn request logs off. Use `LOG_IGNORE` to skip more paths. Contributed by ripa79.

## Measured results

All numbers are from one DGX Spark. Full tables, raw files and scripts are in [bench/quality-20261130/QUALITY.md](bench/quality-20261130/QUALITY.md). The tuning log is in [bench/speed-20261130/STATUS.md](bench/speed-20261130/STATUS.md).

### Speed

`bench/bench.py`, thinking on, 512 output tokens (1,024 for sampled rows). v1.3.0 and v1.4.0 alternated in one session, with a fresh start before each of four rounds. Values are medians of 6 runs (10 for single sampled rows).

| Workload | v1.3.0 | v1.4.0 | Change |
|---|---:|---:|---:|
| Prose, temperature 0 | 121.5 | **144.1** | +18.7% |
| Code, temperature 0 | 163.9 | 164.2 | +0.1% |
| Prose about an image, temperature 0 | 114.6 | 118.4 | +3.3% |
| 4 requests, temperature 0, total | 273.5 | **337.4** | +23.4% |
| Prose, temperature 1.0 | 110.1 | 109.0 | -1.0% |
| Code, temperature 1.0 | 125.6 | 123.4 | -1.7% |
| Prose about an image, temperature 1.0 | 92.7 | 93.7 | +1.1% |
| 4 requests, temperature 1.0, total | 223.1 | 208.9 | -6.3% |

Prose and 4 requests at temperature 0 gained more than the run-to-run spread. The other rows are within spread. The 4-request temperature 0 runs were noisy (283.9 to 440.7).

`PROFILE=throughput PARALLEL=8 DRAFT_VOCAB=0` used 3 rounds of 8 mixed requests (prose, code, an image and a tool call). It ran at 297.7 tok/s total against 275.8, with no request or log errors. `tools/check.py` passed on both releases.

### Quality

Same session, same Spark.

| Test | v1.3.0 | v1.4.0 |
|---|---|---|
| tool-eval-bench v3.1, hard mode on, thinking off, seed 42 | 86 (178/208) | 86 (179/208) |
| Hard mode | 55/70 | 55/70 |
| Median tool-eval turn | 710.8 ms | 651.8 ms |
| 60-step chained calculation, correct of 5 | 5 | 5 |
| 300-item list, runs that looped (of 5) | 1, reasoning only | 2, reasoning only |

The list and chain tests were sent like an agent client: no temperature field (so 1.0), thinking on, effort medium, 16,384 tokens maximum. Neither release looped in the visible answer.

### Lossless check

The test used `TUNING=v1.1-exact` at temperature 0 with 5 prompts (2 prose, 2 code, 1 tool call):

| Comparison | Identical prompts |
|---|---|
| v1.3.0 against itself (determinism control) | 5 of 5 |
| v1.4.0 at the v1.3.0 step cost (0.055) | 5 of 5 |
| v1.4.0 at 0.045 | 1 of 5, from the step cost alone |

### Rejected: `accept_soft` 2.0

With the gate at 3:2.0, `accept_soft` 2.0 raised sampled prose to about 140 tok/s in quick checks. But the 300-item list looped in 4 of 5 runs, 2 of them in the visible answer, running to the 16,384-token limit. This matches the loops reported in #24. v1.4.0 keeps 0.35.

## Known caveats

- The v1.3.0 column did not reproduce the published v1.1.0 numbers (132.4 prose, 296.3 for 4 requests) in this session. The README now uses the same-session numbers for both releases.
- Sampled single-request speed is unchanged, and 4 sampled requests measured 6% lower (within spread).
- One sampled 100K-token run decoded at 93.0 tok/s, against 101.0 published for v1.2.0. It was one run and was not repeated in the A/B.
- The 300-item list looped in reasoning 2 of 5 times against 1 of 5. With 5 runs each, that is within chance, but it is the direction to watch.
- All tests ran on one Spark.
