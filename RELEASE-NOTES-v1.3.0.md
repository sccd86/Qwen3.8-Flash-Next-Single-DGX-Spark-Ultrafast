# v1.3.0

Validated on one DGX Spark between 2026-11-29 and 2026-11-30. This release follows up on reports from the NVIDIA forum thread and issues #18 and #19. It raises the default image cap to 4 MP, adds optional server-side sampling defaults, stops the repetition guard from cutting long copied text, and fixes a startup hang after an interrupted first kernel build. The engine image is now `hibana-flashnext-vision:d474b74d-v12`.

Upgrade with `git pull && docker compose up -d --build --wait`.

## What changed

- **Configurable image cap, 4 MP by default.** Patch 0002 no longer hard-codes 1,048,576 pixels. `VISION_MAX_PIXELS` sets the cap (default 4,194,304) and sizes the vision workspace to match (3 GiB at 4 MP). The image cache key includes the cap, so images processed under different caps are never mixed. Set `VISION_MAX_PIXELS=1048576` for the v1.2.0 behavior and a 1 GiB workspace. Requested by PTom08 on the forum.
- **Optional sampling defaults.** Patch 0007 adds `DEFAULT_TEMPERATURE` and `DEFAULT_TOP_P` for the OpenAI and Anthropic endpoints. They apply only when a request omits the field. Explicit request values still win, including temperature 0. Leaving both unset keeps temperature 1.0 and top-p 0.95, exactly as before. Requested by jomark on the forum.
- **Repetition guard no longer cuts copied text (#18).** Patch 0008 changes the visible-text defaults: a 64-token long-pattern width, seven short-pattern occurrences, and a 256-token short-pattern window. Lists of links that share a URL prefix and repeated file paths now finish. The guard also leaves speculative rounds that contain tool arguments intact, so it can never stop inside a tool call. Compose now forwards every `HIBANA_TG_*` setting and an explicit `HIBANA_THINK_GUARD=0`. Reported by sean-mcl.
- **Stale kernel lock recovery (#19).** Patch 0009 logs each PyTorch extension name before loading or compiling it. If a first compile was interrupted, the next start checks the old lock with a Linux file lease and removes it only when no process holds it. A lock held by a live build is left alone. Compiled files in the kernel cache stay in place. Reported by sean-mcl.

## Measured results

All numbers are from one DGX Spark. Full tables, kill rules and per-trial receipts are in [bench/forum-followups-20261129/STATUS.md](bench/forum-followups-20261129/STATUS.md).

### Image cap

40 held-out CORD v2 receipts (CC BY 4.0) and ten A4 pages rendered at 200 DPI with 6 to 8 pt text, temperature 0, three passes per cap. Scores were identical on every pass.

| Metric | 1 MP | 4 MP |
|---|---:|---:|
| Labeled receipt fields | 63/76 | 64/76 |
| A4 fields | 48/50 | 50/50 |
| Median A4 prefill | 0.42 s | 1.23 s |
| Slowest A4 request | 1.53 s | 3.81 s |
| 512-token English decode | 100.34 tok/s | 98.92 tok/s |
| KV pages planned at startup | 1,525,409 | 1,456,230 |

The accuracy gain is small on this set and came entirely from the 20 receipts larger than 1 MP. The smaller receipts scored the same at both caps. Decode speed is within run spread. The larger workspace leaves about 4.5% fewer KV pages. Choose 1 MP if you send mostly small images and want the larger pool.

### Repetition guard

| Test | v1.2.0 guard | v1.3.0 guard |
|---|---|---|
| 90,379-character tool result, 30 links with a shared document ID (10 seeds) | cut 10/10, completed 0/10 | cut 0/10, completed 10/10 |
| Six-line copy of a 124-character path (10 repeats) | cut 10/10, completed 0/10 | cut 0/10, completed 10/10 |
| Median fast-profile decode | 94.40 tok/s | 94.16 tok/s (-0.25%, within spread) |

In token replay, real loops still stop: a three-token cycle at token 72 and a 30-token cycle at token 192. Both tool-call frames stayed intact.

### Sampling defaults

22 of 22 precedence cases matched on both endpoints, with the defaults unset and set to 0.37 and 0.73. The no-temperature agent request that crashed v1.1.0 completed, with its retry, under host-side acceptance.

### Kernel lock

A first compile killed with SIGKILL left its lock behind. The next start logged `hibana_hyper_mix_v2_f5a859730c85a850`, removed the abandoned lock, rebuilt the library, and answered a text request. A second container checking the lock while the compiler was still running left it in place.

### Throughput profile (no change)

PTom08 reported lower hard-mode scores and Slovak decode on v1.2.0 than on v1.0.0 with `PROFILE=throughput PARALLEL=8 DRAFT_VOCAB=0`. Three matched runs per release, using stock release images, tool-eval-bench v3.1 with thinking off and seed 42, and ten Slovak prompts, did not reproduce it.

| Metric | v1.0.0 | v1.2.0 |
|---|---:|---:|
| Full suite | 85 | 87 |
| Hard mode | 79 | 81 |
| English decode | 93.91 tok/s | 95.03 tok/s |
| Slovak decode | 64.27 tok/s | 64.99 tok/s |

Each release scored the same on all three runs.

### Final image

`tools/check.py` passed on the v12 image with the default fast profile and vision enabled, along with separate text, image and tool-call requests.

## Known caveats

- 4 MP images prefill about three times longer than 1 MP on dense pages and reserve 2 GiB more workspace.
- The image test set is small (40 receipts, ten pages). PTom08's own scanned documents showed a larger gain (46% to 57% of fields).
- The kernel lock recovery was tested with one interrupted compile and one live-lock check.
- The throughput comparison ran on one Spark. It does not explain the gap PTom08 measured, which may come from their local 4 MP change or a different setup.
