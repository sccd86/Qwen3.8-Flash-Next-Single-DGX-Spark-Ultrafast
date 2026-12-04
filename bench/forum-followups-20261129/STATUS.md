# NVIDIA forum follow-ups

**2026-11-30, 03:12 AM Eastern.** All five decisions are recorded. The final image passed the official check and all three smoke requests. Stock v7 is serving again and the gateway returned text. [Final image checks](receipts/final-smoke-d474b74d-v12/) · [Stock gateway check](receipts/final-gateway.json) · [Draft PR #20](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/pull/20)

[Forum thread, page 2, post #39](https://forums.developer.nvidia.com/t/qwen3-8-flash-next-at-101-tok-s-on-one-dgx-spark-with-image-input-hibana-fast-docker-compose/389731?page=2) · [Trial ledger](ledger.tsv) · [Receipts](receipts/)

## When to stop a trial

| Task | Kill rule |
|---|---|
| Vision cap | Stop the container below 12 GiB available memory. Keep the 1 MP default if any request fails, any page takes 10 seconds or more, or the accuracy gain fails to exceed repeat spread. Record the text decode control at both caps. |
| Throughput | After the three matched v1.0.0 and v1.2.0 runs, stop if the hard-mode gap is under four points and the Slovak gap is under 3%. Otherwise bisect by release and single change. Drop a fix that moves fast-profile speed by more than 2%. |
| Sampling defaults | Drop a change that alters omitted/unset behavior or explicit sampling values, or that crashes on the no-temperature retry. |
| Repetition guard | Drop defaults that cut either copy workload, miss the real three-token or 30-token loops, stop inside a tool call, or move fast-profile speed by more than 1%. |
| Kernel locks | Stop if lock ownership cannot be proved safely. Keep the change only if an interrupted first compile recovers on restart, logs the extension and preserves live locks. Test with a separate cache under the lab folder. |

The 20-hour window for this forum study starts at 10:49 PM Eastern on 2026-11-29. Every Spark trial stops below 12 GiB available memory. Restore stock v7 and verify a gateway text reply after each lab run.

## Vision resolution

PTom08 reported 46% versus 57% field accuracy at 1 MP and 4 MP on their own scanned documents. The local comparison uses one image build at both settings, 40 held-out CORD v2 receipts, and ten rendered A4 pages at 200 DPI with 6–8 pt text. Each setting gets three temperature-zero passes. Raw receipt images, annotations, and model transcriptions stay on Spark.

The NAVER CLOVA [CORD v2 test split](https://huggingface.co/datasets/naver-clova-ix/cord-v2/tree/7f0115a4b758a71d6473b8d085751692da2fef98/data) uses [CC BY 4.0](https://huggingface.co/datasets/naver-clova-ix/cord-v2/blob/7f0115a4b758a71d6473b8d085751692da2fef98/README.md). The pinned test parquet downloaded with SHA-256 `51c65f1788faff392abe2a0b55b023eb23e9be551c509138eaa3a832514224e7`.

The frozen sample uses 20 receipts above 1 MiPx and 20 at or below it. The selection uses a fixed seed and scalar ground truth for total, subtotal and tax. Repeated amount values in the annotations have no single exact-match answer. The [input IDs and hashes](receipts/ocr-input-identities.json) identify both corpora without distributing images or annotations.

Compare exact field match, per-page prefill, available system memory, and 512-token text decode. Change the default only if the accuracy gain exceeds the repeat spread, all pages stay under ten seconds, and every run completes above the 12 GiB memory floor.

| Setting | Metric | Result | Spread | Decision |
|---|---|---|---|---|
| 1 MP, 1 GiB workspace | Labeled receipt fields, A4 fields | 63/76, 48/50 | Same on all three repeats | Keep as an option |
| 4 MP, 3 GiB workspace | Labeled receipt fields, A4 fields | 64/76, 50/50 | Same on all three repeats | Use as the draft default |
| 1 MP / 4 MP | Median engine prefill, receipts | 0.437 / 0.468 s | Repeat medians 0.436–0.440 / 0.466–0.468 s | 4 MP takes longer |
| 1 MP / 4 MP | Median engine prefill, A4 | 0.421 / 1.226 s | Repeat medians 0.418–0.421 / 1.223–1.427 s | Slowest page request 1.53 / 3.81 s, both under 10 s |
| 1 MP / 4 MP | Peak CUDA allocated and reserved | 94.57 / 93.07 GiB allocated, 95.52 / 94.63 GiB reserved | Cumulative server peaks | No allocation failures |
| 1 MP / 4 MP | Lowest host memory available | 14.84 / 14.79 GiB | Sampled through each run | Both above the 12 GiB floor |
| 1 MP / 4 MP | 512-token English decode median | 100.34 / 98.92 tok/s | 96.19–100.51 / 95.58–99.95 tok/s | Difference within repeat spread |

The receipts report engine-prefill time and client time to first token separately. Client timing includes image processing. Exact field scoring strips surrounding whitespace and normalizes Unicode to NFC. The receipt accuracy denominator counts only labeled fields. The runs kept all other settings fixed. [1 MP per-request results](receipts/vision-1mp/requests.jsonl) · [4 MP per-request results](receipts/vision-4mp/requests.jsonl)

The extra labeled receipt field came from the 20 images above 1 MiPx. The 20 smaller images scored 28/38 at both caps. Startup planned 1,456,230 KV pages and 119 recurrent state slots at 4 MP, down from 1,525,409 and 125 at 1 MP. The larger workspace trades pool capacity for image detail. [Pool receipts](receipts/vision-pools.json)

The first restore attempt used Compose start and hit a stale Docker network. The existing gateway launcher restored the same v7 service and [returned text](receipts/vision-1mp/restoration.json). Subsequent trials restore through the gateway launcher.

## Throughput regression

Compare the v1.0.0 and v1.2.0 releases at `PROFILE=throughput PARALLEL=8 DRAFT_VOCAB=0`. Use the full and hard-mode tool-eval-bench v3.1 suites with thinking off, seed 42, and three trials. Compare temperature-zero 512-token English and ten Slovak decode prompts, with three repeats per prompt. Use matched settings to isolate any reproduced regression.

The release images were built from the exact tags and carry separate lab tags. Both have the original 1 MP image cap. The server uses batch eight. The evaluator uses its default single scenario at a time, with `--hardmode` for the full 104-scenario suite and `--hardmode-only` for the 35-scenario hard score. PTom08 used a local 4 MP patch on both releases and one Slovak decode prompt. The comparison here uses ten Slovak prompts. [v1.0.0 build](receipts/build-forum-v1.0.0.json) · [v1.2.0 build](receipts/build-forum-v1.2.0.json) · [PTom08's setup](https://forums.developer.nvidia.com/t/qwen3-8-flash-next-at-101-tok-s-on-one-dgx-spark-with-image-input-hibana-fast-docker-compose/389731?page=2)

| Matched pair | Full score, v1.0.0 / v1.2.0 | Hard score | English tok/s | Slovak tok/s | Receipts |
|---|---|---|---|---|---|
| 1 | 85 / 87 | 79 / 81 | 93.95 / 94.63 | 64.25 / 64.56 | [v1.0.0](receipts/throughput-v1.0.0-1/) · [v1.2.0](receipts/throughput-v1.2.0-1/) |
| 2 | 85 / 87 | 79 / 81 | 93.91 / 95.07 | 64.32 / 65.00 | [v1.0.0](receipts/throughput-v1.0.0-2/) · [v1.2.0](receipts/throughput-v1.2.0-2/) |
| 3 | 85 / 87 | 79 / 81 | 93.85 / 95.03 | 64.27 / 64.99 | [v1.0.0](receipts/throughput-v1.0.0-3/) · [v1.2.0](receipts/throughput-v1.2.0-3/) |

| Setting | Metric | Result | Spread | Decision |
|---|---|---|---|---|
| v1.0.0 / v1.2.0 | Full-suite score | 85 / 87 | Each release scored the same in all three repeats | +2 points on v1.2.0 |
| v1.0.0 / v1.2.0 | Hard-mode score | 79 / 81 | Each release scored the same in all three repeats | The two-point gap is below four points |
| v1.0.0 / v1.2.0 | Median English decode | 93.91 / 95.03 tok/s | 93.85–93.95 / 94.63–95.07 tok/s | +1.19% on v1.2.0 |
| v1.0.0 / v1.2.0 | Median Slovak decode | 64.27 / 64.99 tok/s | 64.25–64.32 / 64.56–65.00 tok/s | The 1.12% gap is below 3% |
| Both releases | Throughput regression | Not reproduced | Six valid repeats on one Spark | Stop at the planned gate |

All 12 raw reports used the same benchmark build and the same ordered scenarios and configuration fingerprint within each suite. Both suites flagged the safety gate in each of the six release runs. Raw reports remain on Spark under the trial directories. The decision receipt records their hashes and matched settings. `python3 bench/forum-followups-20261129/summarize_trials.py throughput` recomputes the release medians, spread, and regression gate from the compact receipts. [Decision and raw-report audit](receipts/throughput-decision.json) · [Receipt checker](summarize_trials.py)

## Server temperature default

Add `DEFAULT_TEMPERATURE` and `DEFAULT_TOP_P` for omitted fields on the OpenAI and Anthropic endpoints. Preserve the existing temperature of 1.0 and top-p behavior when unset. Check explicit overrides, including temperature zero, and retry the no-temperature request that crashed v1.1.0.

The live test uses the 98,304-token draft shortlist and forces host-side acceptance. It sends the no-temperature agent request first after startup, repeats it, and checks that both requests complete speculative rounds. [v1.1.1 release notes](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/releases/tag/v1.1.1)

The CPU validation passed 4 startup setting cases, 4 invalid-input cases, and 7 request precedence cases. The live suite includes requests that supply just one sampling field on each API. [CPU validation](receipts/sampling-cpu-preflight.json)

| Setting | Metric | Result | Spread | Decision |
|---|---|---|---|---|
| Defaults unset, temperature and top-p both omitted | Effective temperature and top-p | 1.0 and 0.95 on both endpoints | Identical across the two endpoints | Keep existing defaults |
| Defaults set to 0.37 and 0.73, both request fields omitted | Effective temperature and top-p | 0.37 and 0.73 on both endpoints | Identical across the two endpoints | Keep the optional overrides |
| Explicit, single-field, and nested sampling settings | Precedence and HTTP status | All 22 cases across the unset and configured trials matched expected values and returned HTTP 200 | 11/11 in each trial | Keep explicit fields ahead of defaults |
| Host acceptance with no temperature on first request and retry | Speculative rounds and HTTP status | 30 and 31 rounds unset, 27 and 24 configured. All returned HTTP 200 | 24–31 rounds | Retry gate passed |

Both v12 runs stayed above the 12 GiB floor and restored stock v7 with a gateway text reply. [Unset trial](receipts/sampling-unset/) · [Configured trial](receipts/sampling-configured/)

## Repetition guard

Reproduce the long tool-result link and six-line path cases before changing the visible-text thresholds. Compare with the initial 8/12/0.30 settings, separate natural stops from guard stops, and screen for actual repeat cycles and tool-call completion. [Issue #18](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/18)

The candidate guard stopped a three-token cycle at 72 tokens and a 30-token cycle at 160 tokens. It left tool calls unchanged in replay, including when the first token came from prefill. These are direct token-replay results. [Guard replay](receipts/guard-token-replay.json)

With the deployed tokenizer, the old long-pattern count stopped a perfect six-line path copy at token 125 of 300. The 8/12/0.30 candidate moved the cut to token 261, where the short-pattern count of six fired. Raising the short count to seven let the plain copy finish, but the periodic rule still stopped a prefaced copy at token 305 of 306. [Threshold diagnosis](receipts/guard-copy-threshold-diagnosis.json)

The v11 candidate requires seven short-pattern occurrences or seven periodic copies in visible prose. It preserved all 30 links with different document IDs and all six path lines with and without a preface at batches of 1, 2, 4, and 8 tokens. It still stopped the three-token and 30-token loops at 72 and 192 tokens and preserved both tool-call replays. [Deployed-tokenizer replay](receipts/guard-copied-output-replay.json)

With the same document ID in every URL, the original guard stopped at token 129 of 1,512 and v11 stopped at 577. v12 uses a 64-token long-pattern width and a 256-token short-pattern window for visible text. It preserved the complete shared-ID slide list and the six-line path, kept both short-loop stops, and still stopped a loop that copied the exact same link at token 345. The live test uses shared-ID slides and a temperature-zero path request. [Shared-document replay](receipts/guard-shared-document-replay.json) · [Issue #18 example](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/18)

`python3 bench/forum-followups-20261129/summarize_trials.py guard` checks both live receipt sets and reports cuts, complete replies, and the median fast-profile speed gap. [Receipt checker](summarize_trials.py)

| Setting | Metric | Result | Spread | Decision |
|---|---|---|---|---|
| v8 and v12, shared-ID slides in a single user message | Guard stops and complete 30-link replies | v8 stopped 9/10 and completed 0/10. v12 stopped 0/10 and completed 9/10 | On seed 43 both builds reached the 2,300-token output cap with the same reply hash, zero links and no guard event | The guard stopped cutting slide copies. The subsequent tool-message test checks end-to-end completion |
| v8 and v12, exact 124-character path | Guard stops and complete six-line replies | v8 stopped 10/10 and completed 0/10. v12 stopped 0/10 and completed 10/10 | Identical counts across all ten repeats on each build | Path gate passed |
| v8 and v12, fast profile with 512-token decode | Median text decode | 94.48 and 94.13 tok/s respectively, a 0.36% decrease | 92.35–94.56 and 91.99–94.26 tok/s | Within the 1% limit and the observed ranges overlapped |

The live trials stayed above 12 GiB available memory and restored v7 with a gateway text reply. [Baseline trial](receipts/copy-guard-baseline/) · [Candidate trial](receipts/copy-guard-candidate/)

The tool-message confirmation sends the same synthetic manual as an OpenAI tool result with a matching function call in history. It retains seeds 42–51 and raises the slide output budget from 2,300 to 4,096 tokens on both builds. The temperature-zero six-line path and the 11 fast-profile decode controls retain their original settings. Guard stops, partial links, length-limited replies and full copies are reported separately. The same zero-cut and 1% gates apply. [Trial harness](copy_guard_trial.py) · [Receipt checker](summarize_trials.py)

| Setting | Metric | Result | Spread | Decision |
|---|---|---|---|---|
| v8 and v12, 90,379-character tool result with 30 shared-ID links | Cuts and full replies | v8 cut 10/10 and completed 0/10. v12 cut 0/10 and completed 10/10 | Each build had the same outcome across all ten seeds | Slide gate passed |
| v8 and v12, exact 124-character path | Cuts and full replies | v8 cut 10/10 and completed 0/10. v12 cut 0/10 and completed 10/10 | Each build had the same outcome across all ten repeats | Path gate passed |
| v8 and v12, fast profile with 512-token decode | Median text decode | 94.40 and 94.16 tok/s respectively, a 0.25% decrease | 90.34–94.54 and 87.88–94.31 tok/s | Within the 1% limit and the observed ranges overlapped |
| v12, deployed-tokenizer replay | Loop stop points and unchanged tool frames | Three-token and 30-token loops stopped at token 72 and 192. Both tool frames stayed intact | The loop and tool-frame checks used eight-token rounds. Copy checks used one, two, four, and eight tokens per round | Keep the guard defaults and tool-call protection |

Both tool-message trials restored stock v7 through the gateway and recorded a text reply. [Baseline](receipts/copy-guard-tool-baseline/) · [Candidate](receipts/copy-guard-tool-candidate/) · [Comparison](receipts/guard-tool-summary.json) · [Token replay](receipts/guard-shared-document-replay.json)

### Draft reply for issue #18

I reproduced the link cuts with a roughly 90,000-character manual and 30 links that share a document ID. With the manual in one user message, the update removed all nine observed guard stops. One seed reached the 2,300-token test cap on both builds without copying a link. With the manual in a tool result and a 4,096-token cap, the update completed all ten slide replies and all ten six-line path replies without cuts. In token replay it left both tool-call frames intact and still stopped the short and long repeat cycles. Median fast decode moved from 94.40 to 94.16 tok/s, within the run spread. Compose now forwards the guard settings, including an explicit `HIBANA_THINK_GUARD=0`. [Single-message comparison](#repetition-guard) · [Tool-message comparison](receipts/guard-tool-summary.json) · [Replay](receipts/guard-shared-document-replay.json)

## Stale kernel locks

Interrupt a real extension compile in a separate kernel cache, then repeat startup and record the log and recovered request. Verify that a competing live compile keeps its lock. [Issue #19](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/19)

Spark rejected a file lease with another process holding the test lock open and granted the lease after that process exited. This preflight used a separate test file. [Lease preflight](receipts/kernel-lease-preflight.json)

The v12 probe preserved the held lock, removed it after the holder closed it, and logged the extension name. It also preserved a nonempty file, a hard link, and a symbolic link. This fixture ran on the lab filesystem before the interrupted first compile and server restart. [Patched probe receipt](receipts/kernel-probe-fixture.json)

The first full trial finished compilation before the harness could interrupt it. Docker rejected the process query because the output omitted PID. The corrected query includes PID. A fresh-cache retry holds the observed compiler children in the isolated container while a separate container checks the live lock, then kills the isolated compile and restarts the server. The first attempt restored v7 and returned gateway text. [Harness diagnosis](receipts/kernel-lock/diagnosis.json) · [Restoration receipt](receipts/kernel-lock/restoration.json)

| Setting | Metric | Result | Spread | Decision |
|---|---|---|---|---|
| v12, isolated cold cache | Competing probe while the compiler holds its lock | The probe returned busy and preserved the same lock inode while `cc1plus` and `nvcc` were alive | One valid interruption trial, backed by the independent open-lock fixture | Preserve live locks |
| v12, SIGKILL during the first compile | Abandoned lock removal, library rebuild and text response | Exit 137 left the same inode. Restart logged `hibana_hyper_mix_v2_f5a859730c85a850`, removed the abandoned lock, rebuilt the shared library and returned HTTP 200 with text | One valid restart, with 15.26 GiB minimum available memory | Keep startup recovery and extension logging |
| Stock v7 restoration | Gateway smoke and memory floor | The original two Compose files restored `d474b74d-v7` and the gateway returned HTTP 200 with text | 15.00 GiB minimum available during restoration | Restoration verified |

The trial used a separate cache and stock v7 went back through the gateway launcher before the next trial. [Interrupted compile and restart](receipts/kernel-lock-2/kernel-lock.json) · [Stock restoration](receipts/kernel-lock-2/restoration.json)

### Draft reply for issue #19

I reproduced the stale lock by killing the first PyTorch extension compile on a Spark. The restart named the extension in its log, removed the abandoned lock, rebuilt the library, and answered a text request. A second container tried the same recovery while the first compiler was alive and the lock stayed in place. The fix and test receipts are in the draft PR. [Interrupted compile and restart](receipts/kernel-lock-2/kernel-lock.json)

## Final image and stock restoration

| Setting | Metric | Result | Spread | Decision |
|---|---|---|---|---|
| Uninstrumented v12, default fast profile with vision enabled | `tools/check.py` and separate text, image, and tool-call requests | Official check exited 0. All three independent requests passed | One smoke run, with 14.94 GiB minimum available | Final image passed |
| Stock v7, `compose.yaml` and `vision-enabled.yml` | Gateway text, lab unit state and GPU lock | Restore and independent recheck both returned HTTP 200 with text. Lab idle and GPU lock free | Independent recheck at 3:12 AM Eastern | Stock is serving |

The smoke receipt identifies the running image by digest and records the script and log hashes. The raw `tools/check.py` log is under the final smoke trial on Spark. [Smoke runner](final_smoke.py) · [Smoke receipt](receipts/final-smoke-d474b74d-v12/smoke.json) · [Restoration receipt](receipts/final-smoke-d474b74d-v12/restoration.json) · [Independent stock check](receipts/final-gateway.json)

## Draft forum reply

@PTom08 I tested the configurable cap on 40 CORD receipts and ten A4 pages rendered at 200 DPI. At 4 MP the model read 64 of 76 labeled receipt fields and 50 of 50 A4 fields, up from 63 and 48 at 1 MP. The field scores were identical across three repeats at each cap. Median A4 prefill rose from 0.42 to 1.23 seconds, the slowest request took 3.81 seconds, and the lowest available memory at 4 MP was 14.79 GiB. The draft uses 4 MP and a 3 GiB workspace, and includes the cap in the image cache key. Set `VISION_MAX_PIXELS=1048576` for the old cap. [Measurements](#vision-resolution)

On my Spark, the three exact v1.0.0 and v1.2.0 pairs scored 85 and 87 on the full suite, and 79 and 81 on hard mode. Median Slovak decode was 64.27 and 64.99 tok/s. I didn't reproduce the slowdown. I used the stock release images and ten Slovak prompts. Your runs used the local 4 MP vision change and one Slovak prompt. Both releases triggered the tool-eval safety checks here. [Throughput measurements](#throughput-regression)

@jomark The draft adds `DEFAULT_TEMPERATURE` and `DEFAULT_TOP_P`. If you set them, they apply when the corresponding field is omitted. Explicit client values still win, including temperature zero. Leaving the settings unset keeps temperature 1.0 and top-p 0.95. The OpenAI and Anthropic checks passed, including the no-temperature agent request and its retry. [Sampling checks](#server-temperature-default)

[Draft PR with measurements and settings](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/pull/20)

## Pending review

The forum reply, issue replies, and release publication await review. The lab files, model images, and shared kernel cache remain on Spark.
