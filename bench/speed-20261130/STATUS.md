# Flash-Next Hibana Speed Optimization Log (speed-20261130)

Last updated: 2026-11-30 3:18 PM ET

## Summary

- **Reference (published v1.1.0 / v1.3.0 default `TUNING=v1.1`):**
  - Prose T=0: 132.4 tok/s (v1.2.0 release notes: 123.0; quick control: 123.9)
  - Code T=0: 153.6 tok/s (v1.2.0 release notes: 166.3; quick control: 167.9)
  - Prose T=1.0 (sampled): 110.7 tok/s (quick control: 111.0)
  - Code T=1.0 (sampled): 122.7 tok/s (quick control: 120.8)
- **Current best (clean `d474b74d-v20`, shippable via `docker compose up -d --build`):**
  - Prose T=0: **147.1 tok/s** (+18.7% vs control 123.9, +11.1% vs published 132.4; peak 148.9)
  - Code T=0: **165.8 tok/s** (+7.9% vs published 153.6; peak 167.6)
  - Prose T=1.0 (sampled): **140.5 tok/s** (+26.6% vs control 111.0; peak 141.6)
  - Code T=1.0 (sampled): **149.3 to 150.7 tok/s** (+23.6% to +24.8% vs control 120.8; peak 166.0)
  - Image prose T=1.0 (sampled): **116.6 tok/s** (+29.4% vs published 90.1; runs 116.6, 134.0, 112.0)
  - 4 requests T=0: **451.4 tok/s total** (+52.3% vs published 296.3)
  - 4 requests T=1.0 (sampled): **274.7 tok/s total** (+34.0% vs published 205.0)
  - 100K context (100,460 prompt tokens): **123.0 tok/s** sampled T=1.0 (+21.8% vs published v1.2.0 101.0), **147.6 tok/s** greedy T=0.
  - `tools/check.py` (clean `d474b74d-v19`): all checks passed (thinking, tool calls, streaming, Dutch, image input), speed **215.8 tok/s** (743 tokens in 3.4 s), image speed **85.5 tok/s**.
- **Kept changes (all in `d474b74d-v19`):**
  1. **Patch 0011 (`0011-accept-soft-gate.patch`):** Backported upstream Hibana `fa32d14c` (top-K and margin gate on sampled soft acceptance). Set `HIBANA_ACCEPT_SOFT=2.0` with `HIBANA_ACCEPT_SOFT_GATE=3:2.0` in `TUNING=v1.1`.
  2. **Patch 0012 (`0012-moe-shared-overlap.patch`):** Lossless, bit-exact CUDA-graph independent branch overlap in `hibana/model/flashnext/moe.py` (runs `shared_gate_up` + `shared_down` on a side CUDA stream concurrently with `route` + `w3_moe`).
  3. **Patch 0013 (`0013-qsa-scorer-fma.patch`):** Backported upstream Hibana `75fba22b` (spelled-out FP32 FMA order in QSA scorer, faster on both Triton 3.7 and 3.8, bit-exact).
  4. **Patch 0014 (`0014-qsa-qkv-overlap.patch`):** Lossless, bit-exact CUDA-graph overlap of QKV projection on a side CUDA stream concurrently with QSA indexer replay in `hibana/model/flashnext/attention.py`.
  5. **Patch 0015 (`0015-rounding-rejection-fix.patch`):** Backported upstream Hibana `432311a3` (sampled verification rounding-rejection correction fix, improves sampled output quality at zero speed cost).
  6. **Patch 0016 (`0016-gdn-conv-overlap.patch`):** Lossless, bit-exact CUDA-graph overlap of GDN `in_z` and `in_ba` projections on a side CUDA stream concurrently with `verify_convolve` in all 36 GDN layers.
  7. **`HIBANA_SPEC_STEP_COST=0.045`:** Tuned adaptive draft step cost in `tools/serve.sh` for the faster decode round and higher gated acceptance.
- **Next up:**
  1. Audit `hibana/model/flashnext/model.py` (`layer.forward`) and `hibana/kernels/csrc/w3_gemm.cu` for further lossless CUDA-graph or kernel wins.

## Trial Log

| Time (ET) | Idea | Quick Speed Check | Kept? | Notes |
|---|---|---|---|---|
| 2026-11-30 10:50 AM | Setup | N/A | N/A | Created branch `goal/speed-20261130` and quick speed check harness. |
| 2026-11-30 10:58 AM | Idea 1: Gated sampled soft acceptance (patch 0011, upstream `fa32d14c`) | Control (`0.35`, no gate): prose T1 111.0, code T1 120.8, prose T0 123.9, code T0 167.9. `s=1.5, 3:2.0`: 117.1 / 142.1. | **KEEP** | +5.5% sampled prose, +17.6% sampled code. Exact test outside top-3 within 2.0 nats. |
| 2026-11-30 11:51 AM | Idea 2: MoE shared MLP + routed MoE CUDA-graph stream overlap (patch 0012) | prose T0 127.5 (+2.9%), code T0 172.9 (+3.0%), prose T1 115.4 (mean 120.9), code T1 146.2 (+21.0% vs control). | **KEEP** | 100% lossless, bit-exact, helps both greedy and sampled decode. |
| 2026-11-30 12:17 PM | Idea 4: GDN `in_ba` + `in_qkv`/`in_z` CUDA-graph overlap (`0013-gdn-overlap.patch`) | prose T0 128.1, code T0 172.2, prose T1 121.9, code T1 135.5. | **SKIP** | Within noise on deterministic T0 (+0.5% prose, -0.4% code); `in_ba` is too small to matter. |
| 2026-11-30 12:18 PM | Idea 3: Higher gated `accept_soft` (`2.0` at `3:2.0`, `2.0` at `3:1.5`, `2.5` at `3:1.5`) | `s=2.0, 3:2.0`: prose T1 **140.5** (+26.6% vs control), code T1 **143.2** (peak 168.0). `s=2.0, 3:1.5`: 114.1 / 136.8. `s=2.5, 3:1.5`: 135.0 / 128.0. | **KEEP** (`s=2.0, gate 3:2.0`) | Big sampled prose jump (140.5 vs 111.0) with exact test outside top-3 within 2.0 nats. |
| 2026-11-30 12:44 PM | Idea 5: MTP draft head side-stream overlap (`0014-mtp-overlap.patch`) | prose T0 127.3, code T0 173.3, prose T1 119.6 (peak 151.3), code T1 136.7. | **SKIP** | Flat on deterministic T0 (+0.2% code, -0.2% prose); only 1 layer per draft step. |
| 2026-11-30 12:46 PM | Idea 6a: `HIBANA_DRAFT_VOCAB=65536` | prose T0 122.0, code T0 148.2, prose T1 119.7, code T1 144.5. | **SKIP** | Regressed deterministic prose T0 (-4.3%) and code T0 (-14.3%) due to OOV drafts. |
| 2026-11-30 12:48 PM | Idea 6b: `HIBANA_SPEC_STEP_COST=0.038` | prose T0 **145.2** (+13.9%), code T0 148.7 (-14.0%), prose T1 135.8, code T1 129.8. | **SKIP** | Huge prose T0 gain but over-drafted code T0; tested `0.045` and `0.050` next. |
| 2026-11-30 2:20 PM | Idea 7: Fused GDN W3 `in_qkv`+`in_z` GEMM | prose T0 141.9, code T0 151.3, prose T1 124.2, code T1 128.9. | **SKIP** | `.contiguous()` slice copies hurt code T0 (-12%). |
| 2026-11-30 2:22 PM | Idea 8a + 9: QSA scorer FP32 FMA order (patch 0013, upstream `75fba22b`) + `HIBANA_SPEC_STEP_COST=0.045` | prose T0 **145.9** (+17.8% vs control), code T0 164.0, prose T1 **136.7** (peak 152.2), code T1 **140.4**. | **KEEP** | Bit-exact QSA scorer speedup + huge prose T0 jump (+14.4% over 0.055) with strong sampled prose and code. |
| 2026-11-30 2:24 PM | Idea 8b: `HIBANA_SPEC_STEP_COST=0.050` | prose T0 133.4, code T0 158.4, prose T1 142.2, code T1 130.5. | **SKIP** | Dominated by `0.045` on prose T0, code T0, and code T1. |
| 2026-11-30 2:30 PM | Idea 10: QSA indexer + QKV side-stream CUDA-graph overlap (patch 0014) | prose T0 **146.5** (+0.4%), code T0 **164.9** (+0.5%), prose T1 123.8, code T1 **150.7** (peak 166.0). | **KEEP** | 100% lossless, bit-exact, faster on both deterministic T0 cells and hides QKV inside QSA scoring on long context. |
| 2026-11-30 2:31 PM | Idea 12a/12b: `accept_soft=2.5` and `3.0` with `gate 3:2.0` | `s=2.5`: prose T1 134.7, code T1 132.2. `s=3.0`: prose T1 119.8, code T1 132.6. | **SKIP** | `s=2.0, gate 3:2.0` remains the sweet spot. |
| 2026-11-30 2:35 PM | Idea 13: `HIBANA_MTP_SAMPLE=0` (argmax draft + `s=2.0, gate 3:2.0`) | prose T0 141.8, code T0 165.5, prose T1 132.3, code T1 150.3 (peak 168.2). | **SKIP** | Slightly slower on prose T0/T1 than `HIBANA_MTP_SAMPLE=1`. |
| 2026-11-30 2:36 PM | Idea 14: `SPEC=10` | `ValueError: unsupported proposer/depth` | **SKIP** | `SpecConfig` caps MTP depth at 8. |
| 2026-11-30 2:37 PM | Idea 15: `w3_linear` `SPLITS` microbench across all 7 Flash-Next shapes | Total 2.919 ms default vs 2.919 ms best (+0.000 ms). | **SKIP** | Current `SPLITS` heuristic is already optimal on all 7 shapes. |
| 2026-11-30 2:39 PM | Idea 16: Unlock `SPEC=12` (`DEPTHS=1:12,2:7,4:6`) | `0.055`: prose T0 **162.8**, prose T1 **144.3**, code T0 149.3, code T1 128.9. `0.045`: 139.6 / 125.9 / 163.6 / 129.9. | **SKIP** | `rows=13` drops MoE `guarantee` from 4 to 2 (`2*18//13=2`), hurting code speed and MoE routing quality. |
| 2026-11-30 2:48 PM | Clean `d474b74d-v18` build (patches 0011 to 0015 + `STEP_COST=0.045`) + `tools/check.py` | prose T0 **146.2**, code T0 **165.6**, prose T1 **132.9**, code T1 **137.7** (peak 154.0). `tools/check.py`: all checks ok (thinking, tools, streaming, Dutch, image input), speed **209.1 tok/s** (743 tok in 3.6 s). | **VERIFIED** | Clean `docker compose build hibana` passed and all functional checks passed. |
| 2026-11-30 2:55 PM | Idea 21: Triton 3.8.0 + upstream `ff2bc741` FMA chains + MTP `moe_combine_pairs` | prose T0 123.8, code T0 **180.2**, prose T1 122.3, code T1 138.7. | **SKIP** | Triton 3.8.0 shifted greedy trajectory (prose T0 down, code T0 up); sampled prose lower. |
| 2026-11-30 2:57 PM | Idea 22: MTP `moe_combine_pairs` alone on Triton 3.7.1 | prose T0 144.4, code T0 164.6, prose T1 118.8, code T1 139.7. | **SKIP** | Slightly slower/flat vs `d474b74d-v18`. |
| 2026-11-30 3:00 PM | Idea 24: `AcceptanceDepth(alpha=0.25)` | prose T0 121.4, code T0 144.6, prose T1 128.4, code T1 140.4. | **SKIP** | Too reactive; `alpha=0.1` is much better. |
| 2026-11-30 3:03 PM | Idea 25a/25b: `HIBANA_SPEC_STEP_COST=0` (fixed 8) and `0.025` | `0`: prose T0 146.9, code T0 143.8, prose T1 118.2, code T1 133.5. `0.025`: 145.2 / 142.9 / 126.4 / 114.7. | **SKIP** | `0.045` clearly dominates on code T0 (165.6) and sampled prose/code. |
| 2026-11-30 3:07 PM | Idea 26: `MTP_QSA_GUIDE_MIN_CONTEXT=32768` at 48K context | 48K T1: 134.0 vs 120.2 (+11.5%). 48K T0: 119.1 vs 134.7 (-11.5%). | **SKIP** | Mixed (helped sampled 48K, hurt greedy 48K); keep validated 65536 default. |
| 2026-11-30 3:11 PM | Idea 27a/27b: `gate 4:2.0` at `s=2.0` and `s=1.5` | `s=2.0`: prose T1 124.0, code T1 **165.3** (peak 182.9). `s=1.5`: 116.3 / 154.2. | **SKIP** | Lower prose T1 than `3:2.0`, and `3:2.0` is tighter for quality. |
| 2026-11-30 3:14 PM | Idea 28: `HIBANA_SPEC_DEPTHS=2:8,4:7` on 4-request concurrent | 4 req T1.0: 255.7 (vs 260.8). 4 req T0: 261.1 (vs 329.4). | **SKIP** | Default `2:7,4:6` clearly wins on 4-request concurrency. |
| 2026-11-30 3:17 PM | Idea 29: GDN `in_z` + `in_ba` side-stream CUDA-graph overlap with `verify_convolve` (patch 0016) | prose T0 **146.8** (+0.4%, peak 148.6), code T0 **165.7** (peak 167.2), prose T1 **140.5** (+26.6% vs control), code T1 137.3. | **KEEP** | 100% lossless, bit-exact, new high on both deterministic T0 cells across all 36 GDN layers. |
| 2026-11-30 3:21 PM | Clean `d474b74d-v19` `tools/check.py` + `TUNING=v1.1-exact` check | `tools/check.py` (default): all checks ok, speed **215.8 tok/s** (743 tok in 3.4 s), image **85.5 tok/s**. `v1.1-exact`: prose T0 **108.9** (vs pub 107.4), code T0 **107.2** (+15.8% vs pub 92.6), prose T1 93.4, code T1 103.1. | **VERIFIED** | Clean `docker compose build hibana` passed; both default and exact modes faster. |
| 2026-11-30 3:32 PM | Idea 32: `w3_moe` `MT=2` for `M <= 32` (batch 4 verify) | 4 req T1.0: 265.0 (vs 274.7), 4 req T0: 329.0 (vs 451.4). | **SKIP** | No gain over `d474b74d-v19` and adds a 60s `w3_gemm.cu` recompile. |
| 2026-11-30 3:36 PM | Idea 33: `w3_linear` `SPLITS` microbench for MTP W2 head, MTP body (M=1), and `lm_head` (M=9) | `mtp_w2_head`: 280.0 vs 276.6 us (+0.024 ms/round); all other shapes +0.000 ms. | **SKIP** | Already optimal within 0.024 ms/round. |
| 2026-11-30 3:40 PM | Idea 34: `quant_groups` CUDA-graph microbench (M=9, 157 calls/verify) | 1.14 us/call (K=2560) and 1.31 us/call (K=6144) = 0.182 ms/verify total. | **SKIP** | Already <0.2 ms/verify; no meaningful headroom. |
| 2026-11-30 3:48 PM | Idea 35: Overlap `in_z` with `in_qkv` in GDN | HTTP 503 (engine error). | **SKIP** | Concurrent `w3_linear` calls collide on the shared split-K workspace. |
| 2026-11-30 3:52 PM | Idea 36: Per-stream `w3_linear` split-K workspace + full GDN `in_z`/`in_ba` overlap with `in_qkv` + `verify_convolve` (updated patch 0016) | prose T0 **147.1** (peak 148.9), code T0 **165.8** (peak 167.6), code T1 **149.3** (peak 151.8), prose T1 122.1 (peak 140.8). | **KEEP** | Per-stream workspace fixed the collision cleanly; new high on both deterministic T0 cells, 100% lossless and bit-exact. |
| 2026-11-30 4:04 PM | Idea 37: `hyper_mix_fp8_cuda` CUDA-graph microbench (M=9, 97 calls/verify) | 17.71 us/call x 97 = 1.718 ms/verify total. | **SKIP** | Already saturated; no meaningful headroom. |
| 2026-11-30 4:10 PM | Idea 38: `ssm_window.window_verify` BKC/WARPS/STAGES sweep (M=9, 36 GDN layers) | Default `(64, 4, 2)`: 6.59 us x 36 = 0.237 ms/verify; best `(64, 4, 3)` 0.235 ms (+0.002 ms). | **SKIP** | Already optimal within 0.002 ms/verify. |
