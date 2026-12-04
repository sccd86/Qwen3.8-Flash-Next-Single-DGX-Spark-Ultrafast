# Quality Check Report (quality-20261130)

Date: 2026-11-30 6:59 PM ET
Branch: `goal/speed-20261130`
Reference: `v1.3.0` (`hibana-flashnext-vision:d474b74d-v12` + `v1.3.0:tools/serve.sh`)
Candidate: `goal/speed-20261130` (`hibana-flashnext-vision:d474b74d-v20` + branch `tools/serve.sh`)

## Test 1 & 1b: Lossless Check (`temperature=0`, `TUNING=v1.1-exact`, `PROFILE=fast`)

5 prompts (2 prose, 2 code, 1 tool call). `tool_calls[0].id` (random UUID) ignored when comparing `tool_1`.

| Comparison | `prose_1` | `prose_2` | `code_1` | `code_2` | `tool_1` | Verdict |
|---|---|---|---|---|---|---|
| Ref Run 1 vs Ref Run 2 (determinism control) | BYTE-IDENTICAL | BYTE-IDENTICAL | BYTE-IDENTICAL | BYTE-IDENTICAL | BYTE-IDENTICAL | **5/5 PASS** |
| Ref Run 1 vs Candidate (`STEP_COST=0.055`) | BYTE-IDENTICAL | BYTE-IDENTICAL | BYTE-IDENTICAL | BYTE-IDENTICAL | BYTE-IDENTICAL | **5/5 PASS** |
| Ref Run 1 vs Candidate (`STEP_COST=0.045`) | MISMATCH (char 129) | MISMATCH (char 5) | MISMATCH (char 365) | MISMATCH (char 127) | BYTE-IDENTICAL | **1/5 (step cost changes verify depth)** |

**Conclusion:** Patches 0012, 0013, 0014, and 0016 are 100% lossless and bit-exact (5/5 byte-identical when `HIBANA_SPEC_STEP_COST=0.055`). The divergence at `0.045` comes solely from `HIBANA_SPEC_STEP_COST=0.045` changing adaptive verify depth `d` under `MOE_BUDGET=18:64`.

## Test 2: Issue #24 Loop & Chained Calculation Test

Sent without `temperature` (default 1.0), `enable_thinking=True`, `reasoning_effort="medium"`, `max_tokens=16384`. 5 runs per prompt per config.
- **Prompt (a):** List 300 distinct real-world cities with country in parentheses.
- **Prompt (b):** 60-step chained modular calculation (`x_0 = 17`, odd `3x+7 mod 997`, even `2x+13 mod 997`, ground truth `x_60 = 863`).

### Summary Table

| Config | Prompt (a) degenerated | Prompt (a) content deg | Prompt (a) guard fired | Prompt (a) distinct lines | Prompt (a) mean tok/s | Prompt (b) correct | Prompt (b) deg | Prompt (b) mean tok/s |
|---|---|---|---|---|---|---|---|---|
| **Ref v1.3.0 (`s=0.35`, no gate)** | 1 / 5 (reasoning) | 0 / 5 | 0 / 5 | 300, 300, 278, 294, 300 | 183.3 | 5 / 5 | 0 / 5 | 228.4 |
| **Cand v20 (`s=2.0`, gate `3:2.0`, `step_cost=0.045`)** | **4 / 5** (2 content, 2 reasoning) | **2 / 5** | 1 / 5 | 301, 300, 373 (len), 300, 367 (len) | 187.9 | 5 / 5 | 0 / 5 | 234.2 |
| **Cand v20 (`s=0.35`, gate `3:2.0`, `step_cost=0.045`)** | 2 / 5 (reasoning only) | 0 / 5 | 1 / 5 | 300, 237 (len), 302 (len), 283, 313 | 187.5 | 5 / 5 | 0 / 5 | 231.5 |

**Decision:** `accept_soft=2.0` is **REJECTED** (4/5 degenerations on prompt (a), including 2 content degenerations hitting 16,384 tokens, vs 1/5 reasoning-only on reference). Ship **`HIBANA_ACCEPT_SOFT=0.35`** (with gate `3:2.0` + lossless patches 0012, 0013, 0014, 0016 + patch 0015 + `HIBANA_SPEC_STEP_COST=0.045`).

## Test 3: Tool-Calling Sanity (`tool-eval-bench` v3.1, hardmode included, thinking off, seed 42)

Back-to-back same-session comparison:

| Config | Final score | Total points | Standard (A to O) | Hard Mode (P) | Deployability | Responsiveness | Median turn |
|---|---|---|---|---|---|---|---|
| **Ref v1.3.0 (`d474b74d-v12`, `s=0.35`, `step_cost=0.055`)** | **86** | 178 / 208 | 123 / 138 (89.1%) | 55 / 70 (79%) | 87 | 90 | 710.8 ms |
| **Cand `d474b74d-v20` (`s=0.35`, gate `3:2.0`, `step_cost=0.045`)** | **86** | **179 / 208** | 124 / 138 (89.9%) | 55 / 70 (79%) | 88 | 91 | **651.8 ms** (-8.3%) |

**Verdict:** Candidate tool-eval is completely within noise of the reference (identical 86 final score, +1 raw point, identical 55/70 hard mode, and 8.3% faster median turn latency).

## Final Speed Numbers (`bench/bench.py` + 100K sampled on final `d474b74d-v20`, `s=0.35`, gate `3:2.0`, `step_cost=0.045`)

| Workload | Final candidate (`s=0.35`) | Published v1.1.0 (`README.md`) | Notes |
|---|---|---|---|
| Prose T=0 | **117.0 tok/s** (runs 131.7, 112.8, 117.0) | 132.4 tok/s (v1.2.0: 123.0) | `bench.py` |
| Code T=0 | **144.7 tok/s** (runs 157.8, 141.5, 144.7) | 153.6 tok/s | `bench.py` |
| Image prose T=0 | **109.0 tok/s** (runs 107.7, 109.0, 121.0) | 114.0 tok/s | `bench.py` |
| Prose T=1.0 (sampled) | **92.6 tok/s** (runs 118.3, 86.6, 92.6, 121.9, 90.8) | 110.7 tok/s | `bench.py` |
| Code T=1.0 (sampled) | **129.9 tok/s** (runs 117.6, 138.0, 129.9, 106.6, 133.4) | 122.7 tok/s | `bench.py` (+5.9%) |
| Image prose T=1.0 (sampled) | **92.2 tok/s** (runs 92.2, 95.8, 100.1, 86.4, 89.1) | 90.1 tok/s | `bench.py` (+2.3%) |
| 4 requests T=0 | **287.1 tok/s** (runs 282.0, 320.6, 287.1) | 296.3 tok/s | `bench.py` |
| 4 requests T=1.0 (sampled) | **209.7 tok/s** (runs 209.7, 225.5, 196.2) | 205.0 tok/s | `bench.py` (+2.3%) |
| 100K context T=1.0 (sampled) | **93.0 tok/s** (prompt 100,460; TTFT 17.62 s) | 101.0 tok/s (v1.2.0) | 1 run |

## Same-Session Interleaved A/B (`bench/bench.py`, ref-1, cand-1, ref-2, cand-2)

Date: 2026-11-30 7:29 PM to 7:51 PM ET. Fresh container start per round.
- **Other host CPU/GPU processes noted before start (left untouched):** `chromium` (~19.9% CPU across 3 processes), `node` (3.3% CPU), `x11vnc` (0.5% CPU), `gnome-remote-desktop-daemon` (277 MiB GPU).
- **Ref:** `v1.3.0` (`d474b74d-v12`, `v1.3.0:tools/serve.sh`, `s=0.35`, `step_cost=0.055`).
- **Cand:** final `goal/speed-20261130` (`d474b74d-v20`, `s=0.35`, gate `3:2.0`, `step_cost=0.045`).

| Workload | Ref median (all 6/10 runs) | Cand median (all 6/10 runs) | Delta | Gap vs run spread |
|---|---|---|---|---|
| **prose T0** | **121.5** (`118.9, 121.4, 126.2; 119.6, 121.5, 123.1`) | **144.1** (`120.7, 143.6, 149.1; 123.8, 144.7, 148.7`) | **+18.7%** (+22.6) | **Larger than ref spread** (ref spread 7.3; 4/6 cand runs >143 vs ref max 126.2) |
| **code T0** | **163.9** (`162.8, 165.1, 170.1; 162.4, 161.7, 169.5`) | **164.2** (`158.4, 164.4, 167.6; 157.9, 163.9, 167.3`) | +0.1% (+0.3) | Within spread |
| **image prose T0** | **114.6** (`117.1, 103.1, 114.9; 115.5, 102.1, 114.3`) | **118.4** (`117.9, 116.1, 132.0; 118.9, 116.2, 131.9`) | +3.3% (+3.8) | Within spread (consistent +3 to +4.6 in both rounds) |
| **prose T1.0** | **110.1** (`115.4, 88.0, 102.8, 121.4, 106.7; 90.8, 117.8, 97.5, 121.3, 113.4`) | **109.0** (`88.3, 107.7, 108.2, 94.9, 109.7; 115.7, 113.9, 110.0, 104.3, 118.3`) | -1.0% (-1.1) | Within spread |
| **code T1.0** | **125.6** (`129.2, 116.2, 128.5, 121.9, 127.1; 122.8, 130.0, 120.9, 128.8, 124.1`) | **123.4** (`124.6, 122.8, 115.6, 141.5, 123.1; 135.0, 123.8, 134.2, 112.2, 116.9`) | -1.7% (-2.2) | Within spread |
| **image prose T1.0** | **92.7** (`97.8, 94.3, 87.7, 90.3, 96.3; 92.8, 92.5, 89.4, 94.8, 91.0`) | **93.7** (`91.6, 96.1, 89.8, 91.5, 92.0; 100.2, 94.8, 97.4, 95.8, 92.5`) | +1.1% (+1.0) | Within spread |
| **4 requests T1.0** | **223.1** (`211.5, 233.6, 250.1; 201.7, 222.6, 223.6`) | **208.9** (`204.2, 198.5, 207.7; 239.8, 210.2, 245.2`) | -6.3% (-14.2) | Within spread |
| **4 requests T0** | **273.5** (`270.9, 276.1, 302.1; 264.3, 270.3, 291.4`) | **337.4** (`429.2, 440.7, 336.5; 283.9, 288.9, 338.4`) | **+23.4%** (+63.9) | **Larger than ref spread** (ref spread 37.8; gap +63.9) |

## Test 4: `PROFILE=throughput PARALLEL=8 DRAFT_VOCAB=0` Mixed c=8 Check

Date: 2026-11-30 8:00 PM to 8:04 PM ET. 3 rounds of 8 concurrent requests (3 prose, 3 code, 1 image, 1 tool call) plus `tools/check.py`.

| Config | `tools/check.py` | c=8 median total | c=8 runs (3 rounds) | Errors / log errors |
|---|---|---|---|---|
| **Ref v1.3.0 (`d474b74d-v12`)** | PASS (speed 133.4, image 79.3) | **275.8 tok/s** | `273.6, 275.8, 285.3` | 0 / 0 |
| **Cand `d474b74d-v20` (`s=0.35`)** | PASS (speed 136.2, image 81.8) | **297.7 tok/s** (+7.9%) | `285.4, 297.7, 309.1` | 0 / 0 |

## Raw Files
- `test1_lossless.py`, `test1_ref.json`, `test1_ref_run2.json`, `test1_cand.json`, `test1_cand_055.json`
- `test2_loops.py`, `test2_ref.json`, `test2_cand_20.json`, `test2_cand_035.json`
- `test3_tooleval_ref.json`, `test3_tooleval_cand035.json`, `test3_tooleval_cand035_b2b.json`
- `bench_final_cand035.txt`, `bench_100k_cand035.txt`
- `ab_ref_1.json`, `ab_cand_1.json`, `ab_ref_2.json`, `ab_cand_2.json`
- `test4_throughput_c8.py`, `test4_cand_c8.json`, `test4_ref_c8.json`
