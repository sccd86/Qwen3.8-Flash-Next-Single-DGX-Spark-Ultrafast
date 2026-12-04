#!/usr/bin/env python3
"""Minimal speed check for Flash-Next Hibana decode tok/s.

Runs a small set of prose and code generations (T=1.0 sampled and T=0 greedy,
thinking on) and prints decode tok/s plus server spec_stats deltas.
"""
import json
import os
import statistics
import sys
import time
import urllib.request

URL = os.environ.get("HIBANA_URL", "http://127.0.0.1:18888")
MODEL = os.environ.get("HIBANA_MODEL", "local-ai")
PROSE = "Write a 700-word short story about a lighthouse keeper who finds a message in a bottle. Use vivid detail."
CODE = "Write a Python LRU cache class with get and put, full type hints, docstrings, and pytest unit tests."


def get_spec_stats():
    try:
        with urllib.request.urlopen(URL + "/get_server_info", timeout=10) as r:
            d = json.loads(r.read().decode())
            return d.get("speculative", {}).get("spec_stats", {})
    except Exception:
        return {}


def run_one(prompt, temperature, max_tokens, extra=None):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature is not None:
        body["temperature"] = temperature
    if extra:
        body.update(extra)
    before = get_spec_stats()
    req = urllib.request.Request(
        URL + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    first = last = None
    n = None
    finish = None
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                n = d["usage"]["completion_tokens"]
            for c in d.get("choices") or []:
                if c.get("finish_reason"):
                    finish = c["finish_reason"]
                delta = c.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    now = time.time()
                    first = first or now
                    last = now
    after = get_spec_stats()
    d_rounds = after.get("rounds", 0) - before.get("rounds", 0)
    d_emitted = after.get("emitted", 0) - before.get("emitted", 0)
    d_acc = after.get("accepted", 0) - before.get("accepted", 0)
    d_prop = after.get("proposed", 0) - before.get("proposed", 0)
    decode_tps = (n - 1) / (last - first) if (n and first and last and last > first) else 0.0
    ms_per_round = ((last - first) * 1000.0 / d_rounds) if (d_rounds > 0 and first and last) else 0.0
    emit_per_round = (d_emitted / d_rounds) if d_rounds > 0 else 0.0
    return {
        "tokens": n,
        "decode_tps": round(decode_tps, 1),
        "ttft_s": round((first - t0) if first else 0.0, 2),
        "rounds": d_rounds,
        "emit_per_round": round(emit_per_round, 2),
        "ms_per_round": round(ms_per_round, 2),
        "acc_rate": round(d_acc / d_prop, 3) if d_prop > 0 else 0.0,
        "finish": finish,
    }


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    extra = json.loads(os.environ.get("EXTRA_BODY", "{}"))
    # Warm up
    run_one("Say hi.", 0, 16)
    cells = []
    if mode in ("all", "sampled"):
        cells.extend([
            ("prose_T1", PROSE, None, 512, 3),
            ("code_T1", CODE, None, 512, 3),
        ])
    if mode in ("all", "greedy"):
        cells.extend([
            ("prose_T0", PROSE, 0, 512, 2),
            ("code_T0", CODE, 0, 512, 2),
        ])
    summary = {}
    for name, prompt, temp, mt, reps in cells:
        runs = [run_one(prompt, temp, mt, extra if temp is None else None) for _ in range(reps)]
        med = statistics.median(r["decode_tps"] for r in runs)
        med_e = statistics.median(r["emit_per_round"] for r in runs)
        med_ms = statistics.median(r["ms_per_round"] for r in runs)
        summary[name] = {
            "median_tps": round(med, 1),
            "runs_tps": [r["decode_tps"] for r in runs],
            "median_emit": round(med_e, 2),
            "median_ms_round": round(med_ms, 2),
            "finishes": [r["finish"] for r in runs],
        }
        print(f"{name:10s}: med={med:6.1f} tok/s  runs={summary[name]['runs_tps']}  emit/rnd={med_e:.2f}  ms/rnd={med_ms:.2f}", flush=True)
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
