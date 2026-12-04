#!/usr/bin/env python3
"""Test 4: PROFILE=throughput PARALLEL=8 DRAFT_VOCAB=0 mixed c=8 check (3 rounds)."""
import base64
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

URL = os.environ.get("HIBANA_URL", "http://127.0.0.1:18888") + "/v1/chat/completions"
CONTAINER = os.environ.get("TEST_CONTAINER", "qual-test")
IMG = "/home/plogan/experiments/speed-20261130/recipe/bench/shapes.png"

IMG_B64 = base64.b64encode(open(IMG, "rb").read()).decode()

TOOLS = [{
    "type": "function",
    "function": {
        "name": "create_ticket",
        "description": "Create a support ticket.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "priority": {"type": "string", "enum": ["low", "medium", "high"]},
            },
            "required": ["title", "priority"],
        },
    },
}]

WORKLOADS = [
    ("prose_1", [{"role": "user", "content": "Write a 300-word essay on how ocean currents regulate coastal climates."}], None, 384),
    ("prose_2", [{"role": "user", "content": "Write a 300-word short story about a train crossing a mountain pass in winter."}], None, 384),
    ("prose_3", [{"role": "user", "content": "Explain how suspension bridges distribute weight across cables and towers in 300 words."}], None, 384),
    ("code_1", [{"role": "user", "content": "Write a Python implementation of Dijkstra's shortest path algorithm with type hints and a small test."}], None, 384),
    ("code_2", [{"role": "user", "content": "Write a Python binary search tree class supporting insert, search, and in-order traversal."}], None, 384),
    ("code_3", [{"role": "user", "content": "Write a Python merge sort implementation and a function that verifies the output is sorted."}], None, 384),
    ("image_1", [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + IMG_B64}},
        {"type": "text", "text": "Describe the shapes and colors in this image in 150 words."},
    ]}], None, 256),
    ("tool_1", [{"role": "user", "content": "Create a high priority support ticket titled 'Database replica lag alert'."}], TOOLS, 128),
]


def run_one(name, messages, tools, max_tokens):
    body = {
        "model": "local-ai",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if tools is not None:
        body["tools"] = tools
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    first = last = n = None
    finish = None
    has_out = False
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            for raw in r:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if d.get("usage"):
                    n = d["usage"].get("completion_tokens")
                for c in d.get("choices") or []:
                    if c.get("finish_reason"):
                        finish = c["finish_reason"]
                    delta = c.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or delta.get("tool_calls"):
                        has_out = True
                        now = time.time(); first = first or now; last = now
        return {"name": name, "ok": has_out and bool(n), "tokens": n or 0, "first": first, "last": last, "finish": finish, "error": None}
    except Exception as ex:
        return {"name": name, "ok": False, "tokens": 0, "first": None, "last": None, "finish": None, "error": str(ex)}


def main():
    label = sys.argv[1]
    out_path = sys.argv[2]
    rounds = []
    for r in range(1, 4):
        res = [None] * len(WORKLOADS)
        def go(idx):
            res[idx] = run_one(*WORKLOADS[idx])
        threads = [threading.Thread(target=go, args=(i,)) for i in range(len(WORKLOADS))]
        for t in threads: t.start()
        for t in threads: t.join()
        ok_all = all(x["ok"] for x in res)
        firsts = [x["first"] for x in res if x["first"] is not None]
        lasts = [x["last"] for x in res if x["last"] is not None]
        tot_tok = sum(max(0, x["tokens"] - 1) for x in res)
        agg = round(tot_tok / (max(lasts) - min(firsts)), 1) if (firsts and lasts and max(lasts) > min(firsts)) else 0.0
        errs = [f"{x['name']}:{x['error']}" for x in res if x["error"]]
        rounds.append({"round": r, "ok": ok_all, "total_tok_s": agg, "total_tokens": sum(x["tokens"] for x in res), "errors": errs})
        print(f"  [{label}] round {r}: ok={ok_all} total={agg:.1f} tok/s tokens={sum(x['tokens'] for x in res)} errors={errs}", flush=True)

    logs = subprocess.check_output(["docker", "logs", CONTAINER], stderr=subprocess.STDOUT).decode("utf-8", errors="replace")
    bad_logs = [ln for ln in logs.splitlines() if any(k in ln for k in ("Traceback", "CUDA error", "RuntimeError", "ValueError", "AttributeError", "Engine failed", "503"))]
    med = round(statistics.median([r["total_tok_s"] for r in rounds]), 1)
    summary = {
        "label": label,
        "median_tok_s": med,
        "runs": [r["total_tok_s"] for r in rounds],
        "all_ok": all(r["ok"] for r in rounds) and len(bad_logs) == 0,
        "log_errors": bad_logs[:10],
        "rounds": rounds,
    }
    print(f"=== {label}: median={med:.1f} tok/s runs={summary['runs']} all_ok={summary['all_ok']} log_errors={len(bad_logs)} ===", flush=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
