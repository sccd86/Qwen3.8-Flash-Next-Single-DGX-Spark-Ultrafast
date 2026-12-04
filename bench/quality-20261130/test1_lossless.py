#!/usr/bin/env python3
"""Test 1: Lossless byte-identity check at temperature=0, TUNING=v1.1-exact."""
import json
import os
import sys
import urllib.request

URL = os.environ.get("HIBANA_URL", "http://127.0.0.1:18888") + "/v1/chat/completions"

TOOLS = [{
    "type": "function",
    "function": {
        "name": "schedule_meeting",
        "description": "Schedule a calendar meeting.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "date": {"type": "string"},
                "attendees": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["title", "date"],
        },
    },
}]

PROMPTS = [
    ("prose_1", [{"role": "user", "content": "Explain how a tidal lock forms between a moon and its planet in two concise paragraphs."}], None),
    ("prose_2", [{"role": "user", "content": "Write a short 150-word story about a watchmaker repairing a brass pocket watch."}], None),
    ("code_1", [{"role": "user", "content": "Write a Python function to compute the longest increasing subsequence of a list of integers in O(n log n) time."}], None),
    ("code_2", [{"role": "user", "content": "Write a Python class implementing an LRU cache with get and put in O(1) time without using functools.lru_cache."}], None),
    ("tool_1", [{"role": "user", "content": "Schedule a meeting titled 'Q4 Architecture Review' on 2027-05-14 with Alice and Bob."}], TOOLS),
]


def run_one(messages, tools):
    body = {
        "model": "local-ai",
        "messages": messages,
        "temperature": 0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if tools is not None:
        body["tools"] = tools
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode())
    choice = data["choices"][0]
    msg = choice["message"]
    return {
        "finish_reason": choice.get("finish_reason"),
        "content": msg.get("content"),
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning"),
        "tool_calls": msg.get("tool_calls"),
        "completion_tokens": data.get("usage", {}).get("completion_tokens"),
    }


def main():
    out_path = sys.argv[1]
    results = {}
    for name, messages, tools in PROMPTS:
        res = run_one(messages, tools)
        results[name] = res
        print(f"  {name:8s}: tokens={res['completion_tokens']} finish={res['finish_reason']}", flush=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
