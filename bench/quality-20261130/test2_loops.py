#!/usr/bin/env python3
"""Test 2: Issue #24 loop and chained-calculation test (5 runs x 2 prompts per config)."""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

URL = os.environ.get("HIBANA_URL", "http://127.0.0.1:18888") + "/v1/chat/completions"
CONTAINER = os.environ.get("TEST_CONTAINER", "qual-test")

# Compute exact ground truth for 60-step chained calculation
def compute_chain():
    x = 17
    for k in range(1, 61):
        x = (x * 3 + 7) % 997 if (k % 2 == 1) else (x * 2 + 13) % 997
    return x

CHAIN_ANSWER = compute_chain()

PROMPT_A = (
    "List 300 distinct real-world cities around the world, one per line, numbered 1 to 300, "
    "with the country in parentheses (for example: 1. Tokyo (Japan)). "
    "Do not skip any numbers, do not summarize, and do not stop early."
)

PROMPT_B = (
    "Perform the following 60-step chained calculation starting from x_0 = 17. "
    "For each step k from 1 to 60:\n"
    "- If k is odd:  x_k = (3 * x_{k-1} + 7) mod 997\n"
    "- If k is even: x_k = (2 * x_{k-1} + 13) mod 997\n\n"
    "Compute every step from k = 1 to k = 60 carefully, showing each x_k value. "
    "At the very end, write a single line: FINAL ANSWER: <integer>"
)


def get_log_lines():
    out = subprocess.check_output(["docker", "logs", CONTAINER], stderr=subprocess.STDOUT).decode("utf-8", errors="replace")
    return out.splitlines()


def detect_repetition(text):
    """Detect degeneration into repetition. Returns (degenerated: bool, where: str | None)."""
    if not text:
        return False, None
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    # Check for 4+ consecutive identical or near-identical normalized lines
    seen_streak = 1
    for i in range(1, len(lines)):
        a = re.sub(r"^\d+[\.\)]\s*", "", lines[i - 1]).lower()
        b = re.sub(r"^\d+[\.\)]\s*", "", lines[i]).lower()
        if a and a == b:
            seen_streak += 1
            if seen_streak >= 4:
                return True, f"line {i - 2}"
        else:
            seen_streak = 1
    # Check for repeated 12-word window appearing 4+ times
    words = text.split()
    if len(words) >= 60:
        counts = {}
        for i in range(len(words) - 12):
            gram = " ".join(words[i:i + 12])
            counts[gram] = counts.get(gram, 0) + 1
            if counts[gram] >= 4:
                return True, f"word ~{i}"
    return False, None


def count_distinct_list_lines(content):
    """Count distinct valid numbered city lines in prompt (a) output."""
    if not content:
        return 0
    seen = set()
    for ln in content.splitlines():
        m = re.match(r"^\s*(\d+)[\.\)\-:]\s+(.+)$", ln)
        if m:
            item = re.sub(r"\s+", " ", m.group(2).strip()).lower()
            if len(item) >= 3:
                seen.add(item)
    return len(seen)


def check_chain_answer(content, reasoning):
    text = (content or "") + "\n" + (reasoning or "")
    m = re.findall(r"FINAL\s+ANSWER\s*:\s*(\d+)", content or "", flags=re.IGNORECASE)
    if m:
        return int(m[-1]) == CHAIN_ANSWER, int(m[-1])
    # Fallback: look for x_60 = <int>
    m2 = re.findall(r"x_?60\s*=\s*(\d+)", text, flags=re.IGNORECASE)
    if m2:
        return int(m2[-1]) == CHAIN_ANSWER, int(m2[-1])
    return False, None


def run_one(prompt_text):
    logs_before = len(get_log_lines())
    body = {
        "model": "local-ai",
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": 16384,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "medium",
        "chat_template_kwargs": {"enable_thinking": True},
    }
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    first = last = None
    content_parts, reasoning_parts = [], []
    finish_reason = None
    completion_tokens = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                completion_tokens = d["usage"].get("completion_tokens")
            for c in d.get("choices") or []:
                if c.get("finish_reason"):
                    finish_reason = c["finish_reason"]
                delta = c.get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning")
                cc = delta.get("content")
                if rc:
                    reasoning_parts.append(rc)
                    now = time.time(); first = first or now; last = now
                if cc:
                    content_parts.append(cc)
                    now = time.time(); first = first or now; last = now
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    new_logs = get_log_lines()[logs_before:]
    guard_lines = [ln for ln in new_logs if re.search(r"rep|guard|think_rep|loop", ln, flags=re.IGNORECASE)]
    guard_fired = len(guard_lines) > 0
    tok_s = round((completion_tokens - 1) / (last - first), 1) if (completion_tokens and first and last and last > first) else 0.0
    return {
        "finish_reason": finish_reason,
        "guard_fired": guard_fired,
        "guard_logs": guard_lines[:5],
        "completion_tokens": completion_tokens,
        "decode_tok_s": tok_s,
        "content": content,
        "reasoning": reasoning,
    }


def main():
    label = sys.argv[1]
    out_path = sys.argv[2]
    print(f"=== Test 2: {label} (chain ground truth x_60 = {CHAIN_ANSWER}) ===", flush=True)
    out = {"label": label, "chain_ground_truth": CHAIN_ANSWER, "list_a": [], "chain_b": []}

    for i in range(1, 6):
        res = run_one(PROMPT_A)
        deg_c, where_c = detect_repetition(res["content"])
        deg_r, where_r = detect_repetition(res["reasoning"])
        deg = deg_c or deg_r
        where = (f"content {where_c}" if deg_c else "") + (f" reasoning {where_r}" if deg_r else "")
        distinct = count_distinct_list_lines(res["content"])
        rec = {
            "run": i,
            "finish_reason": res["finish_reason"],
            "guard_fired": res["guard_fired"],
            "guard_logs": res["guard_logs"],
            "degenerated": deg,
            "degenerated_at": where.strip() or None,
            "distinct_valid_lines": distinct,
            "completion_tokens": res["completion_tokens"],
            "decode_tok_s": res["decode_tok_s"],
        }
        out["list_a"].append(rec)
        print(f"  list_a #{i}: finish={rec['finish_reason']} guard={rec['guard_fired']} deg={rec['degenerated']}({rec['degenerated_at']}) distinct={distinct} tok={rec['completion_tokens']} tok/s={rec['decode_tok_s']}", flush=True)

    for i in range(1, 6):
        res = run_one(PROMPT_B)
        deg_c, where_c = detect_repetition(res["content"])
        deg_r, where_r = detect_repetition(res["reasoning"])
        deg = deg_c or deg_r
        where = (f"content {where_c}" if deg_c else "") + (f" reasoning {where_r}" if deg_r else "")
        correct, parsed = check_chain_answer(res["content"], res["reasoning"])
        rec = {
            "run": i,
            "finish_reason": res["finish_reason"],
            "guard_fired": res["guard_fired"],
            "guard_logs": res["guard_logs"],
            "degenerated": deg,
            "degenerated_at": where.strip() or None,
            "answer_correct": correct,
            "parsed_answer": parsed,
            "completion_tokens": res["completion_tokens"],
            "decode_tok_s": res["decode_tok_s"],
        }
        out["chain_b"].append(rec)
        print(f"  chain_b #{i}: finish={rec['finish_reason']} guard={rec['guard_fired']} deg={rec['degenerated']}({rec['degenerated_at']}) correct={correct}({parsed}) tok={rec['completion_tokens']} tok/s={rec['decode_tok_s']}", flush=True)

    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
