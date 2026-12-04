"""Measure one vision cap on an isolated Hibana endpoint."""
import argparse
import base64
import hashlib
import json
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path


PROMPTS = {
    "receipt": (
        'Read the receipt amounts. Return only a JSON object with keys "total", "subtotal", and "tax". '
        "Copy the amount exactly, including punctuation, as a string. Use JSON null for a field absent on the receipt."
    ),
    "a4": (
        'Transcribe the values beside REFERENCE, BATCH, INVOICE DATE, DEVICE SERIAL, and AMOUNT. '
        'Return only a JSON object with keys "reference", "batch", "invoice date", "device serial", and "amount". '
        "Use strings and preserve all characters, including leading zeroes."
    ),
}
TEXT_PROMPT = (
    "Write a detailed account of a full day repairing and cataloging maritime instruments in a small museum. "
    "Write at least 1,000 words in continuous prose, covering the workshop, equipment, records, and people. "
    "Begin with the account immediately."
)


def request(url, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    return urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})


def flush(url):
    with urllib.request.urlopen(request(url, "/flush_cache", {}), timeout=30) as response:
        response.read()


def chat(url, content, limit, *, temperature=0, seed=42, history=()):
    body = {
        "model": "flashnext", "messages": [*history, {"role": "user", "content": content}],
        "stream": True, "stream_options": {"include_usage": True},
        "seed": seed, "max_tokens": limit, "chat_template_kwargs": {"enable_thinking": False},
    }
    if temperature is not None:
        body["temperature"] = temperature
    req = request(url, "/v1/chat/completions", body)
    start = time.perf_counter()
    first = last = finish_reason = usage = None
    pieces = []
    with urllib.request.urlopen(req, timeout=90) as stream:
        for raw in stream:
            if not raw.startswith(b"data: "):
                continue
            line = raw[6:].strip()
            if line == b"[DONE]":
                break
            event = json.loads(line)
            if "error" in event:
                raise RuntimeError("Hibana returned a streaming error")
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                if delta := choice["delta"].get("content"):
                    last = time.perf_counter()
                    first = last if first is None else first
                    pieces.append(delta)
                finish_reason = choice.get("finish_reason") or finish_reason
    elapsed = time.perf_counter() - start
    if first is None or usage is None or finish_reason is None:
        raise RuntimeError("stream did not return text, final usage, and a finish reason")
    tokens = usage["completion_tokens"]
    result = {
        "finish_reason": finish_reason, "completion_tokens": tokens, "prompt_tokens": usage["prompt_tokens"],
        "cached_prompt_tokens": usage["prompt_tokens_details"]["cached_tokens"],
        "ttft_s": round(first - start, 6), "request_s": round(elapsed, 6),
    }
    for metric in ("engine_prefill_s", "cuda_peak_allocated_gib", "cuda_peak_reserved_gib"):
        key = "hibana_bench_prefill_s" if metric == "engine_prefill_s" else f"hibana_bench_{metric}"
        if key in usage:
            result[metric] = usage[key]
    if "hibana_bench_request_id" in usage:
        result["request_id"] = usage["hibana_bench_request_id"]
    if last > first:
        result["decode_tok_s"] = round((tokens - 1) / (last - first), 4)
    return "".join(pieces), result


def normalized(value):
    return unicodedata.normalize("NFC", value.strip()) if isinstance(value, str) else value


def grade(reply, gold):
    reply = reply.strip()
    if reply.startswith("```") and reply.endswith("```"):
        reply = reply.split("\n", 1)[-1][:-3].strip()
    try:
        value = json.loads(reply)
    except ValueError:
        value = None
    if not isinstance(value, dict):
        value = {}
    return {
        field: {"present": answer is not None, "match": field in value and normalized(value[field]) == normalized(answer)}
        for field, answer in gold.items()
    }


def vision_request(url, case, directory):
    image = (directory / case["image"]).read_bytes()
    if hashlib.sha256(image).hexdigest() != case["image_sha256"]:
        raise ValueError(f"image changed for {case['id']}")
    content = [
        {"type": "image_url", "image_url": {"url": f"data:{case['mime']};base64,{base64.b64encode(image).decode()}"}},
        {"type": "text", "text": PROMPTS[case["kind"]]},
    ]
    reply, result = chat(url, content, 160)
    result["matched"] = grade(reply, case["gold"])
    result["over_1m"] = case["width"] * case["height"] > 1024**2
    return result


def instrument(source, target):
    """Expose request metrics on the lab image only."""
    server = source.read_text()
    original = '            if reasoning_tokens is not None:\n'
    replacement = (
        '            bench_memory = _memory_gib()\n'
        '            u.update(hibana_bench_prefill_s=ticket.req.prefill_seconds,\n'
        '                     hibana_bench_cuda_peak_allocated_gib=bench_memory["max_allocated"],\n'
        '                     hibana_bench_cuda_peak_reserved_gib=bench_memory["max_reserved"])\n'
        + original
    )
    if server.count(original) != 1:
        raise ValueError("expected one OpenAI usage collector in Hibana")
    target.write_text(server.replace(original, replacement))


def run(url, directory, destination):
    cases = json.loads((directory / "cases.json").read_text())
    if (sum(case["kind"] == "receipt" for case in cases), sum(case["kind"] == "a4" for case in cases)) != (40, 10):
        raise ValueError("expected 40 receipts and ten A4 pages")
    failed = False
    with destination.open("x", buffering=1) as output:
        for repeat in range(1, 4):
            for case in [*cases, {"id": "english-512", "kind": "text"}]:
                row = {"repeat": repeat, "id": case["id"], "kind": case["kind"]}
                try:
                    flush(url)
                    if case["kind"] == "text":
                        _, data = chat(url, TEXT_PROMPT, 512)
                        if data["completion_tokens"] != 512 or "decode_tok_s" not in data:
                            raise ValueError("text control did not produce 512 timed tokens")
                    else:
                        data = vision_request(url, case, directory)
                    row.update(data)
                    if "engine_prefill_s" not in data:
                        raise ValueError("lab prefill instrumentation unavailable")
                    if data["cached_prompt_tokens"] != 0:
                        raise ValueError("expected cold prefill after cache flush")
                except urllib.error.HTTPError as error:
                    row["error"] = f"HTTP {error.code}"
                    failed = True
                except (OSError, ValueError, RuntimeError, KeyError) as error:
                    row["error"] = f"{type(error).__name__}: {error}"
                    failed = True
                print(json.dumps(row, sort_keys=True), file=output)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    patch = sub.add_parser("instrument")
    patch.add_argument("source", type=Path)
    patch.add_argument("target", type=Path)
    bench = sub.add_parser("run")
    bench.add_argument("url")
    bench.add_argument("directory", type=Path)
    bench.add_argument("receipt", type=Path)
    args = parser.parse_args()
    if args.command == "instrument":
        instrument(args.source, args.target)
        return 0
    return run(args.url, args.directory, args.receipt)


if __name__ == "__main__":
    raise SystemExit(main())
