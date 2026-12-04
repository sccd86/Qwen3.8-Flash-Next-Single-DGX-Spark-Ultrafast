"""Verify effective sampling at the HTTP-to-engine boundary."""
import argparse
import fcntl
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

from spark_vision import GPU_LOCK, LAB_URL, SPRINT, recover, run_bench, write_receipt
from vision_trial import request


IMAGE = "hibana-flashnext-vision:d474b74d-v12"
CONFIGURED = {"DEFAULT_TEMPERATURE": "0.37", "DEFAULT_TOP_P": "0.73"}
TAG = "bench-effective-sampling "


def instrument(source, target):
    text = source.read_text()
    anchor = "    async def _submit(ids: list[int], params, prompt_media: tuple = ()) -> Ticket:\n"
    if text.count(anchor) != 1:
        raise ValueError("could not identify the common engine submission boundary")
    telemetry = f"        print({TAG!r} + json.dumps([params.temperature, params.top_p]), flush=True)\n"
    target.write_text(text.replace(anchor, anchor + telemetry))


def http(path, payload=None):
    with urllib.request.urlopen(request(LAB_URL, path, payload), timeout=90) as response:
        return response.status, json.load(response)


def observed(name):
    raw = subprocess.check_output(["docker", "logs", name], stderr=subprocess.STDOUT)
    return [json.loads(line.removeprefix(TAG.encode())) for line in raw.splitlines() if line.startswith(TAG.encode())]


def worker(name, mode, trial):
    chat_path = "/v1/chat/completions"
    messages_path = "/v1/messages"
    msg = [{"role": "user", "content": "Say hello in one sentence."}]
    base = {"model": "flashnext", "messages": msg, "max_tokens": 32}
    openai = {**base, "chat_template_kwargs": {"enable_thinking": False}}
    defaults = [0.37, 0.73] if mode == "configured" else [1.0, 0.95]
    data = []

    long_context = "\n".join(
        f"Record {i}: workstation inspection found the service responsive after a complete restart."
        for i in range(1500)
    )
    retry = {
        **openai, "max_tokens": 100, "seed": 42,
        "messages": [
            {"role": "system", "content": "You are a support assistant. Use the records provided and answer clearly."},
            {"role": "user", "content": long_context},
            {"role": "assistant", "content": "I have reviewed all of the inspection notes."},
            {"role": "user", "content": "Write a short report with six specific suggestions to organize these records."},
        ],
        "tools": [{
            "type": "function",
            "function": {"name": "lookup_record", "description": "Read one record by number.",
                         "parameters": {"type": "object", "properties": {"number": {"type": "integer"}},
                                        "required": ["number"]}},
        }],
    }
    cases = [
        ("first_no_temperature_retry", chat_path, retry, defaults),
        ("repeat_no_temperature_retry", chat_path, retry, defaults),
        ("chat_omitted", chat_path, openai, defaults),
        ("chat_explicit", chat_path, {**openai, "temperature": 0, "top_p": 1}, [0, 1]),
        ("chat_temperature_only", chat_path, {**openai, "temperature": 0}, [0, defaults[1]]),
        ("chat_top_p_only", chat_path, {**openai, "top_p": 0.79}, [defaults[0], 0.79]),
        ("chat_nested", chat_path, {**openai, "sampling_params": {"temperature": 0, "top_p": 0.66}}, [0, 0.66]),
        ("messages_omitted", messages_path, base, defaults),
        ("messages_explicit", messages_path, {**base, "temperature": 0, "top_p": 0.79}, [0, 0.79]),
        ("messages_temperature_only", messages_path, {**base, "temperature": 0}, [0, defaults[1]]),
        ("messages_top_p_only", messages_path, {**base, "top_p": 0.79}, [defaults[0], 0.79]),
    ]
    for case, url, payload, expected in cases:
        before = len(observed(name))
        _, info = http("/get_server_info")
        rounds_before = info["spec_stats"]["rounds"]
        code, reply = http(url, payload)
        actual = observed(name)[before:]
        _, info = http("/get_server_info")
        rounds = info["spec_stats"]["rounds"] - rounds_before
        usage = reply["usage"]
        tokens = usage.get("completion_tokens", usage.get("output_tokens", 0))
        data.append({"case": case, "http": code, "expected": expected, "observed": actual,
                     "completion_tokens": tokens, "speculative_rounds": rounds})
        if actual != [expected] or code != 200 or not tokens:
            write_receipt(trial / "sampling.json", data)
            raise RuntimeError(f"sampling check failed: {case}")
        if case.endswith("_no_temperature_retry") and not rounds:
            raise RuntimeError("retry did not exercise speculative verification")
    write_receipt(trial / "sampling.json", data)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    patch = sub.add_parser("instrument")
    patch.add_argument("source", type=Path)
    patch.add_argument("target", type=Path)
    for command in ("run", "recover", "worker"):
        mode = sub.add_parser(command)
        mode.add_argument("mode", choices=["unset", "configured"])
    args = parser.parse_args()
    if args.command == "instrument":
        instrument(args.source, args.target)
        return 0
    name = f"forum-sampling-{args.mode}"
    trial = SPRINT / "receipts" / name
    if args.command == "worker":
        return worker(name, args.mode, trial)
    with GPU_LOCK.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "run":
            try:
                settings = {"HIBANA_DRAFT_VOCAB": "98304", "HIBANA_DEVICE_ACCEPT": "0"}
                if args.mode == "configured":
                    settings.update(CONFIGURED)
                return run_bench(
                    name, trial, image=IMAGE, settings=settings, recipe=SPRINT / "recipe-v12",
                    server=SPRINT / "bench-sampling-server.py",
                    worker=[sys.executable, "-B", __file__, "worker", args.mode],
                )
            finally:
                recover(name, trial)
        recover(name, trial)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
