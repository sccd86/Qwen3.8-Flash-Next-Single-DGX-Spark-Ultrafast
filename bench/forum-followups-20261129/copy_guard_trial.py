"""Run deterministic long-link, path-copy, and decode controls for issue 18."""
import argparse
import fcntl
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

from spark_vision import GPU_LOCK, LAB_URL, SPRINT, recover, run_bench
from vision_trial import TEXT_PROMPT, chat, flush


BASELINE = ("d474b74d-v8", "recipe", "bench-guard-v8.py")
CANDIDATE = ("d474b74d-v12", "recipe-v12", "bench-guard-v12.py")
SETUPS = {
    "baseline": BASELINE,
    "candidate": CANDIDATE,
    "tool-baseline": BASELINE,
    "tool-candidate": CANDIDATE,
}
SLIDE_START = re.compile(r"!\[Slide\b")
SLIDE_LINK = re.compile(r"!\[Slide \d+\]\(http://host/kb/media/file/[a-f0-9]{32}/images/slide\d+-1\.png\)")


def copy_cases():
    numbers = range(1, 31)
    document_id = hashlib.sha256(b"1").hexdigest()[:32]
    links = [
        f"![Slide {i}](http://host/kb/media/file/{document_id}/images/slide{i}-1.png)"
        for i in numbers
    ]
    rng = random.Random(1818)
    items = ("calibration scale", "inspection cover", "retaining bracket", "clamp", "hinge", "gear", "seal", "shaft")
    actions = ("inspect", "record", "label", "measure", "photograph", "clean", "compare", "review")
    out = []
    for section in range(10):
        out.append(f"Manual tool result {section + 1}:")
        out.extend(links[3 * section:3 * (section + 1)])
        for entry in range(120):
            item, action = rng.choice(items), rng.choice(actions)
            out.append(f"At checkpoint {section * 120 + entry + 1}, {action} the {item} and save a note in folder {rng.randrange(1000, 9999)}.")
    context = "\n".join(out)
    assert 85_000 <= len(context) <= 95_000, len(context)
    query = "\n\nExplain the inspection procedure in one sentence, then show all 30 slide images in order."
    query += " Copy each exact Markdown image line from the tool results. Keep the URLs intact."
    prefix = "/srv/publishing/shared/operations/archive/media/exports/"
    suffix = "/issued-slides/reference/handbook.yml"
    path = prefix + hashlib.sha256(b"path-copy").hexdigest()[:124 - len(prefix) - len(suffix)] + suffix
    assert len(path) == 124
    return {
        "slides": (context + query, links, 2300),
        "path": (f"Copy this exact path on six separate lines. Give only the six lines.\n{path}", [path] * 6, 400),
    }


def slide_tool_turn(prompt):
    context, query = prompt.rsplit("\n\n", 1)
    assert 85_000 <= len(context) <= 95_000
    call_id = "call_manual"
    call = {
        "id": call_id, "type": "function",
        "function": {"name": "read_inspection_manual", "arguments": "{}"},
    }
    return query, [
        {"role": "user", "content": "Read the inspection manual for this machine."},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call_id, "content": context},
    ]


def instrument(source, target):
    text = source.read_text()
    anchor = "            if reasoning_tokens is not None:\n"
    if text.count(anchor) != 1:
        raise ValueError("could not identify the OpenAI usage collector")
    target.write_text(text.replace(anchor, '            u["hibana_bench_request_id"] = ticket.req.request_id\n' + anchor))


def cut_events(name):
    log = subprocess.check_output(["docker", "logs", name], stderr=subprocess.STDOUT)
    return {
        match.group(1).decode()
        for match in re.finditer(rb"think_guard: req=(\S+) type=visible_rep\b", log)
    }


def worker(name, trial, mode):
    cases = copy_cases()
    with (trial / "copy.jsonl").open("x", buffering=1) as output:
        for case, (prompt, expected, budget) in cases.items():
            history = ()
            if case == "slides" and mode.startswith("tool-"):
                prompt, history = slide_tool_turn(prompt)
                budget = 4096
            for repeat in range(10):
                flush(LAB_URL)
                temperature = None if case == "slides" else 0
                reply, metrics = chat(
                    LAB_URL, prompt, budget, temperature=temperature, seed=42 + repeat, history=history,
                )
                if "request_id" not in metrics:
                    raise RuntimeError("guard request ID instrumentation is missing")
                request_id = str(metrics["request_id"])
                guard_stop = request_id in cut_events(name)
                matches = sum(min(expected.count(item), reply.count(item)) for item in set(expected))
                partial = case == "slides" and any(
                    SLIDE_LINK.match(reply, start.start()) is None for start in SLIDE_START.finditer(reply)
                )
                digest = hashlib.sha256(reply.encode()).hexdigest()
                row = {"case": case, "repeat": repeat + 1, "seed": 42 + repeat, "expected": len(expected),
                       "prompt_form": "tool-result" if history else "user",
                       "prompt_tokens": metrics["prompt_tokens"], "max_tokens": budget,
                       "complete_matches": matches, "guard_stop": guard_stop, "partial_link": partial,
                       "finish_reason": metrics["finish_reason"], "completion_tokens": metrics["completion_tokens"],
                       "reply_sha256": digest}
                print(json.dumps(row), file=output)
        for repeat in range(11):
            flush(LAB_URL)
            _, metrics = chat(LAB_URL, TEXT_PROMPT, 512)
            if metrics["completion_tokens"] != 512 or "decode_tok_s" not in metrics:
                raise RuntimeError("expected a 512-token decode control")
            print(json.dumps({"case": "text", "repeat": repeat + 1, **metrics}), file=output)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    patch = sub.add_parser("instrument")
    patch.add_argument("source", type=Path)
    patch.add_argument("target", type=Path)
    for command in ("run", "recover", "worker"):
        mode = sub.add_parser(command)
        mode.add_argument("mode", choices=SETUPS)
    args = parser.parse_args()
    if args.action == "instrument":
        instrument(args.source, args.target)
        return 0
    name = f"forum-copy-guard-{args.mode}"
    trial = SPRINT / "receipts" / name
    if args.action == "worker":
        return worker(name, trial, args.mode)
    with GPU_LOCK.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "run":
            try:
                tag, recipe, server = SETUPS[args.mode]
                return run_bench(
                    name, trial, image=f"hibana-flashnext-vision:{tag}", recipe=SPRINT / recipe, server=SPRINT / server,
                    settings={"VISION_MAX_PIXELS": "4194304", "HIBANA_DRAFT_VOCAB": "0"},
                    worker=[sys.executable, "-B", __file__, "worker", args.mode],
                )
            finally:
                recover(name, trial)
        recover(name, trial)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
