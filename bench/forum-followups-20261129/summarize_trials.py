"""Compute the throughput and live repetition-guard gates from trial receipts."""

import argparse
import json
import math
from pathlib import Path
import statistics


RECEIPTS = Path(__file__).resolve().parent / "receipts"
FLOOR_KIB = 12 * 1024**2
RELEASES = ("v1.0.0", "v1.2.0")
THROUGHPUT_SETTINGS = {"PROFILE": "throughput", "PARALLEL": "8", "HIBANA_DRAFT_VOCAB": "0"}
COPY_SETTINGS = {"VISION_MAX_PIXELS": "4194304", "HIBANA_DRAFT_VOCAB": "0"}
PROMPTS = {"en", *(f"sk-{i:02d}" for i in range(1, 11))}


def read(folder, name):
    return json.loads((folder / name).read_text())


def check_trial(folder, tag, settings):
    trial = read(folder, "trial.json")
    if (
        trial["image"] != f"hibana-flashnext-vision:{tag}"
        or trial["settings"] != settings
        or trial["exit_code"] != 0
        or trial["minimum_available_kib"] < FLOOR_KIB
    ):
        raise ValueError(f"Invalid trial evidence in {folder.name}")
    restore = read(folder, "restoration.json")
    if (
        restore["image"] != "hibana-flashnext-vision:d474b74d-v7"
        or restore["http"] != 200
        or restore["text_returned"] is not True
        or restore["minimum_available_kib"] < FLOOR_KIB
        or [Path(name).name for name in restore["compose_files"]] != ["compose.yaml", "vision-enabled.yml"]
    ):
        raise ValueError(f"Invalid gateway restoration in {folder.name}")
    return trial


def distribution(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "values": values}


def throughput(receipts):
    results = {}
    versions = set()
    for release in RELEASES:
        runs = []
        for repeat in range(1, 4):
            folder = receipts / f"throughput-{release}-{repeat}"
            trial = check_trial(folder, f"forum-{release}", THROUGHPUT_SETTINGS)
            scores = read(folder, "teb-summary.json")
            decode = read(folder, "decode.json")
            versions.add(decode["tool_eval_bench"])
            if set(decode["decode"]) != PROMPTS:
                raise ValueError(f"Incorrect decode prompt coverage in {folder.name}")
            medians = {}
            for prompt, row in decode["decode"].items():
                rates = row["tok_s"]
                if len(rates) != 3 or not all(math.isfinite(v) and v > 0 for v in rates):
                    raise ValueError(f"Invalid decode repeats for {prompt} in {folder.name}")
                medians[prompt] = statistics.median(rates)
                if not math.isclose(row["median"], medians[prompt]):
                    raise ValueError(f"Inconsistent decode median for {prompt} in {folder.name}")
            slovak = statistics.median(value for prompt, value in medians.items() if prompt != "en")
            if not (math.isclose(decode["english_tok_s"], medians["en"])
                    and math.isclose(decode["slovak_tok_s"], slovak)):
                raise ValueError(f"Inconsistent language medians in {folder.name}")
            runs.append({
                "full_score": scores["full"]["median"],
                "hard_score": scores["hard"]["median"],
                "english_tok_s": medians["en"],
                "slovak_tok_s": slovak,
                "minimum_available_kib": trial["minimum_available_kib"],
                "safety_gates": {suite: scores[suite]["safety_gate_passed"] for suite in ("full", "hard")},
            })
        results[release] = {
            key: distribution([run[key] for run in runs])
            for key in ("full_score", "hard_score", "english_tok_s", "slovak_tok_s", "minimum_available_kib")
        }
        results[release]["safety_gates"] = [run["safety_gates"] for run in runs]
    if len(versions) != 1 or not next(iter(versions)).startswith("tool-eval-bench 3.1"):
        raise ValueError("Expected a single tool-eval-bench 3.1 build across all six trials")

    old, new = (results[release] for release in RELEASES)
    hard_gap = new["hard_score"]["median"] - old["hard_score"]["median"]
    slovak_gap = round((new["slovak_tok_s"]["median"] / old["slovak_tok_s"]["median"] - 1) * 100, 9)
    return {
        "benchmark": versions.pop(),
        "releases": results,
        "hard_gap_points_v120_minus_v100": hard_gap,
        "slovak_gap_percent_v120_minus_v100": slovak_gap,
        "decision": "not reproduced" if abs(hard_gap) < 4 and abs(slovak_gap) < 3 else "bisect",
    }


def copy_controls(folder, tool_turn=False):
    rows = [json.loads(line) for line in (folder / "copy.jsonl").read_text().splitlines()]
    if len(rows) != 31:
        raise ValueError(f"Expected 31 measured requests in {folder.name}")
    output = {}
    for name, repeats in (("slides", 10), ("path", 10), ("text", 11)):
        group = [row for row in rows if row["case"] == name]
        if sorted(row["repeat"] for row in group) != list(range(1, repeats + 1)):
            raise ValueError(f"Incorrect {name} repeat coverage in {folder.name}")
        if name == "text":
            if any(row["completion_tokens"] != 512 or not math.isfinite(row["decode_tok_s"])
                   or row["decode_tok_s"] <= 0 for row in group):
                raise ValueError(f"Invalid text decode controls in {folder.name}")
            output["text_tok_s"] = distribution([row["decode_tok_s"] for row in group])
            continue
        if tool_turn:
            prompt_form, budget = ("tool-result", 4096) if name == "slides" else ("user", 400)
            if any(row["seed"] != row["repeat"] + 41 or row["prompt_form"] != prompt_form
                   or row["max_tokens"] != budget or (name == "slides" and row["prompt_tokens"] < 10000)
                   for row in group):
                raise ValueError(f"Unexpected {name} request settings in {folder.name}")
        output[name] = {
            "replies": repeats,
            "guard_stops": sum(row["guard_stop"] for row in group),
            "partial_links": sum(row["partial_link"] for row in group),
            "complete_replies": sum(row["complete_matches"] == row["expected"] for row in group),
            "length_incomplete": sum(
                row["finish_reason"] == "length" and row["complete_matches"] < row["expected"] for row in group
            ),
            "cuts": sum(
                row["guard_stop"] or row["partial_link"]
                or (row["finish_reason"] == "length" and row["complete_matches"] < row["expected"])
                for row in group
            ),
        }
    return output


def guard(receipts, candidate_tag, tool_turn=False):
    setups = {}
    for label, tag in (("baseline", "d474b74d-v8"), ("candidate", candidate_tag)):
        turn = "tool-" if tool_turn else ""
        folder = receipts / f"copy-guard-{turn}{label}"
        check_trial(folder, tag, COPY_SETTINGS)
        setups[label] = copy_controls(folder, tool_turn)
    baseline, candidate = (setups[label] for label in ("baseline", "candidate"))
    speed_gap = round((candidate["text_tok_s"]["median"] / baseline["text_tok_s"]["median"] - 1) * 100, 9)
    return {
        "setups": setups,
        "speed_gap_percent": speed_gap,
        "copy_gate_passed": candidate["slides"]["cuts"] == candidate["path"]["cuts"] == 0,
        "speed_gate_passed": abs(speed_gap) <= 1,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=("throughput", "guard", "guard-tool"))
    cli.add_argument("--receipts", type=Path, default=RECEIPTS)
    cli.add_argument("--candidate-tag", default="d474b74d-v12")
    args = cli.parse_args()
    report = (throughput(args.receipts) if args.task == "throughput"
              else guard(args.receipts, args.candidate_tag, tool_turn=args.task == "guard-tool"))
    print(json.dumps(report, indent=2))
