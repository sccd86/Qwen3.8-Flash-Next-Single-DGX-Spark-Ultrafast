"""Measure one independent release repeat at throughput profile and batch eight."""
import argparse
import fcntl
import json
import statistics
import subprocess
import sys
from pathlib import Path

from spark_vision import GPU_LOCK, LAB_URL, SPRINT, recover, run_bench, write_receipt
from vision_trial import TEXT_PROMPT, chat, flush


RELEASES = ("v1.0.0", "v1.1.0", "v1.1.1", "v1.2.0")
SLOVAK_TOPICS = (
    "ako dobrovoľníci opravujú starý vodný mlyn a otvárajú ho pre školy",
    "ako sa mení bežný deň v meste po zavedení nočnej električky",
    "ako rodina pripravuje malú záhradu na nepravidelné dažde",
    "ako miestne múzeum získava a eviduje predmety z bývalej továrne",
    "ako zdravotnícky tím organizuje očkovací deň na vidieku",
    "ako remeselníci rekonštruujú drevený most bez prerušenia dopravy",
    "ako funguje zimná služba na horských cestách a jej vybavenie",
    "ako knihovníci udržujú digitálny archív miestnych novín",
    "ako mestský trh kontroluje pôvod výrobkov a čerstvosť tovaru",
    "ako mladí ornitológovia počítajú vtáctvo počas jarnej migrácie",
)
TEB = Path.home() / ".local/bin/tool-eval-bench"
MODEL = "RadixArk/Qwen3.8-Flash-Next-NVFP4"


def worker(trial):
    version = subprocess.check_output([TEB, "--version"], text=True).strip()
    if not version.startswith("tool-eval-bench 3.1."):
        raise ValueError(f"Unexpected tool-eval-bench version: {version}")
    result = {"tool_eval_bench": version, "decode": {}}
    for index, topic in enumerate(("English", *SLOVAK_TOPICS)):
        name = "en" if index == 0 else f"sk-{index:02d}"
        prompt = TEXT_PROMPT if index == 0 else (
            f"Napíš po slovensky podrobnú reportáž o tom, {topic}. "
            "Napíš najmenej 1 000 slov v súvislom texte s konkrétnymi príkladmi. "
            "Začni priamo reportážou."
        )
        rates = []
        for _ in range(3):
            flush(LAB_URL)
            _, data = chat(LAB_URL, prompt, 512)
            if data["completion_tokens"] != 512 or "decode_tok_s" not in data:
                raise RuntimeError(f"{name} did not produce 512 timed tokens")
            rates.append(data["decode_tok_s"])
        result["decode"][name] = {"tok_s": rates, "median": statistics.median(rates)}
    result["english_tok_s"] = result["decode"]["en"]["median"]
    result["slovak_tok_s"] = statistics.median(result["decode"][f"sk-{i:02d}"]["median"] for i in range(1, 11))
    write_receipt(trial / "decode.json", result)

    suites = {}
    for name, mode in (("full", "--hardmode"), ("hard", "--hardmode-only")):
        report = trial / f"teb-{name}.json"
        flush(LAB_URL)
        command = [
            str(TEB), "--model", MODEL, "--base-url", LAB_URL,
            "--no-think", "--seed", "42", "--trials", "3", mode,
            "--json-file", str(report), "--output-dir", str(trial / f"reports-{name}"),
        ]
        with (trial / f"teb-{name}.log").open("xb") as output:
            proc = subprocess.run(command, cwd=trial, stdout=output, stderr=subprocess.STDOUT)
        if not report.is_file():
            raise RuntimeError(f"missing tool-eval report for {name}")
        scored = json.loads(report.read_text())
        safety_passed = scored.get("safety_gate", {}).get("passed")
        if proc.returncode != 0 and not (proc.returncode == 2 and safety_passed is False):
            raise RuntimeError(f"tool-eval failed for {name} (exit {proc.returncode})")
        aggregate = scored["trial_statistics"]
        suites[name] = {
            "median": aggregate["final_score_median"],
            "mean": aggregate["final_score_mean"],
            "stddev": aggregate["final_score_stddev"],
            "ci95": aggregate["final_score_ci95"],
            "safety_gate_passed": safety_passed,
        }
    write_receipt(trial / "teb-summary.json", suites)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "recover", "worker"])
    parser.add_argument("release", choices=RELEASES)
    parser.add_argument("repeat", type=int, choices=[1, 2, 3])
    args = parser.parse_args()
    name = f"forum-throughput-{args.release}-{args.repeat}"
    trial = SPRINT / "receipts" / name
    if args.action == "worker":
        return worker(trial)
    with GPU_LOCK.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "run":
            try:
                return run_bench(
                    name, trial, image=f"hibana-flashnext-vision:forum-{args.release}",
                    settings={"PROFILE": "throughput", "PARALLEL": "8", "HIBANA_DRAFT_VOCAB": "0"},
                    recipe=SPRINT / "releases" / args.release,
                    worker=[sys.executable, "-B", __file__, "worker", args.release, str(args.repeat)],
                )
            finally:
                recover(name, trial)
        recover(name, trial)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
