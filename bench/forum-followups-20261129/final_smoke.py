"""Check the uninstrumented final image, then smoke test each request type."""
import argparse
import fcntl
import hashlib
import runpy
import subprocess
import sys

from spark_vision import GPU_LOCK, LAB_URL, SPRINT, recover, run_bench, write_receipt


def worker(name, recipe, trial):
    official_check = recipe / "tools/check.py"
    image_id = subprocess.check_output(["docker", "inspect", "--format", "{{.Image}}", name], text=True).strip()
    check_log = trial / "tools-check.log"
    with check_log.open("xb") as log:
        result = subprocess.run([sys.executable, "-B", str(official_check), "--url", LAB_URL],
                                stdout=log, stderr=subprocess.STDOUT)
    tests = runpy.run_path(str(official_check))
    server = tests["Server"](LAB_URL, "Qwen3.8-Flash-Next")
    smoke = {}
    for name, function in (("text", "alias"), ("image", "image_input"), ("tool_call", "tool_call")):
        passed, _ = tests[function](server)
        smoke[name] = bool(passed)
    log_bytes = check_log.read_bytes()
    checks = {}
    for line in log_bytes.decode(errors="replace").splitlines():
        if line[:4] in {"ok  ", "FAIL", "skip"} and line[4:6] == "  ":
            checks[line[6:26].strip()] = line[:4].strip()
    write_receipt(trial / "smoke.json", {
        "image_id": image_id,
        "tools_check_sha256": hashlib.sha256(official_check.read_bytes()).hexdigest(),
        "tools_check_log_sha256": hashlib.sha256(log_bytes).hexdigest(),
        "tools_check_exit": result.returncode,
        "tools_check_results": checks,
        "smoke": smoke,
    })
    return int(bool(result.returncode or not all(smoke.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "recover", "worker"])
    parser.add_argument("tag")
    parser.add_argument("recipe")
    args = parser.parse_args()
    if not args.tag.startswith("d474b74d-v") or not args.recipe.startswith("recipe-v") or "/" in args.recipe:
        parser.error("choose a study image tag and recipe directory")
    name = f"forum-final-smoke-{args.tag}"
    trial = SPRINT / "receipts" / name
    recipe = SPRINT / args.recipe
    if args.action == "worker":
        raise SystemExit(worker(name, recipe, trial))
    with GPU_LOCK.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "run":
            try:
                raise SystemExit(run_bench(
                    name, trial, image=f"hibana-flashnext-vision:{args.tag}", settings={}, recipe=recipe,
                    worker=[sys.executable, "-B", __file__, "worker", args.tag, args.recipe],
                ))
            finally:
                recover(name, trial)
        else:
            recover(name, trial)
