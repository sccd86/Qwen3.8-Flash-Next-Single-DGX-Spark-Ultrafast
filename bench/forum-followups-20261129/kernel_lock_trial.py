"""Interrupt and restart the actual Hibana CUDA extension in an isolated cache."""
import argparse
import fcntl
import json
import re
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from spark_vision import (
    FLOOR_KIB, GPU_LOCK, LAB_URL, SPRINT, STOCK_NAME, available_kib, container, guard,
    launch, ready, recover, stop, write_receipt,
)
from vision_trial import request


IMAGE = "hibana-flashnext-vision:d474b74d-v12"
FIRST = "forum-kernel-interrupted"
RETRY = "forum-kernel-restart"
TRIAL = SPRINT / "receipts/forum-kernel-lock"
COMPILERS = {"nvcc", "cc1plus", "cicc", "ptxas"}
LEGACY_LOAD = """
from hashlib import sha256
from hibana.kernels.hyper_mix_cuda import _SRC_V2
from torch.utils.cpp_extension import load
rev = sha256(_SRC_V2.read_bytes()).hexdigest()[:16]
load(name=f'hibana_hyper_mix_v2_{rev}', sources=[str(_SRC_V2)],
     extra_cuda_cflags=['-O3', '--use_fast_math'], verbose=True)
"""

PAUSE_COMPILER = """
import json
import os
from pathlib import Path
import signal
import sys

paused = set()
for comm in Path("/proc").glob("[0-9]*/comm"):
    try:
        name = comm.read_text().strip()
        if name in sys.argv[1:]:
            os.kill(int(comm.parent.name), signal.SIGSTOP)
            paused.add(name)
    except (FileNotFoundError, ProcessLookupError):
        continue
if not paused:
    raise RuntimeError("No live compiler could be held for the lock probe")
print(json.dumps(sorted(paused)))
"""


def docker_args(cache):
    return ["--network", "none", "--gpus", "all", "--mount", f"type=bind,source={cache},target=/root/.cache",
            "--env", "MAX_JOBS=1", "--env", "TORCH_CUDA_ARCH_LIST=12.1a", "--entrypoint", "python"]


def launch_legacy(name, cache):
    subprocess.run(["docker", "run", "-d", "--name", name, *docker_args(cache), IMAGE, "-B", "-c", LEGACY_LOAD],
                   check=True, timeout=30, stdout=subprocess.DEVNULL)


def wait_for_compile(cache, result):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        available = available_kib()
        result["minimum_available_kib"] = min(result["minimum_available_kib"], available)
        guard(FIRST, available)
        locks = list(cache.glob("torch_extensions/*/hibana_hyper_mix_v2_*/lock"))
        process = subprocess.run(["docker", "top", FIRST, "-eo", "pid,comm"], text=True, capture_output=True, timeout=10)
        compilers = [
            fields[1] for line in process.stdout.splitlines()
            if len(fields := line.split(maxsplit=1)) == 2 and fields[0].isdigit() and fields[1] in COMPILERS
        ]
        if len(locks) == 1 and compilers:
            return locks[0], sorted(set(x.strip() for x in compilers))
        if container(FIRST) in {"dead", "exited"}:
            raise RuntimeError("Original build exited before it could be interrupted")
        time.sleep(0.2)
    raise RuntimeError("Did not observe the compiler running and holding its lock")


def restart_server(cache, result):
    start = launch(RETRY, TRIAL, image=IMAGE, settings={"MAX_JOBS": "1"},
                   recipe=SPRINT / "recipe-v12", server=None, torch_cache=cache / "torch_extensions")
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        available = available_kib()
        result["minimum_available_kib"] = min(result["minimum_available_kib"], available)
        guard(RETRY, available)
        if start.poll() not in (0, None) or container(RETRY) in {"dead", "exited"}:
            raise RuntimeError("Restarted server exited before readiness")
        if ready():
            break
        time.sleep(0.5)
    else:
        raise RuntimeError("Restarted server did not reach readiness")

    payload = {
        "model": "flashnext", "temperature": 0, "max_tokens": 12,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": "Reply with OK."}],
    }
    def check_text():
        with urllib.request.urlopen(request(LAB_URL, "/v1/chat/completions", payload), timeout=20) as response:
            text = json.load(response)["choices"][0]["message"]["content"]
            if response.status != 200 or not text or not text.strip():
                raise RuntimeError("Restarted server did not return text")
            return response.status

    with ThreadPoolExecutor(max_workers=1) as pool:
        reply = pool.submit(check_text)
        while not reply.done():
            available = available_kib()
            result["minimum_available_kib"] = min(result["minimum_available_kib"], available)
            guard(RETRY, available)
            time.sleep(0.2)
        result.update(restart_http=reply.result(), restart_text_returned=True)


def run():
    cache = TRIAL / "cache"
    cache.mkdir(mode=0o700)
    result = {"image": IMAGE, "memory_floor_kib": FLOOR_KIB, "minimum_available_kib": available_kib()}
    if result["minimum_available_kib"] < FLOOR_KIB or container(FIRST) or container(RETRY) or ready():
        raise RuntimeError("Kernel trial needs unused names and memory above the floor")
    write_receipt(TRIAL / "claimed.json", {"container": FIRST})
    try:
        stop(STOCK_NAME)
        launch_legacy(FIRST, cache)
        lock, processors = wait_for_compile(cache, result)
        inode = lock.stat().st_ino
        extension = lock.parent.name
        assert re.fullmatch(r"hibana_hyper_mix_v2_[0-9a-f]{16}", extension)
        container_path = Path("/root/.cache") / lock.relative_to(cache)
        try:
            # Hold only the compiler children in this isolated container. Their
            # parent keeps the original baton open during the competing probe.
            paused = json.loads(subprocess.check_output(
                ["docker", "exec", FIRST, "python", "-B", "-c", PAUSE_COMPILER, *sorted(COMPILERS)],
                text=True, timeout=10,
            ))
            result.update(extension=extension, compilers_observed=processors, compilers_held=paused)
            busy = subprocess.run(["docker", "run", "--rm", *docker_args(cache), IMAGE, "-B", "-m",
                                   "hibana.kernels.jit", str(container_path)], capture_output=True, timeout=20)
            if busy.returncode != 75 or lock.stat().st_ino != inode:
                raise RuntimeError("Live compiler lock was not preserved by the lease check")
            result["live_lock_preserved"] = True
        finally:
            if container(FIRST) == "running":
                subprocess.run(["docker", "kill", FIRST], check=True, timeout=20, stdout=subprocess.DEVNULL)
        first_status = subprocess.check_output(["docker", "inspect", "--format", "{{.State.ExitCode}}", FIRST], text=True)
        if lock.stat().st_ino != inode or container(FIRST) != "exited" or first_status.strip() != "137":
            raise RuntimeError("Interrupted compiler did not leave the original lock behind")
        result.update(abandoned_baton_inode=inode, interrupted_exit_code=137)
        restart_server(cache, result)
        logs = subprocess.check_output(["docker", "logs", RETRY], stderr=subprocess.STDOUT, text=True)
        keys = (f"torch extension {extension}: checking build cache",
                f"torch extension {extension}: removed abandoned lock")
        if not all(key in logs for key in keys) or lock.exists() or not (lock.parent / (extension + ".so")).is_file():
            raise RuntimeError("Restarted build lacks recovered library or lock-removal evidence")
        result.update(log_lines=list(keys), rebuilt_library=True)
        return 0
    finally:
        write_receipt(TRIAL / "kernel-lock.json", result)


def restore():
    if (TRIAL / "claimed.json").exists():
        stop(RETRY)
        recover(FIRST, TRIAL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "recover"])
    parser.add_argument("attempt", nargs="?", type=int, default=1)
    args = parser.parse_args()
    if args.attempt < 1:
        parser.error("attempt must be at least one")
    if args.attempt > 1:
        suffix = f"-{args.attempt}"
        FIRST += suffix
        RETRY += suffix
        TRIAL = TRIAL.with_name(TRIAL.name + suffix)
    with GPU_LOCK.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "run":
            try:
                raise SystemExit(run())
            finally:
                restore()
        else:
            restore()
