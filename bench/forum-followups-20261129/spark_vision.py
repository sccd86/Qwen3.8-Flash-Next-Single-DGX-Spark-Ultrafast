"""Run and recover one fixed-cap vision trial on the study Spark."""
import argparse
import fcntl
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vision_trial import request


SPRINT = Path.home() / "experiments/forum-followups-20261129"
STOCK_NAME = "hibana-flashnext"
STOCK_IMAGE = "hibana-flashnext-vision:d474b74d-v7"
STOCK_PATH = Path.home() / "experiments/hibana-flashnext-fast"
IMAGE = "hibana-flashnext-vision:d474b74d-v8"
FLOOR_KIB = 12 * 1024**2
LAB_PORT = 18889
LAB_URL = f"http://127.0.0.1:{LAB_PORT}"
GATEWAY_URL = "http://127.0.0.1:30002"
GPU_LOCK = Path.home() / "exp-hibana-speed/gpu.lock"


def available_kib():
    return int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                    if line.startswith("MemAvailable:")))


def container(name):
    return subprocess.run(
        ["docker", "inspect", "--format", "{{.State.Status}}", name],
        text=True, capture_output=True, check=False, timeout=10,
    ).stdout.strip()


def stop(name):
    if container(name) == "running":
        subprocess.run(["docker", "stop", "--time", "10", name], check=True, timeout=25, stdout=subprocess.DEVNULL)


def ready():
    try:
        with urllib.request.urlopen(LAB_URL + "/health", timeout=2) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


def write_receipt(path, payload):
    with path.open("x") as receipt:
        json.dump(payload, receipt, indent=2)
        receipt.write("\n")


def launch(name, trial, *, image, settings, recipe, server, torch_cache=None):
    cache = Path.home() / ".cache"
    (trial / "ssd").mkdir(mode=0o700)
    env = {
        "PROFILE": "fast", "TUNING": "v1.1", "PROPOSER": "mtp",
        "CONTEXT": "262144", "HOST": "127.0.0.1", "PORT": str(LAB_PORT),
        "HIBANA_VISION": "1", "HOST_FLOOR_GIB": "12",
        "HIBANA_HF_CACHE": "/hf", "HF_HUB_OFFLINE": "1", "HIBANA_RESULTS": "/data",
        "HIBANA_SSD_DIR": "/bench-ssd", **settings,
    }
    mounts = {
        recipe / "tools/serve.sh": ("/serve.sh", True),
        cache / "huggingface": ("/hf", True),
        cache / "hibana-flashnext": ("/data", False),
        cache / "hibana-flashnext/kernels": ("/root/.cache", False),
        trial / "ssd": ("/bench-ssd", False),
    }
    if server is not None:
        mounts[server] = ("/opt/hibana/hibana/api/server.py", True)
    if torch_cache is not None:
        mounts[torch_cache] = ("/root/.cache/torch_extensions", False)
    args = ["docker", "run", "-d", "--name", name, "--init", "--gpus", "all",
            "--network", "host", "--ipc", "host", "--ulimit", "memlock=-1", "--ulimit", "stack=67108864"]
    for key, value in env.items():
        args += ["--env", f"{key}={value}"]
    for source, (target, readonly) in mounts.items():
        args += ["--mount", f"type=bind,source={source},target={target}" + (",readonly" if readonly else "")]
    return subprocess.Popen([*args, "--entrypoint", "bash", image, "/serve.sh"],
                            stdout=subprocess.DEVNULL)


def guard(name, available):
    if available < FLOOR_KIB or container(STOCK_NAME) == "running":
        subprocess.run(["docker", "kill", name], capture_output=True, timeout=20)
        if available < FLOOR_KIB:
            raise RuntimeError("Available memory crossed the 12 GiB floor")
        raise RuntimeError("The gateway started stock v7 during the lab trial")


def run_bench(name, trial, *, image, settings, recipe, worker, server=None):
    receipt = {"image": image, "settings": settings, "memory_floor_kib": FLOOR_KIB}
    low = available_kib()
    child = None
    try:
        if low < FLOOR_KIB or container(name) or ready():
            raise RuntimeError("Lab preflight requires the memory floor and an unused instance name and port")
        write_receipt(trial / "claimed.json", {"container": name})
        stop(STOCK_NAME)
        child = launch(name, trial, image=image, settings=settings, recipe=recipe, server=server)
        deadline = time.monotonic() + 360
        while time.monotonic() < deadline:
            available = available_kib()
            low = min(low, available)
            guard(name, available)
            if child.poll() not in (0, None) or container(name) in {"exited", "dead"}:
                raise RuntimeError("Lab server exited before readiness")
            if ready():
                break
            time.sleep(0.5)
        else:
            raise RuntimeError("Lab server did not reach readiness")

        with (trial / "memory.tsv").open("x", buffering=1) as samples:
            samples.write("unix_time\tavailable_kib\n")
            child = subprocess.Popen(worker)
            next_docker_check = 0.0
            while child.poll() is None:
                available = available_kib()
                low = min(low, available)
                samples.write(f"{time.time():.3f}\t{available}\n")
                if available < FLOOR_KIB or time.monotonic() >= next_docker_check:
                    guard(name, available)
                    next_docker_check = time.monotonic() + 2
                time.sleep(0.1)
        receipt["exit_code"] = child.returncode
        return child.returncode
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        receipt["error"] = str(error)
        return 1
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=15)
        receipt["minimum_available_kib"] = low
        receipt["mem_total_kib"] = int(Path("/proc/meminfo").read_text().splitlines()[0].split()[1])
        write_receipt(trial / "trial.json", receipt)


def recover(name, trial):
    if not (trial / "claimed.json").exists() or (trial / "restoration.json").exists():
        return
    stop(name)
    body = {
        "model": "qwen3.8-flash-next-hibana-fast", "temperature": 0,
        "max_tokens": 12, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": "Reply with OK."}],
    }
    def gateway():
        with urllib.request.urlopen(request(GATEWAY_URL, "/v1/chat/completions", body), timeout=360) as response:
            text = json.load(response)["choices"][0]["message"]["content"]
            if response.status != 200 or not text or not text.strip():
                raise RuntimeError("Gateway did not return text after restoring stock v7")
            return response.status

    # The existing gateway launcher restores its own Compose network and service.
    with ThreadPoolExecutor(max_workers=1) as pool:
        reply = pool.submit(gateway)
        lowest = available_kib()
        while not reply.done():
            lowest = min(lowest, available_kib())
            if lowest < FLOOR_KIB:
                stop(STOCK_NAME)
                raise RuntimeError("Stock restore crossed the 12 GiB memory floor")
            time.sleep(0.5)
        status = reply.result()
    inspect = subprocess.check_output(["docker", "inspect", STOCK_NAME], text=True, timeout=10)
    cfg = json.loads(inspect)[0]["Config"]
    files = cfg["Labels"]["com.docker.compose.project.config_files"].split(",")
    expected = [str(STOCK_PATH / file) for file in ("compose.yaml", "vision-enabled.yml")]
    if cfg["Image"] != STOCK_IMAGE or files != expected:
        raise RuntimeError("Gateway started a different stack than stock v7")
    write_receipt(trial / "restoration.json", {
        "http": status, "text_returned": True, "image": cfg["Image"],
        "compose_files": files, "minimum_available_kib": lowest,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "recover"])
    parser.add_argument("cap", choices=["1mp", "4mp"])
    args = parser.parse_args()
    name = f"forum-vision-{args.cap}"
    trial = SPRINT / "receipts" / name
    with GPU_LOCK.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "run":
            try:
                cap = {"1mp": 1024**2, "4mp": 2048**2}[args.cap]
                return run_bench(
                    name, trial, image=IMAGE, settings={"VISION_MAX_PIXELS": str(cap)},
                    recipe=SPRINT / "recipe", server=SPRINT / "bench-server.py",
                    worker=[sys.executable, "-B", str(SPRINT / "vision_trial.py"), "run", LAB_URL,
                            str(SPRINT / "corpora/inputs-v2"), str(trial / "requests.jsonl")],
                )
            finally:
                recover(name, trial)
        recover(name, trial)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
