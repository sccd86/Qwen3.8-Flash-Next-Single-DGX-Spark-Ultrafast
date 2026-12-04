"""Exercise the patched lock probe on the Spark's lab filesystem."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def available_kib():
    rows = Path("/proc/meminfo").read_text().splitlines()
    return int(next(row.split()[1] for row in rows if row.startswith("MemAvailable:")))


def exercise(source, scratch):
    memory = []

    def probe(path):
        available = available_kib()
        memory.append(available)
        if available < 12 * 1024**2:
            raise RuntimeError("Available memory fell below 12 GiB during the probe")
        result = subprocess.run(
            [sys.executable, "-B", str(source), str(path)],
            capture_output=True, text=True, timeout=5,
        )
        return result.returncode, result.stdout.strip()

    with tempfile.TemporaryDirectory(prefix="file-baton-fixture-", dir=scratch) as folder:
        extension = Path(folder) / "hibana_hyper_mix_v2_fixture"
        extension.mkdir()
        baton = extension / "lock"
        baton.touch()
        inode = baton.stat().st_ino
        with baton.open("rb"):
            assert probe(baton) == (75, "")
            assert baton.stat().st_ino == inode
        status, event = probe(baton)
        assert status == 0 and not baton.exists()
        assert event == f"torch extension {extension.name}: removed abandoned lock"
        assert probe(baton) == (0, "")

        baton.write_text("unexpected content")
        assert probe(baton)[0] != 0 and baton.read_text() == "unexpected content"
        baton.unlink()

        sibling = extension / "existing"
        sibling.touch()
        os.link(sibling, baton)
        assert probe(baton)[0] != 0 and baton.stat().st_ino == sibling.stat().st_ino
        baton.unlink()

        baton.symlink_to(sibling)
        assert probe(baton)[0] != 0 and baton.is_symlink() and sibling.is_file()

    return {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "held_baton_kept": True,
        "released_baton_removed": True,
        "absent_baton_is_noop": True,
        "nonempty_baton_kept": True,
        "hard_link_kept": True,
        "symbolic_link_kept": True,
        "logged_removal": event,
        "minimum_available_kib": min(memory),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    print(json.dumps(exercise(args.source.resolve(), args.scratch), indent=2))
