"""Small, local-only evidence index for archived trials."""

import argparse
import subprocess
import time
from pathlib import Path
import json
from simulation.sources import B, ROOT, sha


def save(stage):
    root = ROOT / "runs" / stage
    files = [
        ROOT / "requirements.lock",
        ROOT / "configs/bench.yaml",
        B / "SHA256SUMS",
        B / "calibration/scene_reference.json",
    ]
    files += [p for p in (ROOT / "models/generated").glob("*") if p.is_file()]
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    inventory = {
        str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p.relative_to(B)): sha(p)
        for p in files
    }
    results = {
        str(p.relative_to(root)): sha(p)
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix
        in (".json", ".log", ".jsonl", ".xml", ".npy", ".png", ".csv", ".npz")
    }
    (root / f"index-{time.time_ns()}.json").write_text(
        json.dumps(
            dict(archive_revision=rev, inputs=inventory, records=results), indent=2
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["s0", "s1", "s2"])
    save(p.parse_args().stage)
