"""Re-run largest-error motion targets through the live solver and save per-step feedback."""

import json
import sys
import time
from pathlib import Path
import numpy as np
from .run import Backend, trial


def replay(root):
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    dst = root / ("replay-" + str(time.time_ns()))
    dst.mkdir()
    b = Backend()
    seen = set()
    for i, active in enumerate([(True, False), (False, True), (True, True)]):
        group = "motion" + str(i)
        for label, metric in summary[group].items():
            if not isinstance(metric, dict):
                continue
            key = (group, metric["worker"], metric["n"])
            if key in seen:
                continue
            seen.add(key)
            with (root / (key[1] + ".jsonl")).open(encoding="utf-8") as f:
                row = next(
                    d
                    for d in map(json.loads, f)
                    if d["group"] == group and d["n"] == key[2]
                )
            trace = []
            metrics = trial(
                b,
                active,
                np.array(row["targets"]),
                np.array(row["witness"])[:, 10],
                trace=trace,
            )
            print(key, label, len(trace), metrics, flush=True)
            name = "-".join(map(str, key))
            (dst / (name + ".json")).write_text(
                json.dumps(dict(metrics=metrics, trace=trace)),
                encoding="utf-8",
                newline="\n",
            )


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
