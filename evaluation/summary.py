"""Read-only consumption of evaluation data. Writes new statistical reports."""

import csv
import json
import sys
from pathlib import Path

import numpy as np


def summarize(root):
    samples = []
    for p in sorted(root.glob("worker-*.jsonl")):
        for line in p.open(encoding="utf-8"):
            row = json.loads(line)
            row["worker"] = p.stem
            samples.append(row)
    result = {}
    with (root / "metrics.csv").open("x", encoding="utf-8", newline="\n") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["worker", "index", "group", "accepted", "reason", "metrics"])
        for row in samples:
            out.writerow(
                [
                    row["worker"],
                    row["n"],
                    row["group"],
                    row.get("ok"),
                    row.get("why"),
                    row.get("metrics"),
                ]
            )
    for name in sorted({x["group"] for x in samples}):
        subset = [r for r in samples if r["group"] == name]
        ok = [r for r in subset if r.get("ok")]
        summary = dict(total=len(subset), passed=len(ok), excluded=name == "excluded")
        result[name] = summary
        if not ok:
            continue
        metrics = np.array([r["metrics"] for r in ok]).reshape(len(ok), -1)
        labels = (
            ["mm", "degrees", "jacobian_ratio", "condition", "fk_delta"]
            if name.startswith("fk")
            else [s + x for s in "LR" for x in ["_mm", "_deg", "_port_mm"]]
        )
        for k, label in enumerate(labels):
            vals = metrics[:, k]
            worst = ok[np.argmax(vals)]
            summary[label] = dict(
                min=vals.min(),
                mean=vals.mean(),
                std=vals.std(),
                P50_P95_P99=np.percentile(vals, [50, 95, 99]).tolist(),
                max=vals.max(),
                worker=worst["worker"],
                n=worst["n"],
            )
    (root / "summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8", newline="\n"
    )
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
