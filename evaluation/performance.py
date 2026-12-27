import json
import sys
from pathlib import Path

import numpy as np


def summarize(path):
    frames = np.load(path / "frames.npy")
    data = [json.loads(l) for l in (path / "events.jsonl").open(encoding="utf-8")]
    input_events = [row for row in data if "keys" in row]
    ticks = [row for row in data if "t" in row]
    sections = []
    for i in range(3):
        start = 62 * i + 2
        end = start + 60
        subset = frames[(frames[:, 0] >= start) & (frames[:, 0] < end)]
        if len(subset) < 2:
            continue
        times = np.diff(subset[:, 0]) * 1000
        events = [r for r in ticks if start <= r["t"] < end]
        jitter = np.abs(np.array([r["dt"] for r in events]) * 1000 - 10)
        latencies = []
        stop = []
        for key in input_events:
            t = key["input_s"]
            if not start <= t < end:
                continue
            subsequent = [e for e in events if t <= e["t"] < t + 0.5]
            if not subsequent:
                continue
            for point in subsequent:
                if bool(key["keys"]) == (np.max(np.abs(point["cmd"])) > 1e-5):
                    if key["keys"]:
                        visible = subset[subset[:, 1] >= point["sim"] - 1e-9]
                        if len(visible):
                            latencies.append((visible[0, 0] - t) * 1000)
                    else:
                        stop.append(
                            [
                                (point["t"] - t) * 1000,
                                float(
                                    np.linalg.norm(
                                        np.array(point["actual"][0])
                                        - subsequent[0]["actual"][0]
                                    )
                                    * 1e3
                                ),
                            ]
                        )
                    break
        sections.append(
            dict(
                view=int(subset[0, 2]),
                debug=bool(subset[0, 3]),
                frames=len(subset),
                seconds=float(subset[-1, 0] - subset[0, 0]),
                frame_ms=np.percentile(times, [50, 95]).tolist(),
                jitter_ms=np.percentile(jitter, [50, 95]).tolist(),
                rtf=(subset[-1, 1] - subset[0, 1]) / (subset[-1, 0] - subset[0, 0]),
                key_to_swap_ms=np.percentile(latencies, [50, 95]).tolist()
                if latencies
                else None,
                brake_max_ms_mm=np.max(stop, axis=0).tolist() if stop else None,
                messages=sorted({r["msg"] for r in events if r["msg"]}),
            )
        )
    return sections


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
