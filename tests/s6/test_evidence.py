import json
from types import SimpleNamespace

import numpy as np

from evaluation.audit import audit
from teleoperation.stitch import Stitch
from teleoperation.transfer import Goal


def test_audit_rejects_interrupted_load(tmp_path):
    """Identical terminal condition and hand-off order, one unsupported frame."""
    (tmp_path / "setup.json").write_text("{}")
    steps = (
        [(1, 1, 0, 0)] * 11 + [(1, 1, 1, 1)] * 10 + [(0, 0, 1, 1)] * 10 + [(0, 0, 0, 0)]
    )
    (tmp_path / "result.json").write_text(
        json.dumps(dict(stage="s3", ticks=len(steps), complete=True))
    )

    def write():
        with (tmp_path / "steps.jsonl").open("w") as f:
            for j, loads in enumerate(steps):
                last = j == len(steps) - 1
                print(
                    json.dumps(
                        dict(
                            step=j,
                            load_n=loads,
                            rcm_mm=[0.0, 0.0],
                            gap_mm=4.0,
                            msg="",
                            fault="",
                            support=["saddle0"] if last else [],
                            phase="Done" if last else "Moving",
                        )
                    ),
                    file=f,
                )

    write()
    assert audit(tmp_path)["passed"]
    steps[10] = (1, 0, 0, 1)
    write()
    result = audit(tmp_path)
    assert not result["passed"] and result["interrupted_ticks"] == 1


def test_slow_receiving_velocity():
    t = Stitch.__new__(Stitch)
    t.index = 0
    t.fault = ""
    t.curves = {}
    t.b = SimpleNamespace(
        needle=SimpleNamespace(load=np.zeros(4)), experiment={"grasp_y_m": 0.0073}
    )
    pose = np.tile(np.eye(4), (2, 1, 1))
    t.plan = [Goal("Receive", pose, np.array([0.105, 0.105]), "LR")]
    q = np.zeros((2, 11))
    q[:, 10] = [0.105, 0.32]
    v, arrived = t.guided_command(pose, q, 1)
    assert not arrived and v[1, 6] < 0
    assert abs(v[1, 6] * 0.0073 / 2) <= 0.00015 + 1e-12
    assert abs(t.guided_command(pose, q, 2)[0][1, 6]) > abs(v[1, 6])
