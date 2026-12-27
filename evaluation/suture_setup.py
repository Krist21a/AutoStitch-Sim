"""Resolve a recording's installation and task independently of sensor axes."""

import json

from simulation.mounts import CONFIGS, REFERENCE, layout


class Setup:
    def __init__(self, folder):
        data = json.loads((folder / "setup.json").read_text())
        self.mounting = data.get("mounting", REFERENCE)
        self.config = CONFIGS[self.mounting]
        self.sites = layout(self.mounting)[1]
        if tuple(data.get("sites", self.sites)) != self.sites:
            raise ValueError("Recorded ports disagree with installation")
        self.driver = "LR".index(data.get("driver", "R"))
        self.receiver = 1 - self.driver
        self.entry = self.sites[self.driver]
        self.D = "LR"[self.driver]
        self.R = "LR"[self.receiver]
        self.native = [
            "UR5" if k == 0 else "UR5e"
            for k in (self.sites.index(1), self.sites.index(0))
        ]

    def bench(self):
        from simulation.suture import LeftDriveBench, PadBench

        return (PadBench if self.driver else LeftDriveBench)(self.config)


def show_line(b, row):
    if b.thread is not None:
        import numpy as np

        b.thread.line = np.array(row["filament_m"])
    b.draw_material()


def opposite_role(phase):
    """Swap only the operator suffix. Preserve words such as Receive."""
    action, side = phase.rsplit(" ", 1)
    return action + " " + {"L": "R", "R": "L"}.get(side, side)
