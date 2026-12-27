"""Resolve a recording's installation and task independently of sensor axes."""

import json

from simulation.mounts import CONFIGS, INSTALLED, REFERENCE, layout


class Setup:
    def __init__(self, folder):
        data = json.loads((folder / "setup.json").read_text(encoding="utf-8"))
        self.mounting = data.get("mounting", REFERENCE)
        self.config = CONFIGS[self.mounting]
        self.pad = data.get("pad", "original")
        if self.pad not in ("original", "matched", "flex"):
            raise ValueError("Unknown S7 pad")
        if self.pad != "original":
            from simulation.flexpad import parameters

            if data.get("flex") != parameters():
                raise ValueError("Recorded flex parameters differ from configuration")
        self.finishing = data.get("finishing", False)
        self.layout = data.get("layout", "original")
        if self.layout not in ("original", "upright"):
            raise ValueError("Unknown recorded S7 layout")
        arms, self.sites = layout(self.mounting)
        if self.layout == "upright":
            if self.mounting != INSTALLED:
                raise ValueError("Upright layout requires installed arms")
            import yaml

            from simulation.sources import ROOT

            fixture = yaml.safe_load(
                (ROOT / "configs/upright.yaml").read_text(encoding="utf-8")
            )
            if data.get("fixture") != fixture:
                raise ValueError("Recorded upright fixture differs from configuration")
            self.ports = [fixture["arms"][s]["port_m"] for s in "LR"]
            if data.get("ports_m") != self.ports:
                raise ValueError("Recorded upright ports disagree with fixture")
        else:
            self.ports = [spec["scene_port_m"] for spec in arms.values()]
            if data.get("ports_m", self.ports) != self.ports:
                raise ValueError("Recorded ports disagree with installation")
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

    def robot(self):
        """Rebuild just the arm and pad geometry for independent joint replay."""
        from simulation.backend import Backend
        from simulation.upright import UprightBench

        if self.finishing:
            return self.bench()
        return (UprightBench if self.layout == "upright" else Backend)(self.config)

    def bench(self):
        from simulation.suture import LeftDriveBench, PadBench

        return (PadBench if self.driver else LeftDriveBench)(
            self.config, layout=self.layout, pad=self.pad, finishing=self.finishing
        )


def show_line(b, row):
    if b.thread is not None:
        import numpy as np

        b.thread.line = np.array(row["filament_m"])
    if getattr(b, "skin", None) is not None:
        b.skin.update(b.pad.soft)
    b.draw_material()


def opposite_role(phase):
    """Swap only the operator suffix. Preserve words such as Receive."""
    action, side = phase.rsplit(" ", 1)
    return action + " " + {"L": "R", "R": "L"}.get(side, side)
