"""MuJoCo bench with a preloaded free needle on the original incised pad."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .build import node, vec
from .mounts import INSTALLED
from .needle import Needle, jaw_poses, settings, visual_model
from .pad_plan import ready
from .running_thread import RADIUS, RunningThread
from .transfer import TransferBench
from .wound import Wound, height, line_nodes, rows


class PadBench(TransferBench):
    driver = 1

    def __init__(
        self, config="configs/bench.yaml", *, layout="original", pad="original", finishing=False
    ):
        if pad not in ("original", "matched", "flex"):
            raise ValueError("Unknown pad")
        self.finishing = finishing
        if finishing and (layout != "upright" or pad != "flex"):
            raise ValueError("Finishing requires the upright flex bench")
        self.pad_kind = pad
        self.skin = None
        if layout not in ("original", "upright"):
            raise ValueError("Unknown S7 fixture")
        self.layout = layout
        super().__init__(config)

    def load_model(self, path):
        upright = self.layout == "upright"
        if upright:
            from .upright import bind_ports, configure

            configure(self)
        self.rows = rows()
        self.entry = self.sites[self.driver]
        self.home, preload = ready(
            self.rows[0], self.driver, self.mounting, upright=self if upright else None
        )
        self.experiment = dict(settings(), preload=preload)
        if self.finishing:
            self.experiment["return_tray"] = [.043 if self.entry else -.043,-.474,.585]
        self.needle = Needle(self.experiment)
        root = visual_model(path, self.experiment)
        self.decorate(root)
        if self.pad_kind == "flex":
            from .flexpad import embed_scene

            embed_scene(root, mj.MjModel.from_xml_path(str(path)))
        model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        return bind_ports(self, model) if upright else model

    def decorate(self, root):
        world = root.find("worldbody")
        self.radius = RADIUS if self.mounting == INSTALLED else 0.00014
        self.anchor = self.rows[0] + [0.021 if self.entry else -0.021, -0.012, 0]
        self.anchor[2] = height(self.anchor[:2]) + self.radius
        if self.finishing:
            # Lift the starting cleat before threading so the tail can be
            # approached from both sides. No anchor motion at handover.
            self.anchor[2] += 0.016
            node(world, "geom", name="stand_cleat_post", type="cylinder",
                 size=".00042 .008", pos=vec(self.anchor - [0, 0, .0084]),
                 rgba=".28 .34 .38 1")
        node(
            world,
            "geom",
            name="stand_cleat" if self.finishing else "start_cleat",
            type="cylinder",
            size=".00065 .0004",
            pos=vec(self.anchor),
            rgba=".13 .22 .29 1",
        )
        for i in range(256):
            node(
                world,
                "geom",
                name=f"strand{i}",
                type="capsule",
                size=vec([self.radius, 0.001]),
                pos="0 0 -1",
                rgba=".025 .075 .22 1",
            )
        for i in range(12):
            node(
                world,
                "geom",
                name=f"hole{i}",
                type="sphere",
                size=".00038",
                pos="0 0 -1",
                rgba=".34 .095 .073 1",
            )

    def reset(self):
        mj.mj_resetData(self.m, self.d)
        self.set(self.home)
        if not self.valid(self.home) or self.distance()[0] < self.cfg["margin_m"]:
            raise ValueError("Preload clearance: " + str(self.distance()))
        self.needle.reset()
        self.needle.last = jaw_poses(self)
        self.needle.advance(self.needle.last, 0.01)
        if self.layout == "upright" and self.contacts.tolist() != [
            self.driver == 0,
            self.driver == 1,
        ]:
            raise ValueError("Preload did not establish a two-leaf grasp")
        self.show_needle()
        if self.pad_kind == "flex":
            from .flexpad import FlexWound, PadSkin

            self.pad = FlexWound()
            if self.skin is None:
                self.skin = PadSkin(self.m, self.pad.soft)
            self.skin.update(self.pad.soft)
        elif self.pad_kind == "matched":
            from .flexpad import FixedCutWound

            self.pad = FixedCutWound()
        else:
            self.pad = Wound()
        self.pad.step(self.needle.pose, 0.01)
        self.thread = RunningThread(self) if self.mounting == INSTALLED else None
        self.strands = np.array([self.m.geom(f"strand{i}").id for i in range(256)])
        self.holes = np.array([self.m.geom(f"hole{i}").id for i in range(12)])
        self.draw_material()

    def check_increment(self, q, dq):
        reason = super().check_increment(q, dq)
        if not reason and self.finishing:
            slide = q[:, 6] + self.m.opt.timestep * dq[:, 6]
            if np.any(slide > 0.154) or (self.entry == 0 and np.any(slide < 0.005)):
                return "carriage guide"
        return reason

    def advance_task(self, dt):
        if dt > 1.0e-9:
            n = self.needle
            load = self.pad.load.copy()
            load[3:] += np.cross(n.pose[:3] - n.d.body("wire").xipos, load[:3])
            n.d.xfrc_applied[n.m.body("wire").id] = load
        super().advance_task(dt)
        if dt > 1.0e-9:
            self.pad.step(self.needle.pose, dt)
            if self.skin is not None:
                self.skin.update(self.pad.soft)
            if self.thread is not None:
                self.thread.step(self, dt)
        self.draw_material()

    def draw_material(self):
        self.line = p = (
            self.thread.line
            if self.thread is not None
            else line_nodes(self.pad, self.anchor, self.radius)
        )
        ids = self.strands[: len(p) - 1]
        if len(p) - 1 > len(ids) or len(self.pad.tip) > len(self.holes):
            raise ValueError("Unexpected suture length or extra puncture")
        self.d.geom_xpos[ids] = (p[1:] + p[:-1]) * 0.5
        self.d.geom_xpos[self.strands[len(ids) :], 2] = -1
        if self.pad.tip:
            self.d.geom_xpos[self.holes[: len(self.pad.tip)]] = self.pad.tip
        z = np.diff(p, axis=0)
        lengths = np.linalg.norm(z, axis=1)
        z /= lengths[:, None]
        x = np.cross(z, [0.0, 1.0, 0.0])
        x[np.linalg.norm(x, axis=1) < 1.0e-8] = [1.0, 0.0, 0.0]
        x /= np.linalg.norm(x, axis=1)[:, None]
        self.d.geom_xmat[ids] = np.stack((x, np.cross(z, x), z), axis=2).reshape(-1, 9)
        self.m.geom_size[ids, 1] = lengths / 2


class LeftDriveBench(PadBench):
    driver = 0
