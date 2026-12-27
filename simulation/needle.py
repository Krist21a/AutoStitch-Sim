"""Local free-body needle dynamics with prescribed moving jaw boundaries."""

import xml.etree.ElementTree as ET
from functools import lru_cache

import mujoco as mj
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .build import node, vec
from .scene_geometry import Scene
from .sources import PORTABLE, ROOT, SCENE, asset

CONFIG = ROOT / "configs/needle.yaml"
RACK_R = Rotation.from_euler("z", np.pi / 2).as_matrix()
PADS = ("L1", "L2", "R1", "R2")


@lru_cache(None)
def geometry():
    if PORTABLE:
        from .portable import arrays

        return arrays("vertices", "faces", "markers")
    src = Scene(asset(SCENE).read_bytes())
    inv = np.linalg.inv(src.world("Needle"))
    markers = np.stack(
        [
            (inv @ src.world("Needle_" + n))[:3, 3]
            for n in ("M1_tip", "M2", "M3", "M4", "M5_tail")
        ]
    )
    (part,) = src.parts("Needle")
    mesh = part["vertices"] @ part["frame"][:3, :3].T + part["frame"][:3, 3]
    return mesh, part["faces"], markers


def settings():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def arc(radius, angle):
    return radius * np.array([np.cos(angle), np.sin(angle), 0.0])


def rack(world, cfg):
    if "return_tray" in cfg:
        # Fixed unpowered receptacle outside the puncture field. Same
        # objects in the free-body solve and the full bench collision set.
        center = np.asarray(cfg["return_tray"])
        for i, (offset, size) in enumerate((
            ([0,0,0], [.022,.021,.001]),
            ([.022,0,.004],[.001,.021,.004]),
            ([-.022,0,.004],[.001,.021,.004]),
            ([0,.021,.004],[.022,.001,.004]),
            ([0,-.021,.004],[.022,.001,.004]),
        )):
            node(world, "geom", name=f"stand_tray{i}", type="box",
                 pos=vec(center+offset), size=vec(size), rgba=".33 .42 .45 1")
    if "preload" in cfg:
        return
    center = np.array(cfg["center_m"])
    radius = np.linalg.norm(geometry()[2][0])
    r = cfg["wire_radius_m"]
    for i, angle in enumerate((-1.40, 0.0, 1.40)):
        xy = center + RACK_R @ arc(radius, angle)
        z0 = center[2] - 0.013
        z1 = center[2] - r
        node(
            world,
            "geom",
            name=f"saddle{i}",
            type="cylinder",
            size=vec([0.00175, (z1 - z0) / 2]),
            pos=vec([*xy[:2], (z0 + z1) / 2]),
            rgba=".18 .39 .41 1",
        )
    node(
        world,
        "geom",
        name="catch_tray",
        type="box",
        pos=vec(center + [0, 0.004, -0.014]),
        size=".034 .025 .001",
        rgba=".31 .46 .48 1",
    )


def model(cfg):
    root = ET.Element("mujoco", model="S3")
    node(root, "compiler", angle="radian")
    node(
        root,
        "option",
        timestep=cfg["physics_dt"],
        gravity=vec([0, 0, -cfg["gravity_m_s2"]]),
        cone="elliptic",
        impratio=1000,
        noslip_iterations=3,
        integrator="implicitfast",
        iterations=60,
        tolerance=1e-12,
    )
    node(
        node(root, "default"),
        "geom",
        solref=vec([cfg["contact_time_s"], 1]),
        solimp=".95 .99 .0001",
        contype=2,
        conaffinity=1,
        friction=".65 .0001 .00002",
    )
    world = node(root, "worldbody")
    rack(world, cfg)
    node(
        world,
        "geom",
        name="table",
        type="box",
        size=".34 .3635 .02",
        pos="0 -.555 .556",
    )
    for j, n in enumerate(PADS):
        body = node(world, "body", name=n, pos=vec([j * 0.1, 0, 1]), gravcomp=1)
        node(body, "freejoint", name=n)
        node(body, "inertial", mass=1, pos="0 0 0", diaginertia=".01 .01 .01")
        x = (-1 if n[1] == "1" else 1) * cfg["pad_half_size_m"][0]
        node(
            body,
            "geom",
            name=n,
            type="box",
            pos=vec([x, cfg["pad_center_y_m"], 0]),
            size=vec(cfg["pad_half_size_m"]),
            priority=1,
            condim=6,
            friction=vec(cfg["jaw_friction"]),
        )
    initial = cfg.get("preload")
    needle = node(
        world,
        "body",
        name="wire",
        pos=vec(
            initial[:3, 3]
            if initial is not None
            else np.array(cfg["center_m"]) + [0, 0, 0.00002]
        ),
        quat=vec(
            np.roll(
                Rotation.from_matrix(
                    initial[:3, :3] if initial is not None else RACK_R
                ).as_quat(),
                1,
            )
        ),
    )
    node(needle, "freejoint", name="wire")
    markers = geometry()[2]
    radius = np.linalg.norm(markers[0])
    theta = np.linspace(
        *np.unwrap(np.arctan2(markers[:, 1], markers[:, 0]))[[0, -1]], 25
    )
    points = [arc(radius, a) for a in theta]
    for i, (a, b) in enumerate(zip(points, points[1:])):
        r = cfg["wire_radius_m"] * (0.48 if i == 0 else 0.84 if i == 1 else 1.0)
        mass = cfg["density_kg_m3"] * np.pi * r * r * np.linalg.norm(b - a)
        node(
            needle,
            "geom",
            type="capsule",
            name=f"wire{i}",
            size=r,
            fromto=vec([*a, *b]),
            mass=mass,
            contype=1,
            conaffinity=2,
        )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Needle:
    def __init__(self, cfg):
        self.cfg = cfg
        self.m = model(cfg)
        self.d = mj.MjData(self.m)
        self.pad_ids = [self.m.geom(n).id for n in PADS]
        self.reset()

    def reset(self):
        mj.mj_resetData(self.m, self.d)
        self.last = None
        self.load = np.zeros(4)
        self.support = set()
        mj.mj_forward(self.m, self.d)

    @property
    def rest(self):
        return bool(self.support)

    @property
    def on_rack(self):
        return any(n.startswith("saddle") for n in self.support)

    @property
    def pose(self):
        return self.d.joint("wire").qpos.copy()

    def advance(self, pads, dt):
        m, d = self.m, self.d
        h = m.opt.timestep
        count = round(dt / h)
        if not np.isclose(count * h, dt):
            raise ValueError("Non-integral S3 step")
        if self.last is None:
            self.last = pads.copy()
        q0 = self.last.ravel()
        q1 = pads.ravel()
        vel = np.empty(m.nv)
        current = self.pose
        state = np.r_[q0, current]
        mj.mj_differentiatePos(m, vel, dt, state, np.r_[q1, current])
        self.last = pads.copy()
        for _ in range(count):
            # Prescribe only the jaw boundaries. The wire is never repositioned.
            d.qpos[:28] = state[:28]
            d.qvel[:24] = vel[:24]
            mj.mj_step(m, d)
            mj.mj_integratePos(m, state, vel, h)
        self.load.fill(0)
        self.support = set()
        wrench = np.empty(6)
        for i, c in enumerate(d.contact):
            mj.mj_contactForce(m, d, i, wrench)
            for idx in c.geom:
                if idx in self.pad_ids:
                    self.load[self.pad_ids.index(idx)] += wrench[0]
                elif idx < self.pad_ids[0] and wrench[0] > 0:
                    self.support.add(m.geom(idx).name)
        if not np.isfinite(d.qpos).all() or d.warning.number.any():
            raise RuntimeError("S3 dynamics warning")


def visual_model(path, cfg, markers=True):
    xml = ET.parse(path).getroot()
    xml.find("compiler").set("meshdir", str(path.parent))
    world = xml.find("worldbody")
    rack(world, cfg)
    vertices, faces, sites = geometry()
    assets = xml.find("asset")
    node(
        assets,
        "mesh",
        name="wire_mesh",
        vertex=vec(vertices.ravel()),
        face=vec(faces.ravel()),
        inertia="shell",
    )
    obj = node(world, "body", name="needle", mocap="true")
    node(
        obj,
        "geom",
        name="needle_visual",
        type="mesh",
        mesh="wire_mesh",
        rgba=".21 .23 .26 1",
    )
    if markers:
        for i, (xyz, rgb) in enumerate(
            zip(
                sites,
                ["1 .04 .22", ".10 1 .10", ".08 .24 1", "1 .87 .02", ".95 .04 1"],
                strict=True,
            )
        ):
            name = f"mark{i}"
            node(
                assets,
                "material",
                name=name,
                rgba=rgb + " 1",
                emission=".65",
                specular="0",
            )
            node(
                obj,
                "geom",
                name=name,
                type="sphere",
                pos=vec(xyz),
                size=".00053",
                material=name,
            )
    return xml


def jaw_poses(b):
    poses = [b.d.body(n[0] + "leaf" + n[1]) for n in PADS]
    return np.array([np.r_[body.xpos, body.xquat] for body in poses])
