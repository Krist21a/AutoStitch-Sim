"""Simulation-only coupling between a free needle, two sheets and an XPBD filament."""

import numpy as np

from .build import node, vec
from .training import COUNT, NX, NZ, Training
from .transfer import TransferBench


class CouponBench(TransferBench):
    def decorate(self, root):
        self.pad = Training()
        world = root.find("worldbody")
        self.sheet_names = []
        for i, xyz in enumerate(self.pad.grid.reshape(-1, 3)):
            self.sheet_names.append(f"film{i}")
            edge = (i // NZ) % NX in (0, NX - 1) or i % NZ in (0, NZ - 1)
            color = (
                ".61 .33 .31 1"
                if edge
                else (".87 .54 .45 1" if i < NX * NZ else ".88 .62 .53 1")
            )
            node(
                world,
                "geom",
                name=f"film{i}",
                type="box",
                pos=vec(xyz),
                size=".000501 .000135 .000501",
                rgba=color,
            )
        node(
            world,
            "geom",
            name="clip",
            type="box",
            size=".0018 .001 .0005",
            rgba=".42 .47 .48 1",
        )
        for j in range(COUNT - 1):
            node(
                world,
                "geom",
                name=f"thread{j}",
                type="capsule",
                size=vec([self.pad.cfg["thread_radius"], 0.001]),
                rgba=".04 .075 .19 1",
            )

    def reset(self):
        super().reset()
        self.tiles = np.array([self.m.geom(n).id for n in self.sheet_names])
        self.strands = np.array(
            [self.m.geom(f"thread{j}").id for j in range(COUNT - 1)]
        )
        self.pad.reset()
        self.pad.step(self.needle.pose, 0.001)
        self.draw_material()

    def advance_task(self, dt):
        if dt > 1e-9:
            # xfrc_applied expects world force and torque about the free body's COM.
            n = self.needle
            load = self.pad.load.copy()
            load[3:] += np.cross(n.pose[:3] - n.d.body("wire").xipos, load[:3])
            n.d.xfrc_applied[n.m.body("wire").id] = load
        super().advance_task(dt)
        if dt > 1e-9:
            self.pad.step(self.needle.pose, dt)
        self.draw_material()

    def draw_material(self):
        self.d.geom_xpos[self.tiles] = self.pad.grid.reshape(-1, 3)
        self.d.geom_xpos[self.tiles, 1] += self.pad.y.ravel()
        for i, hole in enumerate(self.pad.holes):
            if np.isfinite(hole[0]):
                delta = self.pad.grid[i] - hole
                self.d.geom_xpos[
                    self.tiles[
                        i * NX * NZ
                        + np.argmin(np.linalg.norm(delta.reshape(-1, 3), axis=1))
                    ],
                    2,
                ] = -2.0
        p = self.pad.thread
        self.d.geom("clip").xpos[:] = p[-1]
        self.d.geom_xpos[self.strands] = (p[1:] + p[:-1]) / 2
        z = np.diff(p, axis=0)
        lengths = np.maximum(1e-10, np.linalg.norm(z, axis=1))
        z /= lengths[:, None]
        x = np.cross(z, [0.0, 1.0, 0.0])
        x[np.linalg.norm(x, axis=1) < 1e-8] = [1.0, 0, 0]
        x /= np.linalg.norm(x, axis=1)[:, None]
        self.d.geom_xmat[self.strands] = np.stack(
            (x, np.cross(z, x), z), axis=2
        ).reshape(-1, 9)
        self.m.geom_size[self.strands, 1] = lengths / 2
