"""Two volumetric MuJoCo flexcomp banks coupled to the scene's incision.

The bank rims follow the measured groove. Each side has its own 3-axis
elastic DOFs. The outer edge and longitudinal ends stay on the rigid tray.
The reference surface is embedded on the upper triangles of the volume.
"""

import itertools
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import yaml
from numba import njit

from .closure import DY, MID, ZCUT, ground, lip_profile
from .sources import ROOT
from .wound import STEP, XY, Wound, rows, surface


def parameters():
    return yaml.safe_load((ROOT / "configs/flexpad.yaml").read_text(encoding="utf-8"))


def volume(c, y0):
    y = y0 + np.array(c["y_offsets_m"])
    lip = lip_profile(y0)
    xi = np.asarray(c["bank_fractions"])
    z = ZCUT - np.array(c["depths_m"])
    xyz = np.empty((2, len(y), len(xi), len(z), 3))
    for k, sign in enumerate((-1, 1)):
        rim = np.interp(y - y0, (np.arange(len(lip)) - MID) * DY, lip[:, k])
        x = rim[:, None] * (1 - xi) + sign * c["half_width_m"] * xi
        xyz[k, :, :, :, 0] = x[:, :, None]
        xyz[k, :, :, :, 1] = y[:, None, None]
        xyz[k, :, :, :, 2] = z

    root = ET.Element("mujoco", model="local incised pad")
    ET.SubElement(
        root,
        "option",
        gravity="0 0 0",
        integrator="Euler",
        timestep=str(c["max_step_s"]),
        jacobian="sparse",
    )
    world = ET.SubElement(root, "worldbody")
    ids = np.arange(np.prod(xyz.shape[1:4])).reshape(xyz.shape[1:4])
    pins = np.unique(np.r_[ids[0].ravel(), ids[-1].ravel(), ids[:, -1].ravel()])
    # Six conforming tetrahedra per hexahedron (Freudenthal subdivision).
    cells = []
    for start in np.ndindex(*(np.array(ids.shape) - 1)):
        for order in itertools.permutations(range(3)):
            index = list(start)
            cell = [ids[start]]
            for axis in order:
                index[axis] += 1
                cell.append(ids[tuple(index)])
            cells.append(cell)
    for k in range(2):
        points = xyz[k].reshape(-1, 3)
        tet = np.array(cells)
        v = points[tet]
        neg = np.linalg.det(v[:, 1:] - v[:, :1]) < 0
        tet[neg] = tet[neg][:, [0, 2, 1, 3]]
        f = ET.SubElement(
            world,
            "flexcomp",
            name=f"bank{k}",
            type="direct",
            dim="3",
            point=" ".join(map(str, points.ravel())),
            element=" ".join(map(str, tet.ravel())),
            radius="0.00005",
            mass=str(c["mass_per_bank_kg"]),
        )
        # The external needle, sliding channel and facing surfaces use
        # partitioned forces. Do not duplicate them with solver contacts.
        ET.SubElement(f, "contact", contype="0", conaffinity="0", selfcollide="none")
        ET.SubElement(
            f,
            "elasticity",
            young=str(c["young_pa"]),
            poisson=str(c["poisson"]),
            damping=str(c["viscosity_s"]),
        )
        ET.SubElement(f, "pin", id=" ".join(map(str, pins)))
    return xyz, ET.tostring(root, encoding="unicode")


@njit(cache=True)
def skin_grid(rest, delta, patch, grid):
    """Inverse raster of displaced upper triangles on the original 0.1 mm grid.

    The contact surface is sampled in world XY. Only the patch is rewritten.
    Rest triangles carry the fine incision relief, including the groove floor.
    """
    for i in range(len(rest) - 1):
        for j in range(rest.shape[1] - 1):
            for k in range(2):
                a = rest[i + k, j + k]
                u = delta[i + k, j + k]
                v = delta[i + 1 - k, j + k]
                w = delta[i + k, j + 1 - k]
                x = a[0] + u[0]
                y = a[1] + u[1]
                bx = rest[i + 1 - k, j + k, 0] + v[0] - x
                by = rest[i + 1 - k, j + k, 1] + v[1] - y
                cx = rest[i + k, j + 1 - k, 0] + w[0] - x
                cy = rest[i + k, j + 1 - k, 1] + w[1] - y
                det = bx * cy - by * cx
                if det >= -1e-14:
                    raise ValueError("Folded surface triangle")
                lo = int(np.ceil((x + min(0.0, bx, cx) - XY[0]) / STEP - 1e-9))
                hi = int(np.floor((x + max(0.0, bx, cx) - XY[0]) / STEP + 1e-9))
                bottom = int(np.ceil((y + min(0.0, by, cy) - XY[1]) / STEP - 1e-9))
                top = int(np.floor((y + max(0.0, by, cy) - XY[1]) / STEP + 1e-9))
                if (
                    lo < 0
                    or bottom < 0
                    or hi >= len(grid) - 1
                    or top >= grid.shape[1] - 1
                ):
                    raise ValueError("Soft pad outside tray")
                for m in range(lo, hi + 1):
                    xx = XY[0] + m * STEP
                    for n in range(bottom, top + 1):
                        yy = XY[1] + n * STEP
                        s = ((xx - x) * cy - (yy - y) * cx) / det
                        t = (bx * (yy - y) - by * (xx - x)) / det
                        if min(s, t, 1 - s - t) < -1e-9:
                            continue
                        dx = u[0] + s * (v[0] - u[0]) + t * (w[0] - u[0])
                        dy = u[1] + s * (v[1] - u[1]) + t * (w[1] - u[1])
                        dz = u[2] + s * (v[2] - u[2]) + t * (w[2] - u[2])
                        grid[m, n] = ground(patch, xx - dx, yy - dy) + dz


@njit(cache=True)
def weights(rest, p):
    """Coordinates for the same surface triangles, in either coordinate frame."""
    ids = np.zeros((len(p), 3), dtype=np.int64)
    coeff = np.zeros((len(p), 3))
    width = rest.shape[1]
    for n in range(len(p)):
        x, y = p[n, 0], p[n, 1]
        if abs(x) > rest[0, -1, 0] or y < rest[0, 0, 1] or y > rest[-1, 0, 1]:
            continue
        found = False
        for i in range(len(rest) - 1):
            for j in range(width - 1):
                for k in range(2):
                    a = rest[i + k, j + k]
                    b = rest[i + 1 - k, j + k]
                    c = rest[i + k, j + 1 - k]
                    bx, by = b[0] - a[0], b[1] - a[1]
                    cx, cy = c[0] - a[0], c[1] - a[1]
                    det = bx * cy - by * cx
                    s = ((x - a[0]) * cy - (y - a[1]) * cx) / det
                    t = (bx * (y - a[1]) - by * (x - a[0])) / det
                    if min(s, t, 1 - s - t) >= -1e-9:
                        ids[n, 0] = (i + k) * width + j + k
                        ids[n, 1] = (i + 1 - k) * width + j + k
                        ids[n, 2] = (i + k) * width + j + 1 - k
                        coeff[n, 0], coeff[n, 1], coeff[n, 2] = 1 - s - t, s, t
                        found = True
                        break
                if found:
                    break
            if found:
                break
    return ids, coeff


@njit(cache=True)
def interpolate(delta, ids, coeff):
    out = np.zeros((len(ids), 3))
    for n in range(len(ids)):
        for j in range(3):
            for k in range(3):
                out[n, k] += delta[ids[n, j], k] * coeff[n, j]
    return out


@njit(cache=True)
def quality(x, cells, ref):
    q = 1e9
    for n in range(len(cells)):
        a, b, c, d = cells[n]
        ax, ay, az = x[b, 0] - x[a, 0], x[b, 1] - x[a, 1], x[b, 2] - x[a, 2]
        bx, by, bz = x[c, 0] - x[a, 0], x[c, 1] - x[a, 1], x[c, 2] - x[a, 2]
        cx, cy, cz = x[d, 0] - x[a, 0], x[d, 1] - x[a, 1], x[d, 2] - x[a, 2]
        det = (
            ax * (by * cz - bz * cy)
            - ay * (bx * cz - bz * cx)
            + az * (bx * cy - by * cx)
        )
        q = min(q, det / ref[n])
    return q


class FlexPad:
    def __init__(self, cfg=None):
        self.cfg = c = parameters() if cfg is None else cfg
        self.y0 = rows()[1, 1]
        self.ref, xml = volume(c, self.y0)
        self.m = mj.MjModel.from_xml_string(xml)
        self.d = mj.MjData(self.m)
        mj.mj_forward(self.m, self.d)
        body = self.m.flex_vertbodyid
        self.free = np.flatnonzero(body)
        self.dofs = self.m.body_dofadr[body[self.free], None] + np.arange(3)
        self.m.dof_damping[:] = c["damping_ns_m"]
        self.spring = np.asarray(c["foundation_n_m"])[self.free % self.ref.shape[3]]
        self.nodes = self.ref.copy()
        self.disp = np.zeros_like(self.nodes)
        ids = np.arange(len(body)).reshape(self.ref.shape[:-1])
        self.top = np.concatenate((ids[0, :, ::-1, -1], ids[1, :, :, -1]), axis=1)
        self.rest = self.ref.reshape(-1, 3)[self.top]
        self.delta = np.zeros_like(self.rest)
        self.cells = np.vstack(
            [
                self.m.flex_elem.reshape(-1, 4)[a : a + n] + v
                for a, n, v in zip(
                    self.m.flex_elemadr, self.m.flex_elemnum, self.m.flex_vertadr
                )
            ]
        )
        t = self.ref.reshape(-1, 3)[self.cells]
        self.det = np.linalg.det(t[:, 1:] - t[:, :1])
        if not np.allclose(self.d.flexvert_xpos, self.ref.reshape(-1, 3), atol=1e-11):
            raise ValueError("Flex ordering or rest frame mismatch")
        self.grid = surface()[0].copy()
        self.min_volume = 1.0
        self.min_gap = float(
            (self.nodes[1, :, 0, :, 0] - self.nodes[0, :, 0, :, 0]).min()
        )
        self.steps = 0
        self.log_compression = False

    def map(self, points, current=False):
        return weights(self.rest + self.delta if current else self.rest, points)

    def displacement(self, mapping):
        return interpolate(self.delta.reshape(-1, 3), *mapping)

    def warm_contact(self):
        """Compile the collision kernels before the interactive clock starts."""
        quality(self.ref.reshape(-1, 3), self.cells, self.det)
        skin_grid(self.rest, self.delta, surface()[0], np.empty_like(self.grid))
        ground(self.grid, 0.0, self.y0)

    def raster(self):
        skin_grid(self.rest, self.delta, surface()[0], self.grid)

    def advance(self, mapping, forces, dt):
        c, m, d = self.cfg, self.m, self.d
        steps = int(np.ceil(dt / c["max_step_s"] - 1e-12))
        m.opt.timestep = dt / steps
        ids, w = mapping
        base = np.zeros_like(self.nodes)
        np.add.at(
            base.reshape(-1, 3),
            self.top.ravel()[ids],
            w[:, :, None] * forces[:, None, :],
        )
        for _ in range(steps):
            force = base.copy()
            if self.log_compression:
                from .bulk import bulk_force

                bulk = c["young_pa"] / (3 * (1 - 2 * c["poisson"]))
                bulk_force(self.nodes.reshape(-1, 3), self.cells, self.det, bulk, force.reshape(-1, 3))
            sep = self.nodes[1, :, 0, :, 0] - self.nodes[0, :, 0, :, 0]
            pressure = c["wall_stiffness_n_m"] * np.maximum(
                0.0, 2 * c["wall_thickness_m"] - sep
            )
            force[0, :, 0, :, 0] -= pressure
            force[1, :, 0, :, 0] += pressure
            f = force.reshape(-1, 3)[self.free] - self.spring * d.qpos[self.dofs]
            d.qfrc_applied[self.dofs] = f
            mj.mj_step(m, d)
            self.steps += 1
            if d.warning.number.any() or not np.isfinite(d.qpos).all():
                raise ValueError("Unstable volumetric pad")
            self.disp.reshape(-1, 3)[self.free] = d.qpos[self.dofs]
            np.add(self.ref, self.disp, out=self.nodes)
            ratio = quality(self.nodes.reshape(-1, 3), self.cells, self.det)
            gap = (self.nodes[1, :, 0, :, 0] - self.nodes[0, :, 0, :, 0]).min()
            self.min_volume = min(self.min_volume, ratio)
            self.min_gap = min(self.min_gap, gap)
            if ratio <= 0 or gap <= 0:
                raise ValueError("Inverted tetrahedron or crossed incision walls")
        self.delta[:] = self.disp.reshape(-1, 3)[self.top]
        if np.max(np.abs(self.delta)) > 1e-13:
            self.raster()
        elif getattr(self, "_moving", False):
            self.grid[:] = surface()[0]
        self._moving = np.max(np.abs(self.delta)) > 1e-13


def embed_scene(root, original):
    """Reuse both original pad meshes and their world coordinates as MJCF skins."""
    d = mj.MjData(original)
    mj.mj_forward(original, d)
    group = root.find("deformable")
    if group is None:
        group = ET.SubElement(root, "deformable")
    for name in ("Phantom_visual", "Phantom_skin_visual"):
        g = original.geom(name)
        idx = g.dataid[0]
        base = original.mesh_vertadr[idx]
        points = original.mesh_vert[base : base + original.mesh_vertnum[idx]]
        points = points @ d.geom(g.id).xmat.reshape(3, 3).T + d.geom(g.id).xpos
        start = original.mesh_faceadr[idx]
        faces = original.mesh_face[start : start + original.mesh_facenum[idx]]
        patch = ET.SubElement(
            group,
            "skin",
            name="deformed_" + name,
            vertex=" ".join(map(str, points.ravel())),
            face=" ".join(map(str, faces.ravel())),
            rgba=" ".join(map(str, g.rgba)),
        )
        ET.SubElement(
            patch,
            "bone",
            body="world",
            bindpos="0 0 0",
            bindquat="1 0 0 0",
            vertid=" ".join(map(str, range(len(points)))),
            vertweight=" ".join(["1"] * len(points)),
        )
        # Keep the original indices and equipment collision groups intact.
        root.find(".//geom[@name='" + name + "']").set("rgba", "0 0 0 0")


class PadSkin:
    def __init__(self, model, pad):
        self.parts = []
        for name in ("Phantom_visual", "Phantom_skin_visual"):
            idx = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SKIN, "deformed_" + name)
            if idx < 0:
                raise ValueError("Missing physical pad surface")
            start = model.skin_vertadr[idx]
            xyz = model.skin_vert[start : start + model.skin_vertnum[idx]]
            self.parts.append((xyz, xyz.copy(), pad.map(xyz.astype(float))))

    def update(self, pad):
        for target, rest, mapping in self.parts:
            target[:] = rest + pad.displacement(mapping)


class FixedCutWound(Wound):
    """Counterfactual: the flex cutting law on the undeformed scene surface."""

    def __init__(self):
        super().__init__()
        config = parameters()
        self.tip_drag = config["cut_drag_n"]
        self.tip_k = config["tip_stiffness_n_m"]
        self.contact_grid = surface()[0]

    def normal_depth(self, point, depth):
        # Vertical distance overestimates compression at the steep cut faces.
        x, y = point[:2]
        grid = self.contact_grid
        dx = (ground(grid, x + STEP, y) - ground(grid, x - STEP, y)) / (2 * STEP)
        dy = (ground(grid, x, y + STEP) - ground(grid, x, y - STEP)) / (2 * STEP)
        return depth / np.sqrt(1 + dx * dx + dy * dy)


class FlexWound(FixedCutWound):
    """Staggered equal/opposite tip loads, no commanded path or controller phase."""

    def __init__(self):
        super().__init__()
        self.soft = FlexPad()
        self.reaction = np.zeros((1, 3))
        self.mapping = None
        self.depression = 0.0
        self.peak = 0.0
        self.contact_grid = self.soft.grid

    def levels(self, points):
        return np.array([ground(self.soft.grid, *xy) for xy in points])

    def step(self, pose, dt):
        pad = self.soft
        if self.mapping is not None and (pad.steps or self.reaction.any()):
            pad.advance(self.mapping, self.reaction, dt)
        super().step(pose, dt)
        # Use the same tip traction as the free wire. The tail is coupled
        # separately to the exterior thread and is not a second tip load.
        self.mapping = pad.map(self.last[:1], current=True)
        self.reaction[0] = -self.tip_force
        self.depression = max(0.0, -float(pad.delta[:, :, 2].min()))
        self.peak = max(self.peak, self.depression)
