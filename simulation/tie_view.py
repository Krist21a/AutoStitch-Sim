"""Render the contact patch and finite-radius line in the two native eye frames."""

import numpy as np
from OpenGL import GL as gl
from numba import njit
from .closure import basis, local, ground, material_x
from .tie import N, RADIUS
from .sources import camera_rows


def eye_matrix(row):
    # CoppeliaSim has forward +Z and left +X. OpenGL looks down -Z.
    pose = row[3:].reshape(3, 4)
    mat = np.eye(4)
    mat[:3, :3] = np.diag([-1, 1, -1]) @ pose[:, :3].T
    mat[:3, 3] = -mat[:3, :3] @ pose[:, 3]
    return mat


def draw(vertices, normal, colors, indices):
    gl.glEnableClientState(gl.GL_VERTEX_ARRAY)
    gl.glEnableClientState(gl.GL_NORMAL_ARRAY)
    gl.glVertexPointerf(vertices)
    gl.glNormalPointerf(normal)
    if isinstance(colors, np.ndarray):
        gl.glEnableClientState(gl.GL_COLOR_ARRAY)
        gl.glColorPointerf(colors)
    else:
        gl.glDisableClientState(gl.GL_COLOR_ARRAY)
        gl.glColor3f(*colors)
    gl.glDrawElements(gl.GL_TRIANGLES, indices.size, gl.GL_UNSIGNED_INT, indices)


def surface_faces(nx, ny):
    base = np.arange(nx * ny, dtype=np.uint32).reshape(nx, ny)[:-1, :-1].flatten()
    return (base[:, None] + np.uint32([0, ny, 1, ny, ny + 1, 1])).ravel()


@njit(cache=True)
def mesh(x, y, grid, lip, y0):
    patch = np.empty((len(x), len(y), 3), np.float32)
    weights = np.empty(patch.shape[:2], np.float32)
    zero = np.zeros(len(lip))
    for i, xx in enumerate(x):
        for j, yy in enumerate(y):
            l, r, _ = local(lip, zero, y0, yy)
            weights[i, j] = basis(xx, l, r)
            patch[i, j, 0] = xx
            patch[i, j, 1] = yy
            patch[i, j, 2] = ground(grid, xx, yy)
    return patch, weights


@njit(cache=True)
def warp(ref, weights, patch, normals, lip, u, y0):
    for j in range(ref.shape[1]):
        _, _, d = local(lip, u, y0, ref[0, j, 1])
        for i in range(ref.shape[0]):
            patch[i, j, 0] = ref[i, j, 0] + weights[i, j] * d
    for i in range(ref.shape[0]):
        lo, hi = max(0, i - 3), min(i + 3, ref.shape[0] - 1)
        for j in range(ref.shape[1]):
            a, b = max(0, j - 3), min(j + 3, ref.shape[1] - 1)
            dx = patch[hi, j, 0] - patch[lo, j, 0]
            dz = patch[hi, j, 2] - patch[lo, j, 2]
            dy = patch[i, b, 1] - patch[i, a, 1]
            q = dz / dx
            v = (
                patch[i, b, 2] - patch[i, a, 2] - (patch[i, b, 0] - patch[i, a, 0]) * q
            ) / dy
            h = np.sqrt(1 + q * q + v * v)
            normals[i, j, 0] = -q / h
            normals[i, j, 1] = -v / h
            normals[i, j, 2] = 1.0 / h


@njit(cache=True)
def physical_mesh(ref, patch, normals, delta, ids, coef):
    # The same 3D material coordinates used by contacts and channel traction.
    for i in range(len(ref)):
        for j in range(ref.shape[1]):
            n = i * ref.shape[1] + j
            for a in range(3):
                x = ref[i, j, a]
                for k in range(3):
                    x += coef[n, k] * delta[ids[n, k], a]
                patch[i, j, a] = x
    for i in range(len(ref)):
        lo, hi = max(0, i - 2), min(len(ref) - 1, i + 2)
        for j in range(ref.shape[1]):
            a, b = max(0, j - 2), min(ref.shape[1] - 1, j + 2)
            ux = patch[hi, j, 0] - patch[lo, j, 0]
            uy = patch[hi, j, 1] - patch[lo, j, 1]
            uz = patch[hi, j, 2] - patch[lo, j, 2]
            vx = patch[i, b, 0] - patch[i, a, 0]
            vy = patch[i, b, 1] - patch[i, a, 1]
            vz = patch[i, b, 2] - patch[i, a, 2]
            x, y, z = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            norm = max(1e-18, np.sqrt(x * x + y * y + z * z))
            normals[i, j, 0] = x / norm
            normals[i, j, 1] = y / norm
            normals[i, j, 2] = z / norm


def spans(p, n, port):
    parts = len(p) // 2 - N - 1
    for k in range(2):
        yield p[k * N : k * N + n[k] + 1]
    for k in range(2):
        i = 2 * N + k * (parts + 1)
        yield p[i : i + parts + 1]
    # Connect the recorded standing ends and both actual bridge endpoints.
    starts = (N, 2 * N + parts, 2 * N + 2 * parts + 1)
    ends = (2 * N, 2 * N + parts + 1, 0)
    for k in range(3):
        yield np.vstack((p[starts[k]], port[4 * k : 4 * k + 4], p[ends[k]]))


@njit(cache=True)
def shade(patch, colors, albedo, points, x, y, lip, u, y0, grid):
    # A short drop shadow on the deformed surface indicates contact height.
    colors[:] = albedo
    mask = np.ones(patch.shape[:2])
    for point in points:
        xx, yy, zz = point
        l, r, d = local(lip, u, y0, yy)
        rest = material_x(xx, l, r, d)
        dz = zz - ground(grid, rest, yy)
        if dz < -0.00005 or dz > 0.004:
            continue
        sigma = 0.00022 + 0.16 * dz
        depth = 0.36 * np.exp(-dz / 0.002)
        x0 = np.searchsorted(x, material_x(xx - 2 * sigma, l, r, d))
        x1 = np.searchsorted(x, material_x(xx + 2 * sigma, l, r, d))
        y0i = np.searchsorted(y, yy - 2 * sigma)
        y1 = np.searchsorted(y, yy + 2 * sigma)
        for i in range(x0, x1):
            for j in range(y0i, y1):
                dist2 = (patch[i, j, 0] - xx) ** 2 + (patch[i, j, 1] - yy) ** 2
                mask[i, j] = min(
                    mask[i, j], 1 - depth * np.exp(-dist2 / (2 * sigma * sigma))
                )
    for i in range(len(x)):
        for j in range(len(y)):
            for k in range(3):
                colors[i, j, k] *= mask[i, j]


def capsules(starts, ends, radius):
    # Closed hemispherical caps on every segment, including the free ends.
    d = ends - starts
    d /= np.maximum(1.0e-12, np.linalg.norm(d, axis=1, keepdims=True))
    r = np.cross(d, np.eye(3)[np.argmin(np.abs(d), axis=1)])
    r /= np.maximum(1.0e-12, np.linalg.norm(r, axis=1, keepdims=True))
    s = np.cross(d, r)
    az = np.linspace(0, 2 * np.pi, 13)[None, :, None]
    around = r[:, None] * np.cos(az) + s[:, None] * np.sin(az)
    lat = np.array([-90, -60, -30, 0, 0, 30, 60, 90]) * np.pi / 180
    lat = lat[None, :, None, None]
    normals = around[:, None] * np.cos(lat) + d[:, None, None, :] * np.sin(lat)
    xyz = radius * normals
    xyz[:, :4] += starts[:, None, None]
    xyz[:, 4:] += ends[:, None, None]
    faces = surface_faces(8, 13)
    faces = (faces[None, :] + 104 * np.arange(len(d), dtype=np.uint32)[:, None]).ravel()
    return np.float32(xyz.reshape(-1, 3)), np.float32(normals.reshape(-1, 3)), faces


class Patch:
    def __init__(self, b):
        self.lip = b.lip
        self.y0 = b.h[5, 1]
        self.grid = b.grid
        self.cameras = camera_rows()
        self.x = np.r_[
            np.arange(-0.039, -0.014, 0.00025),
            np.arange(-0.014, 0.014, 0.0001),
            np.arange(0.014, 0.0391, 0.00025),
        ]
        self.y = np.arange(self.y0 - 0.040, self.y0 + 0.04, 0.000125)
        self.soft = getattr(b, "soft", None)
        if self.soft is not None:
            self.x = np.r_[
                np.arange(-0.039, -0.014, 0.00055),
                np.arange(-0.014, 0.014, 0.00015),
                np.arange(0.014, 0.0391, 0.00055),
            ]
            self.y = np.arange(self.y0 - 0.040, self.y0 + 0.040, 0.00025)
        self.ref, self.weights = mesh(self.x, self.y, self.grid, self.lip, self.y0)
        if self.soft is not None:
            self.embedding = self.soft.map(self.ref.reshape(-1, 3).astype(float))
        self.patch = self.ref.copy()
        self.faces = surface_faces(*self.ref.shape[:2])
        self.normal = np.empty_like(self.ref)
        shade_ = np.clip((self.ref[:, :, 2] - 0.606) / 0.004, 0, 1)[:, :, None]
        self.albedo = np.float32(
            [0.46, 0.18, 0.14] + np.array([0.427, 0.489, 0.47]) * shade_
        )
        self.colors = self.albedo.copy()

    def prepare(self, p, n, port, u, held, nodes=None):
        if self.soft is None:
            warp(self.ref, self.weights, self.patch, self.normal, self.lip, u, self.y0)
        else:
            if nodes is None:
                raise ValueError("Missing flex surface")
            delta = (nodes - self.soft.ref).reshape(-1, 3)[self.soft.top]
            physical_mesh(
                self.ref, self.patch, self.normal, delta.reshape(-1, 3), *self.embedding
            )
        paths = list(spans(p, n, port))
        a = np.vstack([p[:-1] for p in paths])
        b = np.vstack([p[1:] for p in paths])
        if self.soft is None:
            shade(
                self.patch,
                self.colors,
                self.albedo,
                np.vstack([a, 0.5 * (a + b), b]),
                self.x,
                self.y,
                self.lip,
                u,
                self.y0,
                self.grid,
            )
        self.material = [
            (
                self.patch.reshape(-1, 3),
                self.normal.reshape(-1, 3),
                self.colors.reshape(-1, 3),
                self.faces,
            )
        ]

        def add(a, b, r, color):
            v, n, f = capsules(a, b, r)
            self.material.append((v, n, color, f))

        add(a, b, RADIUS, (0.041, 0.136, 0.307))
        if held:
            for k, stroke in enumerate(paths[:2]):
                # Symbolic end feed markers. No robot kinematics or collision geometry.
                anchor = stroke[-1:]
                add(
                    anchor,
                    anchor + [[0, 0, 0.00055]],
                    0.00039,
                    [(0.035, 0.47, 0.5), (0.894, 0.45, 0.092)][k],
                )

    def render(self, eye, rect, zoom):
        row = self.cameras[eye]
        aspect = row[0] / row[1]
        gl.glViewport(*rect)
        gl.glMatrixMode(gl.GL_PROJECTION)
        gl.glLoadIdentity()
        near = 0.01
        x = near * np.tan(row[2] / 2) / zoom
        gl.glFrustum(-x, x, -x / aspect, x / aspect, near, 0.35)
        gl.glMatrixMode(gl.GL_MODELVIEW)
        gl.glLoadIdentity()
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_NORMALIZE)
        gl.glEnable(gl.GL_LIGHTING)
        gl.glEnable(gl.GL_LIGHT0)
        gl.glEnable(gl.GL_COLOR_MATERIAL)
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_POSITION, [-0.21, 0.44, 1.0, 0.0])
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_DIFFUSE, [0.77, 0.77, 0.77, 1.0])
        gl.glLightModelfv(gl.GL_LIGHT_MODEL_AMBIENT, [0.37, 0.36, 0.35, 1.0])
        gl.glLoadMatrixd(eye_matrix(row).T.copy())
        for i, batch in enumerate(self.material):
            gl.glMaterialfv(
                gl.GL_FRONT_AND_BACK,
                gl.GL_SPECULAR,
                [0.04, 0.034, 0.026, 1.0] if not i else [0.27, 0.33, 0.39, 1.0],
            )
            gl.glMaterialf(gl.GL_FRONT_AND_BACK, gl.GL_SHININESS, 35.0)
            draw(*batch)
