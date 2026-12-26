"""Read static geometry from the hash-checked VREP v25 scenes. No script execution."""

from hashlib import sha256
from pathlib import Path
from struct import unpack

import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

from .sources import SCENE, asset

# The optional comparison reads only the ECM meshes. Never use old world transforms.
COMPARISONS = {
    "3.DVRKSurRob/dVRK-suturing.ttt": "d22a5d718f80693724d3d804d8086c5d1fec400323fcd78cb6c9c0d04695e94f",
    "7.SimEnvorment/dvrk-vrep-master/V-REP_scenes/dVRK.ttt": "56c98182f27a2ecd062675d2af286cc6e34127615f77befe7e10d28c4afb4bec",
}
ECM = ("L4_visual_ECM", "L4_respondable_ECM")
EYES = ("Vision_sensor_left", "Vision_sensor_right")
SUPPORT = (
    "grip",
    "band",
    "clamp_upper",
    "clamp_lower",
    "clamp_back",
    "foot",
    "post",
    "elbow",
    "crossbar",
    "bracket",
)
BASES = tuple(s + "_" + part for s in "LR" for part in ("post", "rim", "foot", "ID"))
PHANTOM = ("Phantom_visual", "Phantom_skin_visual")


@njit
def _decode(data, tree, bit, size):
    out = np.empty(size, np.uint8)
    for i in range(size):
        k = 0
        while k >= 0:
            if bit >= len(data) * 8:
                raise ValueError("Truncated scene")
            k = tree[k, (data[bit // 8] >> (7 - bit % 8)) & 1]
            bit += 1
        out[i] = ~k
    if len(data) * 8 - bit >= 8:
        raise ValueError("Unexpected trailing bytes")
    return out.tobytes()


def _decompress(data):
    if data[:4] != b"VREP" or unpack("<iiB", data[4:13]) != (25, 24, 1):
        raise ValueError("Expected pinned Huffman-compressed scene")
    bit = 1021 * 8
    tree = []

    def read():
        nonlocal bit
        bit += 1
        return (data[(bit - 1) // 8] >> (7 - (bit - 1) % 8)) & 1

    def branch():
        if read():
            return ~sum(read() << (7 - i) for i in range(8))
        k = len(tree)
        tree.append(None)
        tree[k] = branch(), branch()
        return k

    if branch() != 0 or len(tree) != 255:
        raise ValueError("Invalid scene tree")
    return _decode(
        np.frombuffer(data, np.uint8),
        np.array(tree),
        bit,
        int.from_bytes(data[13:17], "little"),
    )


def _chunks(data):
    offset = 0
    while offset < len(data):
        tag = data[offset : offset + 3]
        offset += 3
        if tag in (b"EOF", b"EOO"):
            return
        if tag == b"NXT":
            continue
        n = int.from_bytes(data[offset : offset + 4], "little")
        offset += 4
        if offset + n > len(data):
            raise ValueError(f"Invalid {tag!r} chunk length")
        yield tag, data[offset : offset + n]
        offset += n


def _pose(q, p):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(np.roll(q, -1)).as_matrix()
    m[:3, 3] = p
    return m


def _mesh_frame(raw):
    # Mesh wrapper poses use xyz,wxyz. Scene object poses use wxyz,xyz.
    vec = np.frombuffer(raw, "<f8")
    return _pose(vec[3:], vec[:3])


class Scene:
    def __init__(self, data):
        self.objects, self.names = {}, {}
        self.arrays = {b"Ver": [], b"Ind": []}
        for tag, raw in _chunks(_decompress(data)):
            if tag == b"VIN":
                for kind, values in _chunks(raw):
                    if kind in self.arrays:
                        self.arrays[kind].append(values)
            if tag in (b"SHP", b"DMY", b"RSN"):
                obj = dict(_chunks(raw))
                key, parent = unpack("<ii", obj[b"Ids"])
                self.objects[key] = (parent, obj)
                self.names[obj[b"Ali"][4:].decode()] = key

    def world(self, name):
        key = self.names[name]
        w = np.eye(4)
        while key != -1:
            key, obj = self.objects[key]
            q = np.frombuffer(obj[b"_fq"], "<f8")
            w = _pose(q[:4], q[4:]) @ w
        return w

    def eye(self, name):
        obj = self.objects[self.names[name]][1]
        return unpack("<ii", obj[b"Res"]), unpack("<4d", obj[b"_cp"]), self.world(name)

    def parts(self, name):
        obj = self.objects[self.names[name]][1]
        tag, group = next(_chunks(obj[b"Ge2"]))
        parts = (
            [group] if tag == b"Gst" else [b for t, b in _chunks(group) if t == b"Geo"]
        )
        for part in parts:
            wrapper = dict(_chunks(part))
            mesh = dict(_chunks(part[part.index(b"EOO") + 3 :]))
            arrays = [
                self.arrays[k][int.from_bytes(mesh[t], "little")]
                for k, t in ((b"Ver", b"Vev"), (b"Ind", b"Inv"))
            ]
            yield dict(
                frame=_mesh_frame(wrapper[b"Ifr"]) @ _mesh_frame(wrapper[b"Bbf"]),
                primitive=unpack("<i", mesh[b"_pr"][:4])[0],
                size=np.frombuffer(wrapper[b"Bbs"], "<f8"),
                rgb=np.frombuffer(dict(_chunks(mesh[b"Cl0"]))[b"Cl3"], "<f4")[:3],
                vertices=np.frombuffer(arrays[0], "<f4").reshape(-1, 3),
                faces=np.frombuffer(arrays[1], "<i4").reshape(-1, 3),
                digest=sha256(b"".join(arrays)).hexdigest(),
            )


def compare(root):
    def fingerprints(scene):
        return {name: [a["digest"] for a in scene.parts(name)] for name in ECM}

    reference = fingerprints(Scene(asset(SCENE).read_bytes()))
    print(SCENE, reference)
    for relative, expected in COMPARISONS.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or "quarantine" in path.parts:
            raise ValueError(path)
        data = path.read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Scene version mismatch {path}")
        hashes = fingerprints(Scene(data))
        print(relative, expected, hashes)
        if hashes != reference:
            raise ValueError(f"ECM mismatch {relative}")


if __name__ == "__main__":
    import sys

    compare(Path(sys.argv[1]))
