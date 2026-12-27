import csv
import json
import xml.etree.ElementTree as E
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

from .mounts import layout
from .sources import CAM, ROOT, SCENE, B, asset, sha

OUT = ROOT / "models/generated"
I = np.eye(4)


def T(p=(0, 0, 0), r=(0, 0, 0)):
    a = I.copy()
    a[:3, :3] = Rotation.from_euler("xyz", r).as_matrix()
    a[:3, 3] = p
    return a


def vec(a):
    return " ".join(map(str, a))


def pose(a):
    return dict(
        pos=vec(a[:3, 3]),
        quat=vec(np.roll(Rotation.from_matrix(a[:3, :3]).as_quat(), 1)),
    )


def origin(e):
    o = e.find("origin")
    return T(*[list(map(float, o.get(k, "0 0 0").split())) for k in ("xyz", "rpy")])


def node(root, tag, **attrs):
    return E.SubElement(root, tag, {k: str(v) for k, v in attrs.items()})


def body(parent, name, a=I):
    return node(parent, "body", name=name, **pose(a))


def joint(b, name, slide=False):
    node(b, "joint", name=name, type="slide" if slide else "hinge", axis="0 0 1")
    # Numerical placeholders for the kinematic backend only.
    node(b, "inertial", pos="0 0 0", mass="1", diaginertia="0.01 0.01 0.01")


def proxy(b, name, typ, size, a=I, **kw):
    node(
        b,
        "geom",
        type=typ,
        name=name,
        size=size,
        rgba=".93 .31 .1 .4",
        group=3,
        **({} if "fromto" in kw else pose(a)),
        **kw,
    )


def visual(b, name, m, a=I, color=".64 .7 .74"):
    node(b, "geom", name=name, type="mesh", mesh=m, rgba=color + " 1", **pose(a))


def add_workspace(w, assets):
    from .scene_geometry import BASES, ECM, EYES, PHANTOM, SUPPORT, Scene

    scene = Scene(asset(SCENE).read_bytes())
    for alias in ("BenchTop", *BASES, *("Scope_" + n for n in SUPPORT)):
        (part,) = scene.parts(alias)
        name = (
            "bench"
            if alias == "BenchTop"
            else ("stand_" + alias if alias in BASES else alias.lower())
        )
        size = part["size"] / 2
        kind = {3: "box", 5: "cylinder"}[part["primitive"]]
        node(
            w,
            "geom",
            name=name,
            type=kind,
            size=vec(size if kind == "box" else size[[0, 2]]),
            rgba=vec(part["rgb"]) + " 1",
            **pose(scene.world(alias) @ part["frame"]),
        )

    # The source contains two identical overlapping copies of the visual ECM.
    # Keep one, plus the three separate convex collision pieces.
    for alias in (*ECM, *PHANTOM):
        parts = list(scene.parts(alias))
        if alias == ECM[0]:
            a, b = parts
            if any(not np.array_equal(a[k], b[k]) for k in ("frame", "digest", "rgb")):
                raise ValueError("Different ECM surfaces")
            parts = [a]
        for i, part in enumerate(parts):
            collision = alias == ECM[1]
            name = f"scope_ecm_{i}" if collision else alias
            node(
                assets,
                "mesh",
                name=name,
                inertia="shell",
                vertex=vec(part["vertices"].ravel()),
                face=vec(part["faces"].ravel()),
            )
            node(
                w,
                "geom",
                name=name,
                type="mesh",
                mesh=name,
                group=3 if collision else 0,
                rgba=".93 .31 .1 .4" if collision else vec(part["rgb"]) + " 1",
                **pose(scene.world(alias) @ part["frame"]),
            )

    # Match the order in VisionCycle/launch.lua by alias, not serialization order.
    rows = np.loadtxt(asset(CAM), delimiter=",", encoding="utf-8")
    for eye, row in zip(EYES, rows, strict=True):
        (width, height), (_, angle, near, far), world = scene.eye(eye)
        if not (
            np.allclose(row[:3], [width, height, angle], atol=1e-10, rtol=0)
            and np.allclose(row[3:], world[:3].ravel(), atol=1e-10, rtol=0)
        ):
            raise ValueError(f"Scene and two7 disagree for {eye}")
        focal = max(width, height) / (2 * np.tan(row[2] / 2))
        fovy = np.degrees(2 * np.arctan(height / (2 * focal)))
        # CoppeliaSim left/up/forward -> MuJoCo right/up/back.
        world[:3] = row[3:].reshape(3, 4)
        node(
            w,
            "camera",
            name=eye,
            mode="fixed",
            resolution=vec([width, height]),
            ipd=0,
            fovy=fovy,
            user=vec([near, far]),
            **pose(world @ np.diag([-1, 1, -1, 1])),
        )


def generate(cfg, folder=OUT):
    folder.mkdir(exist_ok=True, parents=True)
    xml = E.Element("mujoco", model="AutoStitch")
    node(xml, "compiler", angle="radian", inertiafromgeom="false")
    node(xml, "option", gravity="0 0 0", timestep=cfg["provisional"]["physics_dt"])
    node(node(xml, "default"), "geom", contype=0, conaffinity=0)
    v = node(xml, "visual")
    node(v, "global", offwidth=1920, offheight=1080)
    node(v, "map", znear=0.0002, zfar=12)
    node(
        v,
        "headlight",
        ambient=".39 .39 .41",
        diffuse=".26 .26 .26",
        specular=".10 .10 .10",
    )
    assets = node(xml, "asset")
    node(
        assets,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".86 .89 .92",
        rgb2=".56 .62 .68",
        width=256,
        height=256,
    )
    w = node(xml, "worldbody")
    node(
        w,
        "light",
        pos="-1 -1 3",
        dir=".3 .3 -1",
        diffuse=".30 .29 .27",
        specular=".07 .07 .07",
        type="directional",
    )
    node(
        w,
        "light",
        pos="1 1 2",
        dir="-.5 -.5 -1",
        diffuse=".14 .145 .15",
        specular=".04 .04 .04",
        castshadow="false",
    )
    add_workspace(w, assets)
    report = {}

    @lru_cache(None)
    def mesh(path, scale=1.0, split=False, tube_end=None):
        p = asset(path)
        s = trimesh.load_scene(p, process=False)
        out = []
        for i, g in enumerate(s.dump() if split else [s.to_geometry()]):
            g.apply_scale(scale)
            name = p.stem + "_" + str(i) + sha(p)[:8]
            data = dict(
                input=path, scale=scale, before=len(g.faces), bounds=g.bounds.tolist()
            )
            if tube_end is not None:
                # The generic 4670 has a straight tube extending out of the
                # back of the Si. Terminate its proximal ring *inside* the
                # housing. Preserve all wrist details and tube cross sections.
                if p.stem != "roll_4670":
                    raise ValueError("Only the generic roll tube has a proximal ring")
                y = g.vertices[:, 1]
                ring = y > tube_end
                if not (
                    0.38 < tube_end < 0.46
                    and ring.any()
                    and np.ptp(y[ring]) < 1e-5
                    and y[~ring].max() < 0.040
                ):
                    raise ValueError("Unexpected roll tube geometry")
                data["proximal_ring_m"] = [float(y.max()), float(tube_end)]
                g.vertices[ring, 1] = tube_end
            g.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=9)
            g.update_faces(g.nondegenerate_faces(height=1e-10))
            g.remove_unreferenced_vertices()
            if not g.is_winding_consistent:
                g.fix_normals()
            data.update(after=len(g.faces), final=g.bounds.tolist())
            report[name] = data
            ext = ".obj" if len(g.faces) > 200000 else ".stl"
            if ext == ".obj":
                (folder / (name + ext)).write_text(
                    trimesh.exchange.obj.export_obj(
                        g, include_texture=False, include_color=False
                    ),
                    encoding="utf-8",
                    newline="\n",
                )
            else:
                g.export(folder / (name + ext))
            node(assets, "mesh", name=name, file=name + ext, inertia="shell")
            out.append(
                (
                    name,
                    vec(np.minimum(1, np.array(g.visual.material.main_color[:3]) / 180))
                    if split
                    else "",
                )
            )
        return out

    def one(path, scale=1.0):
        return mesh(path, scale)[0][0]

    cad = T([0.13164606, 0.05658193, 0.05503783])
    cad[:3, :3] = Rotation.from_quat(
        [0.99807444, -0.04525206, 0.00813704, -0.04163464]
    ).as_matrix()
    with (B / "reports/assembly_crosscheck.csv").open(encoding="utf-8-sig") as f:
        parts = list(csv.DictReader(f))
    arms, _ = layout(cfg["provisional"]["mounting"])
    for side, a in arms.items():
        spec = cfg["arms"][side]
        if [spec[k] for k in ("model", "operator_hand", "scene_id")] != [
            a["model"],
            a["new_operator_by_model"],
            a["scene_object"],
        ]:
            raise ValueError(spec)
        A = np.array(a["scene_fixed_links"]).reshape(-1, 4, 4)
        ur = "assets/ur_description/"
        robot = E.parse(asset(ur + a["model"] + ".urdf"))
        links = {k.get("name"): k for k in robot.findall("link")}
        joints = [j for j in robot.findall("joint") if j.get("type") == "revolute"]
        base = A[0] @ np.linalg.inv(origin(joints[0]))
        b = body(w, side + "base", base)
        for i, j in enumerate([None] + joints):
            if i:
                f = origin(j)
                if not np.allclose(base @ f if i == 1 else f, A[i - 1], atol=1e-7):
                    raise ValueError((side, i, f, A[i - 1]))
                b = body(b, side + str(i), f)
                joint(b, side + str(i))
            link = links[j.find("child").get("link") if i else "base_link_inertia"]
            for typ in ["visual", "collision"]:
                g = link.find(typ)
                path = ur + g.find("geometry/mesh").get("filename")
                if typ == "visual":
                    for k, (mid, color) in enumerate(mesh(path, 1.0, True)):
                        visual(b, f"{side}ur{i}_{k}", mid, origin(g), color)
                else:
                    proxy(
                        b, side + "p" + str(i), "mesh", "1", origin(g), mesh=one(path)
                    )
        slide = body(b, side + "7", A[6])
        joint(slide, side + "7", True)
        for part in parts:
            alias = part["alias"]
            name = side + Path(alias).stem
            moving = part["insertion_group"] == "carriage"
            parent = slide if moving else b
            x = np.linalg.inv(A[6]) if moving else I
            col = (
                ".81 .84 .88"
                if "shell" in alias
                else ".28 .32 .36"
                if "motor" in alias
                else ".59 .63 .69"
            )
            if alias.startswith("drive_disk"):
                idx = int(alias.split("_")[2])
                c = T(
                    [
                        [-0.016, 0.016, 0.016, -0.016][idx - 1],
                        -0.0682 + (-0.016 if idx < 3 else 0.016),
                        0.10105,
                    ]
                )
                parent = body(slide, side + "disk" + str(idx), x @ c)
                joint(parent, side + "disk" + str(idx))
                x = np.linalg.inv(c)
                col = ".36 .55 .72"
            visual(
                parent, name, one("assets/adapter/stl/" + alias, 0.001), x @ cad, col
            )
        for sign in (-1, 1):
            proxy(
                b,
                side + "p6wall" + str(sign),
                "box",
                ".003 .254 .036",
                T([sign * 0.039, -0.0798, 0.038]),
            )
        proxy(b, side + "p6rail", "box", ".036 .254 .005", T([0, -0.0798, 0.007]))
        proxy(
            slide,
            side + "p7",
            "box",
            ".036 .043 .045",
            np.linalg.inv(A[6]) @ T([0, -0.0682, 0.056]),
        )
        tool = spec["tool_id"]
        wrist, tip = {420006: ("0091", "006"), 420172: ("0107", "172")}[tool]
        standard = tool == 420006
        h = np.pi / 2

        def instrument(b, path, x, scale=1.0, color=".63 .68 .72"):
            visual(
                b,
                side + Path(path).stem,
                one("assets/endowrist/dvrk/meshes/instruments/" + path + ".obj", scale),
                x,
                color,
            )

        # The Si OBJ is referenced to the centre of its four drive inputs,
        # not to joint 8 or the 467 mm nominal JHU wrist. Preserve the current
        # shaft centreline and register along it to the CAD drive pattern.
        disk_center = np.array([0.0, -0.0682, 0.10105])
        flange_roll = A[6] @ A[7]
        drive_z = (disk_center - flange_roll[:3, 3]) @ flange_roll[:3, 2]
        # Local OBJ +X is distal; -Y is the drive face. The JHU visual origin
        # needs a half turn about the shaft for this adapter (no joint offset).
        housing = A[7] @ T([0, 0, drive_z], [0, 0, np.pi]) @ T(r=[0, -h, h])
        instrument(slide, "housing/Si/housing_Si", housing, color=".73 .78 .83")
        proxy(
            slide,
            side + "p7shell",
            "box",
            ".04774 .01734 .03670",
            housing @ T([0.0036925, -0.000826, 0]),
        )
        # Stationary front guide; the shaft passes through its bore, the Si
        # housing cannot. Account for this pair even though the bodies adjoin.
        proxy(
            b,
            side + "p6guide",
            "cylinder",
            ".01225 .0165",
            T([-0.000095, 0.1625, 0.1165], [-h, 0, 0]),
        )
        roll = body(slide, side + "8", A[7])
        joint(roll, side + "8")
        visual_origin = A[8][2, 3] + 0.02975
        tube_start = drive_z + 0.0306  # inside the Si outlet, OBJ X=30.6 mm
        tube = mesh(
            "assets/endowrist/dvrk/meshes/instruments/roll/4670/roll_4670.obj",
            0.1,
            tube_end=visual_origin - tube_start,
        )[0][0]
        visual(
            roll,
            side + "roll_4670",
            tube,
            T([0, 0, visual_origin], [-h, 0, h]),
            ".25 .29 .33",
        )
        proxy(
            roll, side + "p8", "capsule", ".0044", fromto=f"0 0 {tube_start} 0 0 .448"
        )
        for n, z in [("rod0", 0), ("rod1", 0.45213)]:
            node(roll, "site", name=side + n, pos=f"0 0 {z}", size=".001", group=4)
        pitch = body(roll, side + "9", A[8])
        joint(pitch, side + "9")
        instrument(
            pitch,
            "wrist_pitch/" + wrist + "/wrist_pitch_" + wrist,
            T(r=[0, 0, h]) @ T([0.0295 if standard else 0.039, 0, 0], [0, h, h]),
            0.1,
        )
        proxy(pitch, side + "p9", "capsule", ".0033", fromto="0 0 0 0 .009 0")
        yaw = body(pitch, side + "10", A[9])
        joint(yaw, side + "10")
        instrument(
            yaw,
            "wrist_yaw/" + wrist + "/wrist_yaw_" + wrist,
            T([0, 0, -0.000236])
            if standard
            else T([0, -0.0206, -0.00005065], [2 * h, 0, 2 * h]),
            1 if standard else 0.1,
        )
        node(yaw, "site", name=side + "scene_arm_output", size=".001", group=4)
        node(
            yaw,
            "site",
            name=side + "tcp",
            size=".001",
            group=4,
            **pose(T([0, 0.0102 if standard else 0.021, 0], [0, h, h])),
        )
        for j in [1, 2]:
            leaf = body(yaw, side + "leaf" + str(j))
            joint(leaf, side + "jaw" + str(j))
            instrument(
                leaf,
                f"tip/{tip}/tip_{tip}_{j}",
                I if standard else T([0, 0.021, 0], [0, 2 * h, 2 * h]),
                1 if standard else 0.1,
            )
            proxy(
                leaf,
                side + "p10jaw" + str(j),
                "capsule",
                ".0015",
                fromto=f"0 .001 0 0 {0.0085 if standard else 0.020} 0",
            )
        node(
            w,
            "site",
            name=side + "port",
            pos=vec(a["scene_port_m"]),
            size=".005",
            rgba="1 .48 .04 1",
            group=4,
        )
    (folder / "mesh.json").write_text(
        json.dumps(report), encoding="utf-8", newline="\n"
    )
    E.ElementTree(xml).write(folder / "bench.xml", encoding="utf-8")
    return folder / "bench.xml"


if __name__ == "__main__":
    import mujoco

    print(
        mujoco.MjModel.from_xml_path(
            str(
                generate(
                    yaml.safe_load(
                        (ROOT / "configs/bench.yaml").read_text(encoding="utf-8")
                    )
                )
            )
        ).ngeom
    )
