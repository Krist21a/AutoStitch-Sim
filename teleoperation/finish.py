"""Bimanual finishing with encoder servo, stopped RGB and pad force feedback."""

import numpy as np

from kinematics.chain import error
from perception.stereo import Stereo
from perception.strand import line_fit
from simulation.needle import geometry
from simulation.pad_plan import LIFT, START, needle_at
from simulation.sources import camera_rows

from .debug import Teleop
from .suture import limit_carriage


def unit(v):
    return v / np.linalg.norm(v)


def passive_relief(force, previous):
    """Hysteretic admittance when winding stalls under sustained contact.

    At 8 mN active advance is zero. A high sustained reaction may still
    unload the wrist against a virtual damper. The reaction then does
    non-negative work on the tool. This term supplies no work to the line.
    """
    norm = float(np.linalg.norm(force))
    if norm < 0.005:
        return np.zeros(3), 0
    count = previous + 1 if norm > 0.0075 or previous >= 10 else 0
    if count < 10:
        return np.zeros(3), count
    speed = min(0.001, 0.35 * (norm - 0.005))
    return force * (speed / norm), count


def grasp_line(pos, tangent, aim):
    x = unit(np.array(tangent))
    z = unit(np.array(aim) - x * (x @ aim))
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack((x, y, z))
    T[:3, 3] = pos + 0.0029 * z
    return T


class Finish(Teleop):
    def __init__(self, b, servo, mechanics, images):
        super().__init__(b)
        self.c = servo
        limit_carriage(self.c, b.entry)
        self.mech = mechanics
        self.cfg = mechanics.cfg
        self.fault = ""
        self.d = b.driver
        self.r = 1 - self.d
        self.phase = "Acquire"
        self.elapsed = 0
        self.stable = 0
        self.lost = np.zeros(2, dtype=int)
        self.loaded = set()
        self.grip = b.observe()[:, 10].copy()
        self.goals = self.fk()
        self.targets = self.goals
        self.sequence = 0
        self.sign = 1 if b.entry else -1
        self.center = b.rows[1].copy()
        self.sensors = np.zeros((2, 5))
        self.estimate(images)
        self.request("Align swage")

    def fk(self):
        return np.stack(
            [c.state(q)[0] for c, q in zip(self.c.chains, self.b.observe())]
        )

    def estimate(self, images):
        b = self.b
        origin = b.rows[-1] + [0, 0, LIFT]
        pose = needle_at(origin, START, b.entry)
        tail = pose[:3, 3] + pose[:3, :3] @ geometry()[2][-1]
        model = Stereo(camera_rows(), geometry()[2])
        # Nominal needle circle against the stock pad, and the known start
        # cleat. Only use this geometry to define a search corridor.
        a = b.anchor
        root = b.rows[0] + [self.sign * 0.007, 0, -0.0087]
        t0 = unit(a - root)
        center0 = a + 0.48 * (root - a) - [0, 0, 0.001]
        t1 = unit(np.array([self.sign * 0.06, 0, -1.0]))
        center1 = tail + 0.017 * t1
        p0, n0 = line_fit(images, model, center0, t0, 0.004)
        p1, n1 = line_fit(images, model, center1, t1, 0.003)
        self.views = [n0, n1]
        self.take = grasp_line(p1, t1, [self.sign * 0.5, -1, 0])
        self.start = grasp_line(p0, t0, [-self.sign * 0.2, -1, -0.3])
        self.sites = np.array([p0, p1])

    def request(self, phase):
        self.phase = phase
        self.elapsed = self.stable = 0
        r, d = self.r, self.d
        if phase == "Align swage":
            self.goals[r] = self.take.copy()
            self.goals[r, :3, 3] -= 0.007 * self.take[:3, 2]
        elif phase == "Advance swage":
            self.goals[r] = self.take
        elif phase == "Pinch swage":
            self.grip[r] = self.cfg["grip_rad"]
        elif phase == "Park needle":
            tray = np.array(self.b.experiment["return_tray"])
            self.goals[d, :2, 3] = tray[:2]
        elif phase == "Level needle":
            self.goals[d] = grasp_line(
                self.goals[d, :3, 3], [self.sign, 0, 0], [-self.sign * 0.2, -0.5, -1.0]
            )
        elif phase == "Deposit needle":
            self.grip[d] = 0.49
        elif phase == "Clear tray":
            self.goals[d, :3, 3] -= self.goals[d, :3, 2] * 0.012
        elif phase == "Align tail":
            self.grip[d] = 0.29
            self.goals[d] = self.start.copy()
            self.goals[d, :3, 3] -= 0.009 * self.start[:3, 2]
        elif phase == "Advance tail":
            self.goals[d] = self.start
        elif phase == "Pinch tail":
            self.grip[d] = self.cfg["grip_rad"]
        elif phase == "Tension":
            self.pulled = 0.0
            self.bearing = np.zeros(2)
            self.taut = 0
            self.pull_begin = self.fk()
        elif phase == "Wrap start":
            # Set the mandrel from the incision frame. Its position stays
            # encoder-controlled while the other wrist orbits the distal jaws.
            self.goals = self.fk()
            # Location and attitudes are in the incision frame. Retain the
            # earlier tip-side orbit as an explicit negative control.
            orbit = self.cfg.get("orbit")
            if orbit:
                center = np.asarray(orbit["mandrel_m"], dtype=float).copy()
                center[0] *= -self.sign
                a, z, b = orbit["slope"]
                self.orbit = orbit["radius_m"]
                self.axial = orbit["axial_m"]
            else:
                center = [self.sign * 0.004, -0.002, 0.0065]
                a, z, b = 1.0 / 3.0, 0.35, 1.0 / 1.4
                self.orbit = 0.0085
                self.axial = 0.001
            self.goals[d] = grasp_line(
                self.center + center, [-self.sign * z, 0.0, 1.0], [-self.sign, -a, -z]
            )
            self.goals[r] = grasp_line(
                self.center, [0.0, 0.0, -1.0], [self.sign, -b, 0.0]
            )
            axis = self.goals[d, :3, 2]
            self.radial = unit(np.cross([0.0, 0.0, 1.0], axis)) * (-self.sign)
            self.quad = np.cross(axis, self.radial)
            self.goals[r, :3, 3] = (
                self.goals[d, :3, 3] + self.axial * axis + self.orbit * self.radial
            )
            self.angle = 0.0
            self.prev_angle = 0.0
        elif phase == "Wind":
            self.angle = 0.0
            self.overload_ticks = 0
        elif phase == "Oppose":
            self.taut = 0
            self.pulled = 0.0
            self.bearing = np.zeros(2)
            self.pull_begin = self.fk()
        elif phase == "Open":
            self.grip[:] = 0.27
            self.loaded.clear()
        elif phase == "Relax":
            self.release_time = self.b.d.time

    def guided_command(self, poses, q, speed):
        delta = np.array([error(g, t) for g, t in zip(self.goals, poses)])
        grip = self.grip - q[:, 10]
        slow = self.phase.startswith("Advance")
        ready = (
            np.max(abs(delta[:, :3])) < 0.000012
            and np.max(abs(delta[:, 3:])) < 0.001
            and np.max(abs(grip)) < 0.00009
        )
        for x, limit, acc in (
            (delta[:, :3], 0.004 if slow else 0.012, 0.015),
            (delta[:, 3:], 0.21, 0.20),
        ):
            norm = np.linalg.norm(x, axis=1)
            x *= np.minimum(
                5.0,
                np.minimum(limit, 0.75 * np.sqrt(2 * acc * norm))
                / np.maximum(norm, 1.0e-12),
            )[:, None]
        cap = np.minimum(0.26, 0.75 * np.sqrt(abs(grip)))
        cmd = np.column_stack((delta, np.clip(6.0 * grip, -cap, cap)))
        if self.phase in ("Tension", "Oppose"):
            # Slow down continuously with the measured fingertip reaction.
            target = self.cfg["pull_n"]
            axes = np.array([[-0.14, 0.0, 1.0], [0.08, 0.04, 1.0]])
            if self.phase == "Oppose":
                axes = np.array([[0.77, 0.0, 0.68], [-0.77, 0.0, 0.68]])
            tension = np.linalg.norm(self.sensors[:, 2:], axis=1)
            rates = np.clip(1.1 * (target - tension), -0.001, 0.0025)
            cmd[:, :3] = rates[:, None] * axes
            # Let each wrist follow the transverse force tending to
            # lever the strand out over the end of a jaw.
            for k, pose in enumerate(poses):
                n = pose[:3, 1]
                residual = self.sensors[k, 2:] @ n
                self.bearing[k] = (
                    0.92 * self.bearing[k] + (0.08 if k == self.r else -0.08) * residual
                )
                cmd[k, 3:6] = pose[:3, 2] * np.clip(340 * self.bearing[k], -0.14, 0.14)
            self.taut = self.taut + 1 if tension.min() > 0.85 * target else 0
            self.pulled = np.linalg.norm(
                np.asarray(poses)[:, :3, 3] - self.pull_begin[:, :3, 3], axis=1
            ).max()
            limit = 0.015
            if self.phase == "Oppose":
                # Encoder excursion is an independent stop. A strand
                # wrapped around the mandrel may carry substantial load
                # without a high net force at the pinching pads.
                orbit = self.cfg.get("orbit")
                limit = orbit.get("oppose_m", 0.010) if orbit else 0.022
            ready = bool(self.taut >= 8 or self.pulled > limit)
            self.goals[:] = poses
        if self.phase == "Wind":
            r, d = self.r, self.d
            axis = poses[d][:3, 2]
            v = poses[r][:3, 3] - poses[d][:3, 3] - self.axial * axis
            angle = np.arctan2(v @ self.quad, v @ self.radial)
            self.angle += np.arctan2(
                np.sin(angle - self.prev_angle), np.cos(angle - self.prev_angle)
            )
            self.prev_angle = angle
            unit_v = unit(v - axis * (axis @ v))
            remaining = 2 * np.pi - self.angle
            rate = min(0.55, max(0.0, remaining * 2.0))
            reaction = np.linalg.norm(self.sensors[r, 2:])
            rate *= np.clip((0.008 - reaction) / 0.004, 0.0, 1.0)
            follow = 3.0 * (self.orbit * unit_v - v)
            relief, self.overload_ticks = passive_relief(
                self.sensors[r, 2:], self.overload_ticks
            )
            cmd[r, :3] = follow + rate * self.orbit * np.cross(axis, unit_v) + relief
            cmd[r, :3] *= min(1.0, 0.006 / max(1e-9, np.linalg.norm(cmd[r, :3])))
            ready = remaining < 0.015 and np.linalg.norm(follow) < 0.00025
        return cmd, ready

    def transition(self):
        phases = [
            "Align swage",
            "Advance swage",
            "Pinch swage",
            "Park needle",
            "Level needle",
            "Deposit needle",
            "Clear tray",
            "Align tail",
            "Advance tail",
            "Pinch tail",
            "Tension",
            "Open",
            "Relax",
            "Done",
        ]
        if self.cfg.get("wrap", True):
            phases[phases.index("Open") : phases.index("Open")] = [
                "Wrap start",
                "Wind",
                "Oppose",
            ]
        k = phases.index(self.phase)
        if self.phase.startswith("Pinch"):
            hand = self.r if self.phase == "Pinch swage" else self.d
            if self.sensors[hand, :2].min() < 0.00025:
                raise ValueError("No bilateral filament pressure: " + "LR"[hand])
            self.mech.release(hand)
            self.loaded.add(hand)
        if self.phase == "Clear tray" and not self.mech.docked:
            raise ValueError("Needle missed return tray")
        if self.phase == "Relax" and self.b.d.time - self.release_time < 3.21:
            return
        self.request(phases[k + 1])

    def telemetry(self):
        return {
            "phase": self.phase,
            "fault": self.fault,
            "force_mN": (self.sensors * 1000).tolist(),
            "bearing_rad": float(getattr(self, "angle", 0.0)),
            "observed_views": self.views,
            "overload_ticks": getattr(self, "overload_ticks", 0),
        }

    def update(self, keys, hand=0, speed=2):
        if self.fault or self.phase == "Done":
            return self.fault
        try:
            t = self.b.d.time
            msg = super().update(keys, hand, speed)
            if msg:
                raise ValueError(msg)
            self.mech.step(self.b.d.time - t)
            self.sensors[:] = self.mech.tactile
            for k in self.loaded:
                self.lost[k] = (
                    self.lost[k] + 1 if min(self.sensors[k, :2]) < 0.00005 else 0
                )
                if self.lost[k] >= 5:
                    raise ValueError("Filament slipped: " + "LR"[k])
            if (
                self.phase
                in (
                    "Align swage",
                    "Advance swage",
                    "Pinch swage",
                    "Park needle",
                    "Level needle",
                )
                and not self.b.contacts[self.d]
            ):
                raise ValueError("Needle dropped before deposit")
            if self.preparing:
                self.elapsed += 1
                if self.elapsed > 2700:
                    raise ValueError("No progress: " + self.phase)
                self.stable = self.stable + 1 if self.ready else 0
                if self.stable >= 6:
                    self.transition()
            self.status = (
                self.phase
                + "  pads mN "
                + str((self.sensors[:, :2] * 1000).round(2).tolist())
            )
        except (ValueError, RuntimeError) as exc:
            self.fault = str(exc)
            self.stop()
        return self.fault
