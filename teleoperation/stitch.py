"""Feedback-controlled single stitch on a paired synthetic coupon."""

import numpy as np
import yaml

from kinematics.chain import exp, log
from simulation.coupon import CouponBench
from simulation.inspect_robot import run
from simulation.needle import geometry
from simulation.sources import ROOT

from .transfer import Goal
from .vision import VisualTransfer


def arc_plan(origin, markers, sheets, params):
    # First (negative X) branch of the two circle-plane intersections.
    r = np.linalg.norm(markers[0])
    ys = np.array(sheets["planes_y"])
    depth = origin[1] - ys
    if not 0 < depth[0] < depth[1] or depth[1] + params["draw_clearance"] >= r:
        raise ValueError("infeasible puncture depth")
    sites = np.column_stack(
        (origin[0] - np.sqrt(r * r - depth**2), ys, np.full(2, origin[2]))
    )
    if np.any(
        abs(sites[:, [0, 2]] - sheets["center_xz"])
        >= sheets["spacing"] * np.array([4.0, 7.0])
    ):
        raise ValueError("path misses coupon")
    # M5 is slightly beyond a perfect half circle in the scene mesh.
    tail = np.arctan2(markers[-1, 1], markers[-1, 0])
    finish = np.pi / 2 - tail + np.arcsin((depth[-1] + params["draw_clearance"]) / r)
    transfer = params["handover_angle"]
    if (
        not np.arcsin(depth[-1] / r) < transfer < np.pi / 2 - tail
        or not 0 < finish - transfer < np.pi
    ):
        raise ValueError("infeasible exchange angle")
    return sites, finish


def progress_gain(position_error, angle_error, settings):
    # A non-reversing version of the GVM law (Zhong and Liu, Eq. 29).
    scaled = np.hypot(
        position_error / settings["path_error_m"],
        angle_error / settings["path_error_rad"],
    )
    return float(np.clip(2 * np.exp(-np.log(2) * scaled) - 1, 0.0, 1.0))


def vertical_grasp(center, radius, a, tilt, sign, grasp_y=0.0073):
    t = np.eye(4)
    axis = np.array([*tilt, -1.0])
    axis /= np.linalg.norm(axis)
    tangent = np.array([-np.cos(a), -np.sin(a), 0])
    y = np.cross(axis, tangent)
    y *= sign * np.sign(y[0]) / np.linalg.norm(y)
    t[:3, :3] = np.column_stack([np.cross(y, axis), y, axis])
    t[:3, 3] = (
        center
        + radius * np.array([-np.sin(a), np.cos(a), 0])
        + axis * (0.0102 - grasp_y)
    )
    return t


class Stitch(VisualTransfer):
    stage = "s6"
    hint = "Hold F: pick / pierce / exchange / draw"
    feedback = True

    def make_plan(self):
        cfg = self.b.experiment
        center = np.array(cfg["center_m"])
        z = cfg["lift_m"]
        self.origin = center + [0, 0, z]
        r = np.linalg.norm(geometry()[2][0])
        self.target = self.origin + [-r, 0, 0]
        self.params = recipe = yaml.safe_load(
            (ROOT / "configs/stitch.yaml").read_text(encoding="utf-8")
        )
        self.sites, self.end_angle = arc_plan(
            self.origin, geometry()[2], self.b.pad.cfg, recipe
        )
        self.turn = recipe["handover_angle"]
        self.tracking = None
        self.curves = {}
        p = self.start.copy()
        plan = []
        O, H = recipe["open_grip"], cfg["hold_grip_rad"]

        def add(name, l, r, check):
            plan.append(Goal(name, p.copy(), np.array([l, r]), check))

        p[0, 2, 3] += 0.011
        add("Rise", O, O, "rack")
        p[1, :3, 3] = center + recipe["park_offset"]
        p[0] = vertical_grasp(
            center, r, recipe["donor_arc"], recipe["donor_slope"], 1, cfg["grasp_y_m"]
        )
        p[0, :3, 3] -= recipe["approach"] * p[0, :3, 2]
        add("Line up", O, O, "rack")
        p[0, :3, 3] += recipe["approach"] * p[0, :3, 2]
        add("Lower L", O, O, "rack")
        add("Pinch L", H, O, "L")
        p[0, 2, 3] += z
        add("Lift L", H, O, "L-air")
        if self.feedback:
            add("Visual aim", H, O, "L-air")

        def sweep(name, k, theta, l, r_, expect):
            self.curves[name] = (k, p[k].copy(), theta)
            R = exp([0.0, 0.0, theta])
            p[k, :3, :3] = R @ p[k, :3, :3]
            p[k, :3, 3] = self.origin + R @ (p[k, :3, 3] - self.origin)
            add(name, l, r_, expect)

        sweep("Drive", 0, self.turn, H, O, "L-air")
        T = exp([0.0, 0.0, self.turn])
        p[1] = vertical_grasp(
            self.origin,
            r,
            recipe["receiver_arc"],
            recipe["receiver_slope"],
            -1,
            cfg["grasp_y_m"],
        )
        p[1, :3, :3] = T @ p[1, :3, :3]
        p[1, :3, 3] = self.origin + T @ (p[1, :3, 3] - self.origin)
        p[1, :3, 3] -= recipe["approach"] * p[1, :3, 2]
        add("Line up R", H, O, "L-air")
        p[1, :3, 3] += recipe["approach"] * p[1, :3, 2]
        add("Lower R", H, O, "L-air")
        add("Receive", H, H, "LR")
        add("Let go L", O, H, "R")
        p[0, :3, 3] -= 0.014 * p[0, :3, 2]
        add("Lift clear", O, H, "R")
        sweep("Draw", 1, self.end_angle - self.turn, O, H, "R")
        return plan

    def guided_command(self, poses, q, speed):
        if self.phase == "Receive" and not self.fault:
            # Virtual jaw load cells, not needle pose. Unload the first pad
            # that touches before asking the donor to relinquish its grip.
            left, right = self.b.needle.load[2:]
            if abs(left - right) > 0.012 and min(left, right) < 0.005:
                correction = np.clip(0.00012 * (left - right), -0.000006, 0.000006)
                total = np.clip(self.centering + correction, -0.00035, 0.00035)
                dp = (total - self.centering) * poses[1][:3, 1]
                self.centering = float(total)
                for g in self.plan[self.index :]:
                    if g.name != "Draw":
                        g.pose[1, :3, 3] += dp
                self.curves["Draw"][1][:3, 3] += dp
            if speed == 1:
                # Long holds reduce the available preload in the compliant
                # contact model. Limit each pad's approach to 0.15 mm/s in
                # precision mode, leaving time for the centering response.
                cmd, arrived = super().guided_command(poses, q, speed)
                limit = 2 * 0.00015 / self.b.experiment["grasp_y_m"]
                cmd[1, 6] = np.clip(cmd[1, 6], -limit, limit)
                return cmd, arrived
        if self.phase not in self.curves or self.fault:
            return super().guided_command(poses, q, speed)
        k, start, total = self.curves[self.phase]
        now = poses[k]
        angle = log(now[:3, :3] @ start[:3, :3].T)[2]
        remain = total - angle
        omega = np.clip(1.5 * remain, -0.095 * speed, 0.095 * speed)
        R = exp([0.0, 0.0, angle])
        offset = R @ (start[:3, 3] - self.origin)
        delta = self.origin + offset - now[:3, 3]
        tilt = log(R @ start[:3, :3] @ now[:3, :3].T)
        gain = progress_gain(np.linalg.norm(delta), np.linalg.norm(tilt), self.params)
        self.tracking = dict(
            segment=self.phase,
            theta_rad=float(angle),
            gain=gain,
            radial_mm=float(np.linalg.norm(delta) * 1000),
            tilt_rad=float(np.linalg.norm(tilt)),
        )
        w = np.array([0.0, 0.0, omega * gain])
        v = np.cross(w, offset) + 4 * delta
        w += 3 * tilt
        out = np.zeros((2, 7))
        out[k, :3] = v * min(1.0, speed * 0.003 / max(np.linalg.norm(v), 1e-10))
        out[k, 3:6] = w
        return out, abs(remain) < 0.001 and np.linalg.norm(
            delta
        ) < 0.00003 and np.linalg.norm(tilt) < 0.001

    def telemetry(self):
        return dict(
            super().telemetry(), material=self.b.pad.metrics(), arc=self.tracking
        )

    def correct(self, images):
        if not self.pending:
            return
        self.pending = False
        from perception.stereo import TrackingLost

        try:
            obs = self.vision.observe(images)
        except TrackingLost as exc:
            self.fault = f"Optical stop - {exc}"
            return
        delta = self.target - obs.xyz[0]
        dist = np.linalg.norm(delta)
        self.observations.append(
            dict(
                phase=self.phase,
                tip=obs.xyz[0].tolist(),
                residual_mm=float(dist * 1000),
                markers=obs.used.tolist(),
                rms_px=obs.rms,
            )
        )
        if dist < 0.00030:
            start = self.curves["Drive"][1]
            shift = exp([0, 0, self.turn]) @ (
                self.plan[self.index].pose[0, :3, 3] - start[:3, 3]
            )
            for g in self.plan[self.index + 1 :]:
                g.pose[0, :3, 3] += shift
            start[:] = self.plan[self.index].pose[0]
            self.index += 1
        elif dist > 0.004 or len(self.observations) >= 6:
            self.fault = "Optical stop - aim did not converge"
        else:
            self.plan[self.index].pose[0, :3, 3] += delta * 0.7

    def update(self, keys, hand, speed):
        if self.phase in self.curves and 70 in keys and not self.fault:
            holder = self.curves[self.phase][0]
            if not self.b.contacts[holder]:
                self.fault = "Lost needle contact"
                self.stop()
        msg = super().update(keys, hand, speed)
        self.status += f"  holes {np.isfinite(self.b.pad.holes[:, 0]).sum()}/2  thread {self.b.pad.threaded.sum()}/2"
        return msg


class Mechanics(Stitch):
    stage = "s5"
    feedback = False


if __name__ == "__main__":
    run(Stitch, CouponBench)
