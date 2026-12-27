"""Intermittent stereo observations and continuous arc control for running sutures."""

import numpy as np
from scipy.optimize import least_squares

from kinematics.chain import exp, log
from perception.stereo import TrackingLost
from simulation.inspect_robot import run
from simulation.mounts import INSTALLED
from simulation.pad_plan import (
    END,
    EXCHANGE,
    LIFT,
    OPEN,
    START,
    grasp,
    needle_at,
    park,
    shifted,
)
from simulation.suture import PadBench

from .stitch import progress_gain
from .transfer import Goal
from .vision import VisualTransfer


def limit_carriage(servo, entry):
    # The carriage hits its fixed guide before the bare slide joint's
    # nominal upper stop. Give the existing joint brake that earlier stop
    # so acceleration limits can be met before the distance damper binds.
    # Keep the shared model limits and collision checks unchanged.
    servo.limit = servo.limit.copy()
    # The final command can be zero while the interpolated ramp is
    # still carrying the previous slide speed. Reserve that last half
    # tick of travel at maximum deceleration on the continuous bench.
    reserve = 0.5 * servo.acc[6] * servo.dt**2 if getattr(servo.b, "finishing", False) else 0.0
    servo.limit[6::11, 1] = np.minimum(servo.limit[6::11, 1], 0.154 - reserve)
    if entry == 0:
        servo.limit[6::11, 0] = np.maximum(servo.limit[6::11, 0], 0.005 + reserve)


class RunningSuture(VisualTransfer):
    stage = "s7"
    hint = "F run | R drive > L draw > R return"

    def reset(self):
        super().reset()
        limit_carriage(self.c, self.b.entry)

    def make_plan(self):
        self.vision.fit_disk = True
        self.arcs = {}
        self.shots = {}
        self.close = {}
        self.actions = []
        self.completed = 0
        self.tracking = None
        self.corrections = 0
        self.elapsed = 0
        self.profile = getattr(self.b, "fixture", {}).get("suture")
        sites = self.b.sites
        entry = self.b.entry
        d = self.driver = self.b.driver
        r = self.receiver = 1 - d
        D = self.drive_side = "LR"[d]
        R = self.draw_side = "LR"[r]
        self.hint = f"F run | {D} drive > {R} draw > {D} return"
        self.status = f"Ready  |  {D} preloaded  |  0/3"
        self.params = dict(path_error_m=0.0005, path_error_rad=0.025)
        plans = []
        p = self.start.copy()
        hold = self.b.experiment["hold_grip_rad"]
        grips = np.full(2, OPEN)
        grips[d] = hold

        def add(name, state):
            self.actions.append(name)
            plans.append(Goal(f"{i + 1} {name}", p.copy(), grips.copy(), state))

        def arc(name, k, o, angle):
            angle = angle if entry else -angle
            self.arcs[len(plans)] = (k, o, p[k].copy(), angle)
            U = exp([0, angle, 0])
            p[k, :3, :3] = U @ p[k, :3, :3]
            p[k, :3, 3] = o + U @ (p[k, :3, 3] - o)
            add(name, "LR"[k])

        def shot(name, k, o, theta):
            self.shots[len(plans)] = k, needle_at(o, theta, entry)
            add(name, "LR"[k])

        def take(k, center):
            other = 1 - k
            who = "LR"[k]
            before = "LR"[other]
            t = grasp(sites[k], center, EXCHANGE, entry, profile=self.profile)
            p[k] = shifted(t, -0.007 * t[:3, 2])
            add("Align " + who, before)
            p[k] = t
            add("Approach " + who, before)
            grips[k] = hold
            self.close[len(plans)] = k
            add(("Return " if k == d else "Receive ") + who, "LR")
            grips[other] = OPEN
            add("Release " + before, who)
            t = p[other]
            # Backing out along the tilted driver jaw would lower its wrist
            # toward the pad. Withdraw parallel to the pad after opening.
            retreat = -0.008 * t[:3, 2]
            if other == d:
                retreat[2] = 0.0
            p[other] = shifted(t, retreat)
            add("Withdraw " + before, who)
            p[other] = park(sites[other], o, entry, profile=self.profile)
            add("Clear " + before, who)

        for i, o in enumerate(self.b.rows):
            high = o + [0, 0, LIFT]
            if i:
                p[r] = park(sites[r], o, entry, profile=self.profile)
                p[d] = grasp(entry, o + [0, 0, 0.002], START, entry, profile=self.profile)
                add("Index " + D, D)
            shot("Aim " + D, d, o, START)
            p[d] = grasp(entry, o, START, entry, profile=self.profile)
            arc("Drive " + D, d, o, EXCHANGE - START)
            take(r, o)
            arc("Draw " + R, r, o, END - EXCHANGE)
            p[r] = shifted(p[r], [0, 0, LIFT])
            add("Lift " + R, R)
            arc("Reorient " + R, r, high, EXCHANGE - END)
            shot("Aim return", r, high, EXCHANGE)
            take(d, high)
            arc("Reset " + D, d, high, START - EXCHANGE)
        return plans

    def check_goal(self, goal):
        return np.array_equal(self.b.contacts, [a in goal.expect for a in "LR"])

    def complete_goal(self, goal):
        if self.index in self.shots:
            self.pending = True
        else:
            if self.actions[self.index] in (
                "Drive " + self.drive_side,
                "Draw " + self.draw_side,
            ):
                # Independent simulator interlock can veto progress, never
                # generate a pose, a grasp or a correction.
                pad = self.b.pad
                crosses = (
                    pad.tip
                    if self.actions[self.index] == "Drive " + self.drive_side
                    else pad.tail
                )
                if len(crosses) != 4 * (self.completed + 1):
                    self.fault = "Incomplete pad traversal"
                    return
            if self.actions[self.index] == "Reset " + self.drive_side:
                self.completed += 1
            self.next_phase()

    def next_phase(self):
        self.index += 1
        self.centering = 0.0
        self.elapsed = 0
        self.tracking = None

    def retarget(self, k, nominal, actual):
        # Propagate a measured change in grasp frame only while this tool owns
        # the needle. Independent receiver waypoints stay in the pad frame.
        diff = np.linalg.inv(nominal) @ actual
        for j in range(self.index + 1, len(self.plan)):
            if self.actions[j] == "Clear " + "LR"[k] or (
                j - 1 in self.shots and j - 1 > self.index
            ):
                break
            if j in self.arcs and self.arcs[j][0] == k:
                hand, o, start, theta = self.arcs[j]
                self.arcs[j] = hand, o, start @ diff, theta
            self.plan[j].pose[k] = self.plan[j].pose[k] @ diff

    def correct(self, images):
        self.pending = False
        k, goal = self.shots[self.index]
        try:
            obs = self.vision.observe(images)
        except TrackingLost as exc:
            self.fault = f"Optical stop - {exc}"
            return
        fk = self.c.chains[k].state(self.b.observe()[k])[0]
        angle = START if k == self.driver else EXCHANGE
        nominal = grasp(self.b.sites[k], goal[:3, 3], angle, self.b.entry, profile=self.profile)
        predicted = fk @ np.linalg.inv(nominal) @ goal
        ids = obs.used

        def estimate(x):
            t = predicted.copy()
            t[:3, :3] = exp(x[:3]) @ t[:3, :3]
            t[:3, 3] += x[3:]
            return t

        def residual(x):
            w = estimate(x)
            uv = self.vision.project(self.vision.model[ids] @ w[:3, :3].T + w[:3, 3])
            return np.r_[
                (uv - obs.uv[:, ids]).ravel() / 0.30, x[:3] / 0.012, x[3:] / 0.00022
            ]

        fit = least_squares(
            residual, np.zeros(6), loss="soft_l1", x_scale="jac", max_nfev=60
        )
        w = estimate(fit.x)
        r = log(goal[:3, :3] @ w[:3, :3].T)
        delta = goal[:3, 3] - w[:3, 3]
        d = np.linalg.norm(delta)
        tilt = np.linalg.norm(r)
        marker_error = self.vision.model @ (goal[:3, :3] - w[:3, :3]).T + delta
        worst = np.max(np.linalg.norm(marker_error, axis=1))
        count = sum(ob["phase"] == self.phase for ob in self.observations)
        self.observations.append(
            dict(
                phase=self.phase,
                sequence=self.sequence,
                markers=ids.tolist(),
                rms_px=float(obs.rms),
                pose=w.tolist(),
                residual_mm=float(worst * 1000),
                center_mm=float(d * 1000),
                tilt_deg=float(np.degrees(tilt)),
            )
        )
        if (
            not fit.success
            or np.linalg.norm(obs.pose[:3, 3] - predicted[:3, 3]) > 0.002
            or d > 0.004
            or tilt > 0.1
            or count >= 7
        ):
            self.fault = "Optical stop - inconsistent pose or correction limit"
        elif (
            worst < 0.00030
            and tilt < 0.02
            and not (
                k == self.receiver
                and count == 0
                and (
                    self.b.mounting == INSTALLED
                    and self.b.entry
                    or min(self.b.needle.load.reshape(2, 2)[k])
                    < (0.060 if self.b.entry else 0.11)
                )
                and worst > 0.00012
            )
        ):
            # With low preload or a steep return, refine the estimate before
            # bringing the opposite jaw in, even inside the normal aim gate.
            self.retarget(k, nominal, fk)
            self.next_phase()
        else:
            T = fk.copy()
            gain = min(0.78, 0.0018 / max(d, 1e-9))
            U = exp(gain * r)
            T[:3, :3] = U @ fk[:3, :3]
            T[:3, 3] = w[:3, 3] + gain * delta + U @ (fk[:3, 3] - w[:3, 3])
            self.plan[self.index].pose[k] = T
            self.corrections += 1

    def guided_command(self, poses, q, speed):
        if self.fault or self.index >= len(self.plan):
            return np.zeros((2, 7)), True
        if self.actions[self.index] == "Align " + self.drive_side:
            donor = self.receiver
            # Restore donor preload lost during a long draw before the
            # returning jaw can touch. Maintain this aperture up to release.
            goal = self.plan[self.index]
            force = self.b.needle.load.reshape(2, 2)[donor]
            if (
                min(force) < (0.060 if self.b.entry else 0.09)
                and max(force) < 0.20
                and abs(q[donor, 10] - goal.grip[donor]) < 0.0002
            ):
                value = max(0.098, goal.grip[donor] - 0.00025)
                for g in self.plan[self.index :]:
                    if g.grip[donor] == OPEN:
                        break
                    g.grip[donor] = value
        if self.index in self.close:
            k = self.close[self.index]
            a, b = self.b.needle.load[2 * k : 2 * k + 2]
            # Virtual force balance. Subtract the pending lateral motion so a
            # delayed closing pad does not overshoot the shaft and bounce off.
            if abs(a - b) > 0.012 and min(a, b) < 0.04:
                t = self.plan[self.index].pose[k]
                lag = (t[:3, 3] - poses[k][:3, 3]) @ poses[k][:3, 1]
                prev = self.centering
                self.centering = float(
                    np.clip(
                        prev + np.clip(0.00015 * (a - b) - 0.14 * lag, -6e-6, 6e-6),
                        -0.00035,
                        0.00035,
                    )
                )
                updated = shifted(t, (self.centering - prev) * poses[k][:3, 1])
                self.retarget(k, t, updated)
                self.plan[self.index].pose[k] = updated
            goal = self.plan[self.index]
            if (
                abs(q[k, 10] - goal.grip[k]) < 0.00048
                and min(a, b) < 0.08
                and max(a, b) < 0.32
            ):
                value = max(0.098, goal.grip[k] - 0.00025)
                for g in self.plan[self.index :]:
                    if g.grip[k] == OPEN:
                        break
                    g.grip[k] = value
            motion, arrived = super().guided_command(poses, q, speed)
            if q[k, 10] < 0.16:
                motion[k, 6] = max(motion[k, 6], -0.045)
            return motion, arrived and min(a, b) > 0.045
        if self.index not in self.arcs:
            return super().guided_command(poses, q, speed)
        k, o, start, theta = self.arcs[self.index]
        current = poses[k]
        angle = log(current[:3, :3] @ start[:3, :3].T)[1]
        remain = theta - angle
        U = exp([0, angle, 0])
        offset = U @ (start[:3, 3] - o)
        delta = o + offset - current[:3, 3]
        tilt = log(U @ start[:3, :3] @ current[:3, :3].T)
        d, e = np.linalg.norm(delta), np.linalg.norm(tilt)
        gain = progress_gain(d, e, self.params)
        self.tracking = dict(
            theta_rad=float(angle),
            gain=gain,
            radial_mm=float(1000 * d),
            tilt_rad=float(e),
        )
        rate = min(speed * 0.127, 0.78 * np.sqrt(0.40 * abs(remain)))
        w = np.array([0.0, np.clip(2.0 * remain, -rate, rate) * gain, 0.0])
        v = np.cross(w, offset) + 5 * delta
        motion = np.zeros((2, 7))
        motion[k, :3] = v * min(1.0, speed * 0.003 / max(np.linalg.norm(v), 1e-10))
        motion[k, 3:6] = w + 4 * tilt
        return motion, d < 0.00003 and e < 0.001 and abs(remain) < 0.001

    def update(self, keys, hand, speed):
        if self.pending:
            return ""
        if not self.fault and self.phase != "Done":
            self.elapsed += int(70 in keys)
            if self.elapsed > 4000:
                self.fault = "No progress - " + self.phase
        msg = super().update(keys, hand, speed)
        if not self.fault:
            if self.b.pad.fault:
                self.fault = self.b.pad.fault
            elif not any(self.b.contacts):
                self.fault = "Lost needle"
        if self.fault:
            self.stop()
        self.status += f"  cycles {self.completed}/{len(self.b.rows)}   tail {len(self.b.pad.tail)}"
        return self.fault or msg

    def telemetry(self):
        return dict(
            super().telemetry(),
            completed=self.completed,
            material=self.b.pad.metrics(),
            thread=self.b.thread.metrics() if self.b.thread is not None else None,
            arc=self.tracking,
        )


if __name__ == "__main__":
    run(RunningSuture, PadBench)
