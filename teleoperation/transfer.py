"""Contact-gated handover on the training rack. F advances while held."""

from dataclasses import dataclass

import numpy as np

from simulation.inspect_robot import run
from simulation.needle import RACK_R, arc, geometry
from simulation.transfer import TransferBench

from .debug import Teleop
from .framing import approach


@dataclass
class Goal:
    name: str
    pose: np.ndarray
    grip: np.ndarray
    expect: str


def grasp_poses(start, cfg, origin, orientation):
    grip = start.copy()
    radius = np.linalg.norm(geometry()[2][0])
    for i, sign in enumerate((1, -1)):
        angle = sign * cfg["grasp_angle_rad"]
        p = origin + orientation @ arc(radius, angle)
        tangent = orientation @ arc(1, angle + np.pi / 2)
        z = start[i, :3, 2]
        y = np.cross(z, tangent)
        y *= np.sign(y @ start[i, :3, 1])
        y /= np.linalg.norm(y)
        grip[i, :3, :3] = np.column_stack((np.cross(y, z), y, z))
        grip[i, :3, 3] = p + z * (0.0102 - cfg["grasp_y_m"])
    return grip


def transfer_plan(start, cfg, origin, orientation):
    at = grasp_poses(start, cfg, origin, orientation)
    height = cfg["lift_m"]
    z = np.array([0.0, 0.0, height])
    open_, hold = cfg["open_grip_rad"], cfg["hold_grip_rad"]
    plan = []
    p = at.copy()
    p[:, :3, 3] -= 0.007 * at[:, :3, 2]
    p[1, :3, 3] += z

    def add(name, l, r, expect):
        plan.append(Goal(name, p.copy(), np.array([l, r]), expect))

    high = p.copy()
    high[0, :3, 3] = start[0, :3, 3] + [0, 0, 0.011]
    plan.append(Goal("Clear rack", high, np.array([open_, open_]), "rack"))
    add("Align", open_, open_, "rack")
    p[0] = at[0]
    add("Approach L", open_, open_, "rack")
    add("Grasp L", hold, open_, "L")
    p[0, :3, 3] += z
    add("Lift", hold, open_, "L-air")
    p[1] = at[1]
    p[1, :3, 3] += z
    add("Approach R", hold, open_, "L-air")
    add("Both", hold, hold, "LR")
    add("Release L", open_, hold, "R")
    p[0, :3, 3] -= 0.008 * at[0, :3, 2]
    add("Retract L", open_, hold, "R")
    p[1] = at[1]
    add("Return", open_, hold, "placed")
    add("Release R", open_, open_, "rack")
    p[1, :3, 3] -= 0.008 * at[1, :3, 2]
    add("Retract R", open_, open_, "rack")
    return plan


class Transfer(Teleop):
    stage = "s3"
    hint = "Hold F for contact-guided handover"

    def reset(self):
        super().reset()
        self.index = 0
        self.waiting = 0
        self.stable = 0
        self.fault = ""
        self.centering = 0.0
        self.start = np.stack(
            [c.state(q)[0] for c, q in zip(self.c.chains, self.b.observe())]
        )
        self.plan = self.make_plan()

    def make_plan(self):
        cfg = self.b.experiment
        return transfer_plan(self.start, cfg, np.array(cfg["center_m"]), RACK_R)

    @property
    def phase(self):
        return self.plan[self.index].name if self.index < len(self.plan) else "Done"

    def guided_command(self, poses, q, speed):
        if self.fault or self.index == len(self.plan):
            return np.zeros((2, 7)), True
        goal = self.plan[self.index]
        v, arrived = approach(goal.pose, poses, speed)
        delta = goal.grip - q[:, 10]
        # Reserve stopping distance for the grip ramp in Teleop.update. Without
        # it the commanded aperture undershoots by several hundredths of a radian.
        cap = np.minimum(speed * 0.12, 0.8 * np.sqrt(2 * 0.5 * abs(delta)))
        g = np.clip(6 * delta, -cap, cap)
        return np.column_stack((v, g)), arrived and np.max(abs(delta)) < 0.00012

    def check_goal(self, goal):
        l, r = self.b.contacts
        rest = self.b.needle.rest
        return {
            "rack": self.b.needle.on_rack and not l and not r,
            "L": l,
            "L-air": l and not rest,
            "LR": l and r and not rest,
            "R": r and not l and not rest,
            "placed": r and self.b.needle.on_rack,
        }.get(goal.expect, False)

    def complete_goal(self, goal):
        self.index += 1

    def telemetry(self):
        n = self.b.needle
        return dict(
            phase=self.phase,
            load_n=n.load.tolist(),
            support=sorted(n.support),
            wire=n.pose.tolist(),
            fault=self.fault,
            centering_mm=float(self.centering * 1000),
        )

    def update(self, keys, hand, speed):
        before = self.b.d.time
        msg = super().update(keys, hand, speed)
        self.b.advance_task(self.b.d.time - before)
        n = self.b.needle
        if not self.preparing or not self.ready:
            self.waiting = self.stable = 0
        if self.preparing and msg:
            self.fault = msg
        if (
            self.preparing
            and self.ready
            and self.index < len(self.plan)
            and not self.fault
        ):
            self.waiting += 1
            self.stable = (
                self.stable + 1 if self.check_goal(self.plan[self.index]) else 0
            )
            if self.stable >= 10:
                self.complete_goal(self.plan[self.index])
                self.waiting = self.stable = 0
            elif self.waiting >= 40:
                self.fault = f"{self.phase} contact check failed"
        state = "".join(label for label, ok in zip("LR", self.b.contacts) if ok)
        self.status = f"{self.phase}   hold {state or '-'}   support {int(n.rest)}"
        return self.fault or msg


if __name__ == "__main__":
    run(Transfer, TransferBench)
