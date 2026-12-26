"""Closed-loop, stereo-guided positioning of a physically held needle."""

import numpy as np

from perception.stereo import Stereo, TrackingLost
from simulation.inspect_robot import run
from simulation.needle import RACK_R, geometry
from simulation.sources import CAM, asset
from simulation.transfer import TransferBench

from .transfer import Goal, Transfer


class VisualTransfer(Transfer):
    stage = "s4"
    hint = "Hold F for RGB guided transfer"

    def reset(self):
        self.vision = Stereo(np.loadtxt(asset(CAM), delimiter=","), geometry()[2])
        self.pending = False
        self.observations = []
        self.sequence = -1
        self.target = None
        super().reset()

    def make_plan(self):
        plan = super().make_plan()
        # A deliberately displaced first lift requires visual correction.
        lift = next(i for i, g in enumerate(plan) if g.name == "Lift")
        goal = plan[lift]
        goal.pose[0, :3, 3] += [0.0014, 0, -0.0008]
        plan.insert(
            lift + 1, Goal("Visual aim", goal.pose.copy(), goal.grip.copy(), "L-air")
        )
        self.target = (
            np.array(self.b.experiment["center_m"])
            + RACK_R @ self.vision.model[0]
            + [0, 0, self.b.experiment["lift_m"]]
        )
        return plan

    def complete_goal(self, goal):
        if goal.name == "Visual aim":
            self.pending = True
        else:
            super().complete_goal(goal)

    def receive(self, exposure):
        if not self.pending:
            return
        try:
            images = exposure.validate(
                self.b.d.time, self.sequence, not (self.vel.any() or self.c.prev.any())
            )
            self.sequence = exposure.sequence
        except TrackingLost as exc:
            self.fault = f"Vision stop - {exc}"
            self.pending = False
            return
        self.correct(images)

    def correct(self, images):
        if not self.pending:
            return
        self.pending = False
        try:
            obs = self.vision.observe(images)
        except TrackingLost as problem:
            self.fault = f"Vision stop - {problem}"
            return
        delta = self.target - obs.xyz[0]
        distance = np.linalg.norm(delta)
        self.observations.append(
            dict(
                t=self.b.d.time,
                phase=self.phase,
                tip=obs.xyz[0].tolist(),
                residual_mm=float(1000 * distance),
                markers=obs.used.tolist(),
                rms_px=obs.rms,
            )
        )
        if distance < 0.00025:
            # Keep the corrected donor pose during the receiving grasp.
            for g in self.plan[self.index + 1 :]:
                if g.name not in ("Approach R", "Both", "Release L"):
                    break
                g.pose[0] = self.plan[self.index].pose[0]
            self.index += 1
        elif distance > 0.004 or len(self.observations) >= 8:
            self.fault = "Vision stop - outside correction envelope"
        else:
            self.plan[self.index].pose[0, :3, 3] += delta * min(0.75, 0.0009 / distance)

    def telemetry(self):
        return dict(
            super().telemetry(),
            visual=self.observations[-1] if self.observations else None,
        )

    def update(self, keys, hand, speed):
        if self.pending:
            # Hold both simulation clocks until this synchronous exposure.
            return ""
        msg = super().update(keys, hand, speed)
        if self.observations:
            self.status += f"  vision {self.observations[-1]['residual_mm']:.2f}mm"
        return msg


if __name__ == "__main__":
    run(VisualTransfer, TransferBench)
