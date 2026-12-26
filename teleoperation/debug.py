"""Hold-to-move bimanual keyboard controller."""

import numpy as np

from control.servo import Servo
from kinematics.chain import exp
from simulation.inspect_robot import run
from .framing import approach, preparation_poses


class Teleop:
    def __init__(self, b):
        self.b = b
        self.local = False
        self.toggle = False
        self.reset()

    def reset(self):
        self.c = Servo(self.b)
        self.vel = np.zeros((2, 7))
        self.frame_goals = preparation_poses(self.b)
        self.preparing = False
        self.ready = False
        self.blocked = False
        self.status = "World | hold Shift to rotate"
        self.braking = False

    def stop(self):
        self.braking = True

    def guided_command(self, poses, q, speed):
        commands, arrived = approach(self.frame_goals, poses, speed)
        return np.column_stack((commands, np.zeros(2))), arrived

    def update(self, keys, hand, speed):
        request = ord("F") in keys
        if not keys:
            self.blocked = False
        elif request and len(keys) != 1:
            self.blocked = True
        if self.preparing and (not request or self.blocked):
            self.stop()
        self.preparing = request and not self.blocked
        if 86 in keys and not self.toggle and not request and not self.blocked:
            self.local = not self.local
            self.stop()
        self.toggle = 86 in keys
        rotate = 340 in keys or 344 in keys
        q = self.b.observe()
        states = [c.state(q[k]) for k, c in enumerate(self.c.chains)]
        if self.preparing:
            commands, arrived = self.guided_command(
                [state[0] for state in states], q, speed
            )
            self.ready = bool(arrived)
        else:
            self.ready = False
        goals = []
        grip = q[:, 10].copy()
        active = []

        def axis(a, b):
            return int(ord(a) in keys) - int(ord(b) in keys)

        for k, (t, _, _, _, _, u) in enumerate(states):
            cmd = np.zeros(7)
            if self.preparing and not self.braking and not self.ready:
                cmd[:] = commands[k]
            elif (
                not request and not self.blocked and hand in (k, 2) and not self.braking
            ):
                mapping = (
                    "DAWSEQGBTY"
                    if hand != 2 or not k
                    else "LJIKOU P;NM".replace(" ", "")
                )
                x, y, z, g, insert = [
                    axis(*mapping[i : i + 2]) for i in range(0, 10, 2)
                ]
                d = np.array([x, y, z], float)
                d /= max(1, np.linalg.norm(d))
                if self.local:
                    d = t[:3, :3] @ d
                if rotate:
                    cmd[3:6] = d * 0.055
                else:
                    cmd[:3] = d * 0.003
                cmd[:3] += insert * u * 0.003
                cmd[6] = g * 0.12
                cmd *= speed
            self.vel[k] += np.clip(
                cmd - self.vel[k],
                -np.array([0.00015] * 3 + [0.002] * 3 + [0.005]),
                np.array([0.00015] * 3 + [0.002] * 3 + [0.005]),
            )
            v = self.vel[k]
            t[:3, 3] += v[:3] * 0.01
            t[:3, :3] = exp(v[3:6] * 0.01) @ t[:3, :3]
            goals.append(t)
            grip[k] = np.clip(grip[k] + v[6] * 0.01, 0, 0.6)
            active.append(bool(np.any(v)))
        if self.braking and not np.any(self.vel):
            self.braking = False
        self.targets = goals
        try:
            if any(active):
                dq = self.c.solve(goals, grip, active, framing=self.preparing)
                self.c.apply(dq)
            elif np.any(self.c.prev):
                # Uniform scaling preserves a zero RCM velocity and brakes the
                # null-space motion independently of posture optimization.
                prev = self.c.prev
                steps = max(
                    1.0,
                    np.max(
                        np.maximum(abs(prev), abs(self.c.map @ prev))
                        / (self.c.acc * self.c.dt)
                    ),
                )
                self.c.apply((prev * (1 - 1 / steps)).reshape(2, 11))
            else:
                self.b.d.time += 0.01
                self.b.d.qvel[:] = 0
                self.c.prev[:] = 0
            d, pair = self.b.distance()
            self.status = (
                ("Tool" if self.local else "World")
                + (" rotate" if rotate else " translate")
                + f"  gap {d * 1000:.2f}mm"
            )
            if self.blocked:
                return "Release F and motion keys"
            if self.preparing:
                stopped = not np.any(self.vel) and not np.any(self.c.prev)
                self.ready = self.ready and stopped
                phase = "At pose" if self.ready else "Preparing"
                self.status = f"{phase}   gap {d * 1000:.2f}mm"
            if d < 0.0015:
                return "Proximity " + pair
            return ""
        except ValueError as e:
            self.stop()
            self.vel[:] = 0
            self.blocked = request
            return "Rejected: " + str(e)


if __name__ == "__main__":
    run(Teleop)
