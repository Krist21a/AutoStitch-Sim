"""Couple the dual-arm kinematic bench to free-body dynamics at control intervals."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .backend import Backend
from .needle import Needle, jaw_poses, settings, visual_model


class TransferBench(Backend):
    def load_model(self, path):
        self.experiment = settings()
        self.needle = Needle(self.experiment)
        root = visual_model(path, self.experiment)
        self.decorate(root)
        return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))

    def decorate(self, root):
        pass

    def reset(self):
        super().reset()
        self.needle.reset()
        self.needle.last = jaw_poses(self)
        self.show_needle()

    def show_needle(self):
        idx = self.m.body("needle").mocapid[0]
        p = self.needle.pose
        self.d.mocap_pos[idx] = p[:3]
        self.d.mocap_quat[idx] = p[3:]
        mj.mj_forward(self.m, self.d)

    def advance_task(self, dt):
        if dt > 1e-9:
            self.needle.advance(jaw_poses(self), dt)
        self.show_needle()

    @property
    def contacts(self):
        return np.min(self.needle.load.reshape(2, 2), axis=1) > 0.005
