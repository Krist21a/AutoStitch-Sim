"""Native paired RGB for offline estimation, no access to depth or segmentation."""

import mujoco as mj
import numpy as np

from simulation.needle import geometry
from simulation.sources import CAM, asset
from simulation.views import VIEWS, camera, optics, options

from .stereo import Stereo


class Rig:
    def __init__(self, b):
        self.b = b
        self.renderer = mj.Renderer(b.m, 960, 1080)
        self.opt = options()
        self.cameras = [camera(b, VIEWS[label]) for label in ("left", "right")]
        self.detector = Stereo(np.loadtxt(asset(CAM), delimiter=","), geometry()[2])

    def pair(self):
        pair = []
        for c in self.cameras:
            self.renderer.update_scene(self.b.d, camera=c, scene_option=self.opt)
            optics(self.b.m, c, self.renderer.scene)
            pair.append(self.renderer.render().copy())
        return pair

    def close(self):
        self.renderer.close()
