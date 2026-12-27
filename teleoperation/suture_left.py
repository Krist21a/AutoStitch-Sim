"""Alternative task with UR5 holding the needle at entry."""

from simulation.inspect_robot import run
from simulation.suture import LeftDriveBench

from .suture import RunningSuture

if __name__ == "__main__":
    run(RunningSuture, LeftDriveBench)
