"""Manual and guided interaction with a synthetic training coupon."""

from simulation.coupon import CouponBench
from simulation.inspect_robot import run

from .stitch import Mechanics

if __name__ == "__main__":
    run(Mechanics, CouponBench)
