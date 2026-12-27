"""Preview a measured S7 endpoint using the regular interactive physics loop."""

import argparse
from pathlib import Path

from evaluation.handoff import restore
from simulation.inspect_robot import run
from simulation.suture import PadBench
from teleoperation.debug import Teleop
from teleoperation.suture import RunningSuture


class Ready(Teleop):
    # The viewer requests a new RGB observation before the first S8 step.
    stage = "s7"
    phase = "Done"
    fault = ""


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--from-s7", type=Path)
    args, rest = parser.parse_known_args()
    if args.from_s7 is None:
        parser.error("provide --from-s7 FOLDER containing handoff.npz")
    b = restore(args.from_s7)
    run(RunningSuture, PadBench, start_state=(b, Ready(b)), argv=rest)


if __name__ == "__main__":
    main()
