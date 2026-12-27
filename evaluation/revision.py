"""Record this checkout's revision without changing global Git settings."""

import subprocess

from simulation.sources import ROOT


def revision():
    # exFAT cannot report directory ownership. Scope trust to this checkout.
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={ROOT.as_posix()}", "rev-parse", "HEAD"],
        cwd=ROOT,
        encoding="utf-8",
    ).strip()
