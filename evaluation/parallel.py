"""Independent simulator per worker, including on spawn-only platforms."""

from functools import lru_cache, partial
import multiprocessing as mp

from simulation.backend import Backend
from simulation.sources import PORTABLE


@lru_cache(maxsize=1)
def worker_backend():
    # Created on first task. MuJoCo handles never cross the spawn boundary.
    return Backend()


def run_pool(function, tasks, out, workers, chunksize=None):
    if not PORTABLE:
        # Generate missing source-based models once before starting workers.
        Backend()
    with mp.get_context().Pool(workers) as pool:
        return pool.map(partial(function, out=out), tasks, chunksize=chunksize)
