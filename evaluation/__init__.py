"""Offline audits. Configure BLAS before importing NumPy, also under spawn."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
