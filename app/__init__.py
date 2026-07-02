"""Package init.

Cap native thread pools BEFORE onnxruntime / numpy load. onnxruntime's default
CPU provider allocates a memory arena per worker thread, which on a multi-core box
balloons RSS to ~2.6 GB. Pinning to a single thread keeps steady-state memory near
~250 MB so the service fits Render's 512 MB free tier. Must run before any heavy
import, hence here at package import time.
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "ONNXRUNTIME_INTRA_OP_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
