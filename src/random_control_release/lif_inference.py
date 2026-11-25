"""Shared CPU implementation of the formal output LIF spike counter."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def cpu_lif_kernel():
    """Compile and return the same timestep LIF kernel used by the DM runner."""
    source = Path(__file__).resolve().parents[1] / "dm_release" / "rtp_readout_cpu.cpp"
    with tempfile.TemporaryDirectory(prefix="release_lif_cpu_") as directory:
        library_path = Path(directory) / "rtp_readout_cpu.so"
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC",
             str(source), "-o", str(library_path)],
            check=True, capture_output=True, text=True,
        )
        library = ctypes.CDLL(str(library_path))
    function = library.dm_lif_counts
    array = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    function.argtypes = [array, array, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                         ctypes.c_float, ctypes.c_float, ctypes.c_float, array]
    function.restype = None
    return function
