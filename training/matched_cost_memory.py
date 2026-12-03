# SPDX-License-Identifier: BSL-1.0
"""Memory accounting for the matched-cost harness (design 5.5): absolute live allocated memory and the incremental
peak per decision, from the counting allocator `tools/alloc_counter` loaded with LD_PRELOAD (PYTHONMALLOC=malloc so
Python objects are counted too).

* absolute: live bytes above a baseline B0 taken after imports and before any engine, chart, network or search
  object exists, so it includes every persistent state the method keeps alive;
* incremental peak of one call: the peak during the call minus the live bytes at its start.

Without the counter in the process, `MemoryMeter.available` is False and every counted quantity is None; the record
validator then refuses certifiable records (smoke records may carry None). `build_counter` compiles the shim.
"""

import ctypes
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT/'tools'/'alloc_counter'/'alloc_counter.c'


def build_counter(output):
    """Compile the counting allocator into `output` (a shared object); returns its path."""
    compiler = shutil.which('cc') or shutil.which('gcc')
    if compiler is None:
        raise RuntimeError('no C compiler for the allocation counter')
    subprocess.run([compiler, '-shared', '-fPIC', '-O2', '-o', str(output), str(SOURCE), '-ldl'], check=True)
    return Path(output)


def counter_environment(shared_object):
    """Environment for a measured subprocess: the counter preloaded and Python's allocator routed through malloc."""
    env = dict(os.environ)
    env['LD_PRELOAD'] = str(shared_object)
    env['PYTHONMALLOC'] = 'malloc'
    return env


class MemoryMeter:
    def __init__(self):
        lib = ctypes.CDLL(None)
        try:
            self._current, self._peak, self._reset = (lib.negamix_alloc_current, lib.negamix_alloc_peak,
                                                      lib.negamix_alloc_reset_peak)
        except AttributeError:
            self._current = None
        if self._current is not None:
            self._current.restype = ctypes.c_longlong
            self._peak.restype = ctypes.c_longlong
        self.baseline = None
        self.absolute_peak = 0

    @property
    def available(self):
        return self._current is not None and os.environ.get('PYTHONMALLOC') == 'malloc'

    def set_baseline(self):
        """B0: call after imports and before building any engine, chart, network or search object."""
        if self.available:
            self.baseline = int(self._current())
            self._reset()
            self.absolute_peak = 0

    def live(self):
        if not self.available or self.baseline is None:
            return None
        return int(self._current()) - self.baseline

    def begin(self):
        """Start of a measured call: returns its start token (live bytes at start)."""
        if not self.available or self.baseline is None:
            return None
        self._reset()
        return self.live()

    def end(self, start):
        """End of a measured call: dict(start, end, incremental_peak, absolute_peak) or None without the counter."""
        if start is None:
            return None
        peak = int(self._peak()) - self.baseline
        self.absolute_peak = max(self.absolute_peak, peak)
        end = self.live()
        return dict(start=start, end=end, incremental_peak=peak - start, absolute_peak=self.absolute_peak)
