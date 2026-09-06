"""What the chain costs at startup, before anyone decides to enable it.

38 MB of JSON has to be parsed and turned into PcRoute objects before the first
piece is placed, and that price is paid whether or not the game ever reaches a
landing. Whether it ships on by default, behind a flag, or lazily is a decision
about this number, so this measures it rather than estimating it.

Four points, each in its own process so the resident set is not the sum of
everything loaded before it:

    baseline    the interpreter with ttr imported and nothing loaded
    opener      + the two opener libraries (18 MB of JSON)
    chain       + the two chain libraries (38 MB)
    both        the four together, which is what enabling actually costs

    py -3 scratch/probe_startup_cost.py <baseline|opener|chain|both>
"""
from __future__ import annotations

import ctypes
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


class _Counters(ctypes.Structure):
    # cb and PageFaultCount are DWORDs; everything after them is SIZE_T. Getting
    # that wrong shifts every field by one slot -- which is how an earlier
    # version of this struct read WorkingSetSize and called it the peak.
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32)] + [
        (name, ctypes.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize",
            "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
            "PagefileUsage", "PeakPagefileUsage")
    ]


def rss_mb() -> tuple[int, int]:
    """(current, peak) working set in MB."""
    kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_Counters), ctypes.c_uint32
    ]
    counters = _Counters()
    counters.cb = ctypes.sizeof(_Counters)
    psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(kernel32.GetCurrentProcess()),
        ctypes.byref(counters), counters.cb,
    )
    return counters.WorkingSetSize >> 20, counters.PeakWorkingSetSize >> 20


def main() -> int:
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    from ttr.agent.blitz.opener_routes import (
        load_leftover_route_libraries,
        load_opener_route_libraries,
    )
    from ttr.agent.blitz.recovery import RecoveryConfig  # noqa: F401

    base_rss, _ = rss_mb()
    clock = time.perf_counter()
    routes = 0
    if which in ("opener", "both"):
        setup, completion = load_opener_route_libraries()
        routes += len(setup.routes) + len(completion.routes)
    if which in ("chain", "both"):
        stage_a, stage_b = load_leftover_route_libraries()
        routes += len(stage_a.routes) + len(stage_b.routes)
    elapsed = time.perf_counter() - clock
    rss, peak = rss_mb()
    print(f"{which:>8}  {elapsed:6.2f} s   rss {rss:>5} MB "
          f"(+{rss - base_rss} over a {base_rss} MB baseline)   "
          f"peak {peak:>5} MB   {routes:>6} routes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
