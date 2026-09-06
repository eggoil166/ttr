"""Is the 7.7 GB the lock cache, and is the ten-key clear still free?

Two questions the sweeps' memory profile raises once there are seventeen
workers instead of six, answered by measurement rather than by arithmetic on
"2048 entries at about 3 MB each".

Runs one short recovery evaluation -- the bot path, which is what the heavy
test module does -- at several cache caps, and reports peak working set and
wall time for each. If peak tracks the cap, the cache is the memory; if wall
time tracks it too, clearing is not free on this path.

The GENERATOR sweeps are a separate case and already answered: consecutive keys
share no cache entries, because the queue is part of the cache key, so there is
nothing for a clear to throw away and nothing for it to cost.

    py -3 scratch/probe_lock_cache_cost.py [caps...]
"""
import ctypes
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import ttr.agent.input_planner as input_planner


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


def peak_mb() -> int:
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
    return counters.PeakWorkingSetSize >> 20


def main() -> int:
    from ttr.agent.blitz.benchmark import evaluate_recovery_seed
    from ttr.agent.blitz.recovery import RecoveryConfig

    caps = [int(a) for a in sys.argv[1:]] or [2048, 256, 32]
    config = RecoveryConfig(
        pc_max_states=400, pc_tail_limit=4, bridge_unseen_length=3,
        bridge_tail_limit=4, fallback_width=20,
    )
    print(f"{'cap':>6} {'entries':>8} {'peak MB':>8} {'seconds':>8} {'score':>7}")
    for cap in caps:
        input_planner._LEGAL_LOCKS_CACHE_MAX_ENTRIES = cap
        input_planner.clear_legal_locks_cache()
        clock = time.time()
        evaluation = evaluate_recovery_seed(
            12345, config=config, max_pieces=40, frame_limit=2_000
        )
        print(f"{cap:>6} {len(input_planner._LEGAL_LOCKS_CACHE):>8} "
              f"{peak_mb():>8} {time.time() - clock:>8.0f} "
              f"{evaluation.score:>7}", flush=True)
    print("\npeak is cumulative for the process, so it can only rise across "
          "rows;\nthe first row is the honest one for its cap and the rest "
          "bound theirs from above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
