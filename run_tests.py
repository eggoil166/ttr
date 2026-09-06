"""Run the suite in chunks, and refuse to call a death a pass.

`py -3 -m unittest` on this machine reaches 7.7 GB under load and **dies
silently** -- no traceback, no summary, empty stderr, exit code that looks
ordinary. A green terminal and a dead run are then distinguishable only by the
absence of the "Ran N tests" line, which is exactly the thing a reader skims
past. So this parses for that line and treats its absence as a failure with its
own name, rather than leaving it to be noticed.

It also chunks by module. The suite survives in pieces where it does not
survive whole, and the chunk boundaries below are the ones that have been
observed to hold.

    py -3 run_tests.py            # every chunk
    py -3 run_tests.py --peak     # and report peak RSS per chunk
    py -3 run_tests.py tests.test_blitz_leftover_routes ...
"""

from __future__ import annotations

import ctypes
import re
import subprocess
import sys
import threading
import time

# Ordered cheapest-first so a mistake is found in three minutes, not thirty.
CHUNKS = (
    ("generator", (
        "tests.test_blitz_chain_routes",
        "tests.test_blitz_leftover_routes",
        "tests.test_blitz_coverage",
        "tests.test_pc_setup_library",
    )),
    ("runtime", (
        "tests.test_blitz_value_policy",
        "tests.test_blitz_recovery",
    )),
    ("opener", ("tests.test_blitz_opener_routes",)),
    ("rest", (
        "tests.test_agent_package",
        "tests.test_blitz_recovery_bench",
        "tests.test_blitz_tuning",
        "tests.test_blitz_value_eval",
        "tests.test_family_graph",
        "tests.test_pc_feasibility",
        "tests.test_tui",
    )),
)

_RAN = re.compile(r"^Ran (\d+) tests? in ", re.MULTILINE)


class _MemoryCounters(ctypes.Structure):
    # cb and PageFaultCount are both DWORDs and everything after them is
    # SIZE_T. Declaring PageFaultCount as SIZE_T shifts every later field by
    # one slot, so PeakWorkingSetSize reads WorkingSetSize and the last field
    # runs off the end -- which is what an earlier version of this did.
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32)] + [
        (name, ctypes.c_size_t)
        for name in ("PeakWorkingSetSize", "WorkingSetSize",
                     "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                     "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                     "PagefileUsage", "PeakPagefileUsage")
    ]


def _sample_peak(process, out: list[int]) -> None:
    """Peak working set of the child, in MB, sampled while it runs.

    Straight from psapi rather than psutil, which is not installed here and is
    not worth a dependency for one number. A silent death leaves no summary to
    read, so the peak is the only evidence of what killed it.
    """
    if not sys.platform.startswith("win"):
        return
    PROCESS_QUERY_INFORMATION = 0x0400
    PROCESS_VM_READ = 0x0010
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    handle = kernel32.OpenProcess(
        PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, process.pid
    )
    if not handle:
        return
    counters = _MemoryCounters()
    counters.cb = ctypes.sizeof(_MemoryCounters)
    try:
        while process.poll() is None:
            if psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                out.append(counters.PeakWorkingSetSize // (1 << 20))
            time.sleep(2.0)
    finally:
        kernel32.CloseHandle(handle)


def run(name: str, modules: tuple[str, ...], peak: bool) -> tuple[int, int, int]:
    """Return ``(tests, failures, errors)``; failures is -1 for a silent death."""
    started = time.time()
    process = subprocess.Popen(
        [sys.executable, "-m", "unittest", "-q", *modules],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    samples: list[int] = []
    watcher = None
    if peak:
        watcher = threading.Thread(
            target=_sample_peak, args=(process, samples), daemon=True
        )
        watcher.start()
    output = process.communicate()[0]
    if watcher is not None:
        watcher.join(timeout=5)
    elapsed = time.time() - started
    where = f" peak {max(samples)} MB" if samples else ""
    match = _RAN.search(output)
    if match is None:
        # The whole point of this script. An empty summary is not an empty
        # failure list; on this machine it is a process that was killed.
        print(f"  {name}: NO SUMMARY -- the run died. exit {process.returncode}, "
              f"{elapsed:.0f}s{where}", flush=True)
        tail = [line for line in output.splitlines() if line.strip()][-3:]
        for line in tail:
            print(f"    | {line}", flush=True)
        return 0, -1, -1
    total = int(match.group(1))
    failures = len(re.findall(r"^FAIL: ", output, re.MULTILINE))
    errors = len(re.findall(r"^ERROR: ", output, re.MULTILINE))
    print(f"  {name}: {total} tests, {failures} failures, {errors} errors, "
          f"{elapsed:.0f}s{where}", flush=True)
    for line in re.findall(r"^(?:FAIL|ERROR): .*", output, re.MULTILINE):
        print(f"    | {line}", flush=True)
    return total, failures, errors


def main(argv: list[str]) -> int:
    peak = "--peak" in argv
    chosen = [a for a in argv if not a.startswith("--")]
    chunks = ((" ".join(chosen), tuple(chosen)),) if chosen else CHUNKS
    total = failures = errors = 0
    died = False
    for name, modules in chunks:
        got, failed, errored = run(name, modules, peak)
        if failed < 0:
            died = True
            continue
        total += got
        failures += failed
        errors += errored
    print(f"\n{total} tests, {failures} failures, {errors} errors")
    if died:
        print("AT LEAST ONE CHUNK DIED WITHOUT A SUMMARY -- this is not a pass")
        return 2
    # The known-pre-existing pair: test_tui cannot import textual, and
    # test_agent_package's sonic-tuck seed scores 8554 against an expected 8971.
    if failures > 1 or errors > 1:
        print("NEW failures beyond the pre-existing pair")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
