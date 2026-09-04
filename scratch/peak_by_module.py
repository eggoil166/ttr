"""Which test module reaches 7.7 GB? One module at a time, with its peak.

The suite dies silently under load and the death leaves no summary, so the peak
working set is the only evidence of what caused it. Sequential rather than
parallel on purpose: the number wanted is what a module needs on its own.
"""
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

MODULES = (
    "tests.test_agent_package",
    "tests.test_blitz_recovery_bench",
    "tests.test_blitz_tuning",
    "tests.test_blitz_value_eval",
    "tests.test_family_graph",
    "tests.test_pc_feasibility",
)

if __name__ == "__main__":
    for module in MODULES:
        subprocess.run([sys.executable, "-u", "run_tests.py", "--peak", module],
                       cwd=str(pathlib.Path(__file__).resolve().parents[1]))
