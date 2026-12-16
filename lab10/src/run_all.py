"""Lab 10: runs every step in order and builds the report.

    python run_all.py            (needs requirements-load.txt for the load test)

make_fixtures.py is not part of the chain: it needs the course folder (Lab 8, Fashion-MNIST files)
and its output (model/, data/) is committed. A step that fails stops the chain.
"""
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = [
    "run_tests.py",        # item 3 (and what CI runs)
    "bench_offline.py",    # item 4, offline side
    "load_test.py",        # item 4, Locust at 1/10/50/100 users
    "simulate_drift.py",   # item 6
    "make_report.py",      # report.md and docs/index.html
]


def main() -> None:
    started = time.perf_counter()
    for script in STEPS:
        print(f"\n=== {script} ===", flush=True)
        subprocess.run([sys.executable, str(SRC / script)], cwd=SRC, check=True)
    print(f"\nAll steps done in {(time.perf_counter() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
