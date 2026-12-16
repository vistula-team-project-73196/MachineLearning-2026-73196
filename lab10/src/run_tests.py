"""Lab 10, item 3: runs the whole test suite and records the outcome for the report.

    python run_tests.py

Writes results/pytest.txt (full output) and results/tests.json (summary line, regression accuracy).
Exits with pytest's exit code, so a failing suite stops run_all.py.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]


def main() -> None:
    run = subprocess.run([sys.executable, "-m", "pytest", "-v", "-s"], cwd=LAB, capture_output=True, text=True)
    output = run.stdout + run.stderr
    print(output)
    (LAB / "results").mkdir(exist_ok=True)
    (LAB / "results" / "pytest.txt").write_text(output, encoding="utf-8")
    summary = re.findall(r"=+ (.*(?:passed|failed|error).*?) =+", output)
    accuracy = re.search(r"accuracy on the fixed 1000 images: ([0-9.]+)", output)
    result = {"summary": summary[-1] if summary else "no summary", "exit_code": run.returncode,
              "regression_accuracy": float(accuracy.group(1)) if accuracy else None}
    (LAB / "results" / "tests.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    sys.exit(run.returncode)


if __name__ == "__main__":
    main()
