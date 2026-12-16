"""Lab 10, item 4: load test of the running service with Locust at 1, 10, 50 and 100 users.

    python load_test.py          (needs requirements-load.txt)

Starts the service with uvicorn on 127.0.0.1 (one worker, ONNX Runtime with one thread, request
log to results/locust/), waits for /health, then runs Locust headless for DURATION seconds per
level, all users spawned at once. Both processes run at below-normal priority, because the course
machine is shared. Writes results/load_test.csv and results/load_test.json; raw Locust CSVs stay in
results/locust/.
"""
import csv
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil

SRC = Path(__file__).resolve().parent
LAB = SRC.parent
RAW = LAB / "results" / "locust"
HOST, PORT = "127.0.0.1", 8010
USERS = [1, 10, 50, 100]
DURATION = 30
MIN_FREE_GB = 1.5


def below_normal(process: subprocess.Popen) -> None:
    p = psutil.Process(process.pid)
    p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)


def free_gb() -> float:
    return psutil.virtual_memory().available / 2 ** 30


def cpu_name() -> str:
    try:
        import cpuinfo
        return cpuinfo.get_cpu_info()["brand_raw"]
    except ImportError:
        return platform.processor()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    if free_gb() < MIN_FREE_GB:
        sys.exit(f"only {free_gb():.1f} GB RAM free, need {MIN_FREE_GB}")
    env = {**os.environ, "LOG_PATH": str(RAW / "requests.jsonl"), "ORT_THREADS": "1"}
    (RAW / "requests.jsonl").unlink(missing_ok=True)
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "service:app", "--host", HOST, "--port", str(PORT),
                               "--workers", "1", "--log-level", "warning"], cwd=SRC, env=env)
    below_normal(server)
    rows = []
    try:
        for _ in range(60):
            try:
                if httpx.get(f"http://{HOST}:{PORT}/health", timeout=2).json()["status"] == "ok":
                    break
            except httpx.HTTPError:
                time.sleep(0.5)
        else:
            sys.exit("service did not come up")
        for users in USERS:
            if free_gb() < MIN_FREE_GB:
                print(f"stopping: only {free_gb():.1f} GB RAM free")
                break
            prefix = RAW / f"u{users}"
            print(f"--- {users} users, {DURATION} s", flush=True)
            locust = subprocess.Popen([sys.executable, "-m", "locust", "-f", "locustfile.py", "--headless",
                                       "-u", str(users), "-r", str(users), "-t", f"{DURATION}s",
                                       "--host", f"http://{HOST}:{PORT}", "--csv", str(prefix),
                                       "--only-summary", "--loglevel", "WARNING"], cwd=SRC)
            below_normal(locust)
            locust.wait()
            with open(f"{prefix}_stats.csv", encoding="utf-8") as f:
                total = next(r for r in csv.DictReader(f) if r["Name"] == "Aggregated")
            rows.append({"users": users, "requests": int(total["Request Count"]), "failures": int(total["Failure Count"]),
                         "rps": float(total["Requests/s"]), "p50_ms": float(total["50%"]),
                         "p95_ms": float(total["95%"]), "p99_ms": float(total["99%"]),
                         "mean_ms": float(total["Average Response Time"])})
            print(rows[-1], flush=True)
            time.sleep(3)
    finally:
        server.terminate()
        server.wait(timeout=10)
    with open(LAB / "results" / "load_test.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import locust
    info = {"locust": locust.__version__, "duration_s": DURATION, "ort_threads": 1, "workers": 1,
            "cpu": cpu_name(), "cores": os.cpu_count(), "host": f"{HOST}:{PORT}",
            "time": time.strftime("%Y-%m-%d %H:%M"), "free_ram_gb_after": round(free_gb(), 2)}
    (LAB / "results" / "load_test.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
