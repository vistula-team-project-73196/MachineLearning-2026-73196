"""Lab 10: builds report.md and the GitHub Pages page docs/index.html from results/ and logs/.

    python make_report.py

Every number comes from a file written by a script of this lab; a part whose results are not
there yet says so instead of showing a number.
"""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
RESULTS = LAB / "results"
LOGS = LAB / "logs"
DOCS = LAB / "docs"

# The lab lives in the folder lab10 of the course repository; its workflow is .github/workflows/lab10.yml
# at the repository root (GitHub runs workflows only from there), Pages serve the repository root.
REPO = "MachineLearning-2026-73196"
OWNER = "vistula-team-project-73196"
FOLDER = "lab10"
WORKFLOW = "lab10.yml"
CODE_URL = f"https://github.com/{OWNER}/{REPO}/tree/main/{FOLDER}"
PAGES_URL = f"https://{OWNER}.github.io/{REPO}/{FOLDER}/docs/"
ACTIONS_URL = f"https://github.com/{OWNER}/{REPO}/actions/workflows/{WORKFLOW}"
# Replace these two with the links of the runs once they exist (see UPLOAD.md).
CI_GREEN_URL = ACTIONS_URL
CI_RED_URL = ACTIONS_URL

DEBT = [
    ("Training/serving skew through duplicated preprocessing",
     "The normalisation constants (mean 0.2860, std 0.3530) live twice: in the Lab 7 training code and in "
     "src/preprocess.py of the service, and every client must apply them too, because the API takes normalised "
     "floats. Nothing ties the copies together: if the model is retrained with other constants, the service keeps "
     "accepting inputs and answering, only worse. The regression test runs the service's own copy against the "
     "model, so it catches a mismatch between those two (that is the deliberately failing CI run), but not a client "
     "that normalises with other constants: most such inputs still pass the range check and get an answer. Fix: ship the constants inside the model artifact (or export the "
     "normalisation into the ONNX graph and accept raw 0..255 pixels), and test the card against the training config."),
    ("Model artifact without lineage, monitoring on a proxy",
     "model/model.onnx is a file copied by hand from lab08/runs; the training data version, code commit and "
     "hyperparameters that produced it are not recorded with it, so a retrain triggered by the policy cannot "
     "reproduce or compare against it (Sculley et al.: undeclared data dependencies, pipeline jungle). The drift "
     "monitor in turn watches one hand-picked feature, the mean intensity of the image: a shift that keeps the "
     "mean (a rotated or mirrored photo, a new kind of garment) passes unseen, and the accuracy trigger needs labels "
     "that production traffic does not have. Fix: a model registry entry (MLflow) per artifact, and drift on the "
     "model's own confidence and embedding as well as on the input."),
]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt(value, digits=2) -> str:
    return f"{float(value):,.{digits}f}"


def collect() -> dict:
    alerts = []
    if (LOGS / "alerts.jsonl").exists():
        alerts = [json.loads(line) for line in (LOGS / "alerts.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return {
        "card": load_json(LAB / "model" / "model.json"),
        "tests": load_json(RESULTS / "tests.json"),
        "load": load_rows(RESULTS / "load_test.csv"),
        "load_info": load_json(RESULTS / "load_test.json"),
        "offline": load_json(RESULTS / "offline.json"),
        "drift": load_json(RESULTS / "drift.json"),
        "alerts": alerts,
    }


# --- markdown -------------------------------------------------------------------------------------

def markdown(d: dict) -> str:
    card, tests, load, offline, drift = d["card"], d["tests"], d["load"], d["offline"], d["drift"]
    out = ["# Lab 10: Deployment and MLOps", "",
           "A FastAPI service for the Fashion-MNIST classifier of Labs 7–8, with tests in CI, a load test, request "
           f"logging and drift monitoring. Code: {CODE_URL}. Page: {PAGES_URL}", ""]

    out += ["## Item 1: model artifact and schemas", "",
            f"**Model:** `model/model.onnx` ({card['parameters']:,} parameters, "
            f"{(LAB / 'model' / 'model.onnx').stat().st_size / 1024:,.0f} KB), {card['source']}. "
            f"Lab 8 accuracy on the 10,000 test images: {card['lab8_test_accuracy']:.4f}.",
            "",
            "Lab 8 recommended #6 (static int8 quantization) for the Cloud tier. That model is a PyTorch quantized "
            "module, so serving it would put PyTorch with the fbgemm backend into the service and into every CI run. "
            "The float baseline is within the 0.25-point tie rule of Lab 8 (92.20% against 92.23%), and its ONNX "
            "export runs on ONNX Runtime alone, which Lab 8 showed gives the same 10,000 predictions as PyTorch "
            "and is 7× faster for one image. The deployed artifact is therefore the ONNX float baseline.", "",
            f"**Input schema:** JSON `{{\"image\": [[...28 numbers], ...28 rows]}}`, one 28×28 grayscale image, "
            f"float32, normalised as {card['input']['normalisation']}, so every value lies in [-0.810, 2.023]. "
            "**Output schema:** `probabilities` (10 numbers that sum to 1), `class_id`, `class_name`, "
            "`confidence`, `latency_ms`.", ""]

    out += ["## Item 2: REST service", "",
            "`src/service.py`. The ONNX session is created once in the FastAPI lifespan handler and kept in "
            "`app.state`; requests only run it. `POST /predict` validates shape (28×28), finite values and range, "
            "and answers 400 with a message that names the problem; a body that is not `{\"image\": ...}` also gets "
            "400 (FastAPI's default would be 422). `GET /health` returns the model name, its SHA-256 prefix, "
            "load time and uptime. Start: `cd src && uvicorn service:app --host 127.0.0.1 --port 8000`.", ""]

    out += ["## Item 3: tests", ""]
    if tests:
        out += [f"`pytest` on this machine: **{tests['summary']}**. Regression set: test images 0–999; accuracy "
                f"**{tests['regression_accuracy']:.4f}**, threshold {card['regression_threshold']} "
                f"(Lab 8 accuracy {card['lab8_test_accuracy']} minus 0.02).", ""]
    out += ["`tests/test_preprocess.py` (normalisation, schema checks, softmax, input hash), `tests/test_api.py` "
            "(TestClient: health, valid prediction, model loaded once, seven kinds of bad input → 400, request log), "
            "`tests/test_regression.py` (accuracy on the fixed 1000 images, API agrees with the model), "
            "`tests/test_monitoring.py` (KS/PSI, alert file, retraining policy).", ""]

    out += ["## Item 4: load test", ""]
    if load:
        info = d["load_info"]
        out += [f"Locust {info['locust']}, headless, {info['duration_s']} s per level, users spawned at once and "
                "sending the next request as soon as the previous answer arrives (no wait time). Server: one uvicorn "
                f"worker, ONNX Runtime with {info['ort_threads']} thread, on 127.0.0.1 of the same machine "
                f"({info['cpu']}, {info['cores']} logical cores, shared). Latency is Locust's, client side, in ms.", "",
                "| Users | Requests | Failures | Requests/s | p50 | p95 | p99 |", "|---|---|---|---|---|---|---|"]
        for r in load:
            out.append(f"| {r['users']} | {int(r['requests']):,} | {r['failures']} | {fmt(r['rps'], 1)} | "
                       f"{fmt(r['p50_ms'], 0)} | {fmt(r['p95_ms'], 0)} | {fmt(r['p99_ms'], 0)} |")
        out.append("")
    else:
        out += ["Not run yet: `python src/load_test.py`.", ""]
    if offline:
        out += [offline_text(offline), ""]
    if load:
        out += [load_analysis(load, offline), ""]

    out += ["## Item 5: CI", "",
            f"`.github/workflows/{WORKFLOW}` at the root of the course repository (GitHub runs workflows only from "
            f"there): on every push and pull request, Ubuntu, Python 3.11, in the folder `{FOLDER}`: "
            f"`pip install -r requirements.txt`, `pytest -v`. All runs: {ACTIONS_URL}. "
            f"Passing run: {CI_GREEN_URL}. Deliberately failing run: {CI_RED_URL}.", ""]

    out += ["## Item 6: monitoring", ""]
    if drift:
        out += drift_text(drift, d["alerts"]) + [""]
    else:
        out += ["Not run yet: `python src/simulate_drift.py`.", ""]
    out += ["**Retraining policy** (`monitoring.retraining_decision`): retrain when the drift alert fired on each of "
            "the last 3 days (one daily check over that day's requests), or when accuracy on a labelled sample of "
            "recent traffic is more than 5 percentage points below the deployment accuracy. A single alert day does "
            "not retrain. After a retrain the new model must pass the same regression test before it replaces this one.", ""]
    out += ["**Hidden technical debt:**", ""]
    for i, (title, text) in enumerate(DEBT, 1):
        out += [f"{i}. **{title}.** {text}", ""]
    out += ["## Item 7", "", "Everything is in this repository; Docker was not used. The page `docs/index.html` is the "
            "GitHub Pages view of this report. GitHub Pages serves static files only, so the API itself runs locally "
            "(or on any host that runs Python), not on the page.", ""]
    return "\n".join(out)


def offline_text(o: dict) -> str:
    text = (f"Offline, in one process (`src/bench_offline.py`, {o['repetitions']} calls, one image): ONNX Runtime alone "
            f"p50 {o['model']['p50_ms']:.3f} ms, p95 {o['model']['p95_ms']:.3f}, p99 {o['model']['p99_ms']:.3f}; "
            f"validation + model + softmax as in the handler p50 {o['handler']['p50_ms']:.3f} ms. ")
    lab9 = o.get("lab9")
    if lab9:
        text += (f"Lab 9 measured its CNN (a smaller {lab9['parameters']:,}-parameter model, PyTorch, "
                 f"{lab9['threads']} threads) at p50 {lab9['p50_ms']:.3f} ms, p95 {lab9['p95_ms']:.3f}, "
                 f"p99 {lab9['p99_ms']:.3f}. ")
    return text


def load_analysis(load: list[dict], offline: dict | None) -> str:
    """What the load-test table says, computed from the table itself."""
    one, top = load[0], load[-1]
    rps = [float(r["rps"]) for r in load]
    text = (f"With one user the median answer takes {fmt(one['p50_ms'], 0)} ms against "
            + (f"{offline['handler']['p50_ms']:.2f} ms for the same work offline; " if offline else "")
            + "the difference is the HTTP round trip, parsing 784 JSON numbers into the request model, and Locust's "
            f"own client. From 10 users on the throughput stays at {min(rps[1:]):.0f}–{max(rps[1:]):.0f} requests/s: "
            "one worker answers one request at a time, so it is saturated and the extra users only wait in its queue. "
            f"Latency then grows with the number of users as Little's law predicts: {top['users']} users / "
            f"{float(top['rps']):.0f} requests/s = {1000 * int(top['users']) / float(top['rps']):.0f} ms, measured mean "
            f"{float(top['mean_ms']):.0f} ms. More throughput needs more uvicorn workers (4 cores here) or batching "
            "requests into one model call, not a faster model: offline the model alone needs "
            + (f"{offline['model']['p50_ms']:.2f} ms." if offline else "well under a millisecond.")
            + " Locust reports percentiles rounded to two significant digits.")
    return text


def drift_intro(drift: dict) -> str:
    return (f"Every answered request is logged to `logs/requests.jsonl` (time, input hash, prediction, confidence, "
            f"latency, mean intensity). `src/simulate_drift.py` sent {len(drift['days'])} simulated days of "
            f"{drift['day_size']} requests through the service: days with unchanged test images, then days with "
            f"shifted images ({drift['shift']}; they still pass the input schema). After each day the drift check "
            "(`src/monitoring.py`) compared that day's mean intensities with 10,000 training images; alert when "
            "KS p < 0.01 or PSI > 0.2. The retraining policy was evaluated after each day with the day's accuracy "
            "(the simulation knows the labels).")


def day_row(d: dict) -> list[str]:
    reasons = "; ".join(d["retrain"]["reasons"])
    return [str(d["day"]), d["kind"], f"{d['ks_pvalue']:.2g}", f"{d['psi']:.3f}", "ALERT" if d["alert"] else "no",
            f"{d['accuracy']:.3f}", ("yes: " + reasons) if d["retrain"]["retrain"] else "no"]


DAY_HEADER = ["Day", "Inputs", "KS p", "PSI", "Alert", "Accuracy", "Retrain"]


def drift_notes(drift: dict) -> str:
    acc_day = next((d for d in drift["days"] if d["retrain"]["retrain"]
                    and any("accuracy" in r for r in d["retrain"]["reasons"])), None)
    text = (f"Unchanged days: mean intensity {drift['clean']['recent_mean']:.3f} against {drift['clean']['reference_mean']:.3f} "
            f"in training, no alert. Shifted days: {drift['shifted']['recent_mean']:.3f}, every check alerts, and accuracy "
            f"falls from {drift['clean']['accuracy']:.3f} to {drift['shifted']['accuracy']:.3f}. ")
    if acc_day:
        text += (f"On day {acc_day['day']} the accuracy rule fired before the 3-day rule, on one day of "
                 f"{drift['day_size']} labelled requests; with so few labels one day moves by about ±2 points, so in "
                 "production the accuracy rule should use a larger labelled sample or a rolling week. ")
    streak_day = next((d["day"] for d in drift["days"] if d["retrain"]["alert_streak_days"] >= 3), None)
    if streak_day:
        text += f"The rule of 3 consecutive alert days fired on day {streak_day}."
    return text


def drift_text(drift: dict, alerts: list) -> list[str]:
    lines = [drift_intro(drift), "", "| " + " | ".join(DAY_HEADER) + " |", "|" + "---|" * len(DAY_HEADER)]
    lines += ["| " + " | ".join(day_row(d)) + " |" for d in drift["days"]]
    lines += ["", drift_notes(drift)]
    if alerts:
        lines += ["", "The first alert as it stands in `logs/alerts.jsonl`:", "", "```", json.dumps(alerts[0]), "```"]
    return lines


# --- html -----------------------------------------------------------------------------------------

CSS = """
body{font:16px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:880px;margin:2rem auto;padding:0 1rem;color:#1d1d1f}
h1{font-size:1.7rem;margin-bottom:.2rem}h2{font-size:1.2rem;margin-top:2rem;border-bottom:1px solid #ddd;padding-bottom:.2rem}
.note{background:#fff7e0;border-left:4px solid #e0a800;padding:.6rem .9rem}
table{border-collapse:collapse;margin:.6rem 0}th,td{border:1px solid #ccc;padding:.3rem .7rem;text-align:right}
th:first-child,td:first-child{text-align:center}th{background:#f3f3f3}
pre{background:#f6f6f6;padding:.7rem;overflow-x:auto;font-size:.85rem;white-space:pre-wrap}
code{background:#f3f3f3;padding:0 .2rem}.ci a{display:inline-block;margin-right:1rem;padding:.4rem .8rem;border-radius:6px;color:#fff;text-decoration:none}
.green{background:#1a7f37}.red{background:#cf222e}.alert{color:#cf222e;font-weight:600}.ok{color:#1a7f37;font-weight:600}
.muted{color:#666}
"""


def md_code(text: str) -> str:
    """`code` of the markdown texts as <code> on the page (text already escaped)."""
    parts = text.split("`")
    return "".join(p if i % 2 == 0 else f"<code>{p}</code>" for i, p in enumerate(parts))


def page(d: dict) -> str:
    card, tests, load, offline, drift = d["card"], d["tests"], d["load"], d["offline"], d["drift"]
    e = html.escape
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>ML Systems Lab 10: Deployment and MLOps</title><style>{CSS}</style></head><body>",
             "<h1>ML Systems Lab 10: Deployment and MLOps</h1>",
             "<p class='muted'>Fashion-MNIST classifier (Labs 7–8) served with FastAPI, tested in GitHub Actions, "
             "load-tested with Locust, monitored for input drift.</p>",
             "<p class='note'>GitHub Pages serves static files only, so the FastAPI service does not run on this page. "
             "It runs locally: <code>pip install -r requirements.txt</code>, then "
             "<code>cd src &amp;&amp; uvicorn service:app --host 127.0.0.1 --port 8000</code>. This page shows the "
             "evidence: CI runs, load-test table, drift alert, technical debt.</p>"]

    parts += ["<h2>Continuous integration</h2>",
              f"<p>Workflow <a href='{e(ACTIONS_URL)}'><code>.github/workflows/{WORKFLOW}</code></a> at the repository root: "
              f"on every push, Ubuntu + Python 3.11, in <code>{FOLDER}/</code>: "
              "<code>pip install -r requirements.txt</code>, <code>pytest -v</code>.</p>",
              f"<p class='ci'><a id='ci-green' class='green' href='{e(CI_GREEN_URL)}'>Passing run</a>"
              f"<a id='ci-red' class='red' href='{e(CI_RED_URL)}'>Deliberately failing run</a></p>"]
    if tests:
        parts.append(f"<p>Locally: <b>{e(tests['summary'])}</b>. Regression test: accuracy on the fixed 1000 test images "
                     f"<b>{tests['regression_accuracy']:.4f}</b> ≥ threshold {card['regression_threshold']} "
                     f"(Lab 8 accuracy {card['lab8_test_accuracy']} − 0.02).</p>")

    parts += ["<h2>Service</h2>",
              f"<p>Model <code>model/model.onnx</code>: {e(card['source'])}, {card['parameters']:,} parameters, "
              f"Lab 8 test accuracy {card['lab8_test_accuracy']}. Loaded once at startup.</p>",
              "<p><code>POST /predict</code> takes <code>{\"image\": 28×28 floats}</code>, grayscale, float32, normalised "
              f"{e(card['input']['normalisation'])} (values in [−0.810, 2.023]) and returns 10 class probabilities, the "
              "class and its confidence. Wrong shape, NaN, out-of-range values or a wrong body → <b>400</b> with a message. "
              "<code>GET /health</code> → model name, hash, load time, uptime.</p>"]

    parts.append("<h2>Load test (Locust)</h2>")
    if load:
        info = d["load_info"]
        parts.append(f"<p>{info['duration_s']} s per level, no wait between requests, one uvicorn worker, "
                     f"server and Locust on 127.0.0.1 of one machine ({e(info['cpu'])}, {info['cores']} logical cores). Latency in ms.</p>")
        parts.append("<table><tr><th>Users</th><th>Requests</th><th>Failures</th><th>Requests/s</th><th>p50</th><th>p95</th><th>p99</th></tr>")
        for r in load:
            parts.append(f"<tr><td>{r['users']}</td><td>{int(r['requests']):,}</td><td>{r['failures']}</td><td>{fmt(r['rps'], 1)}</td>"
                         f"<td>{fmt(r['p50_ms'], 0)}</td><td>{fmt(r['p95_ms'], 0)}</td><td>{fmt(r['p99_ms'], 0)}</td></tr>")
        parts.append("</table>")
    else:
        parts.append("<p class='muted'>Not run yet.</p>")
    if offline:
        parts.append(f"<p>{md_code(e(offline_text(offline)))}</p>")
    if load:
        parts.append(f"<p>{md_code(e(load_analysis(load, offline)))}</p>")

    parts.append("<h2>Monitoring and drift</h2>")
    if drift:
        parts.append(f"<p>{md_code(e(drift_intro(drift)))}</p>")
        parts.append("<table><tr>" + "".join(f"<th>{h}</th>" for h in DAY_HEADER) + "</tr>")
        for day in drift["days"]:
            cells = day_row(day)
            cells[4] = "<span class='alert'>ALERT</span>" if day["alert"] else "<span class='ok'>no</span>"
            parts.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
        parts.append("</table>")
        parts.append(f"<p>{e(drift_notes(drift))}</p>")
        if d_alerts := d["alerts"]:
            parts.append("<p>The first alert in <code>logs/alerts.jsonl</code> (the service's monitoring log):</p>"
                         f"<pre>{e(json.dumps(d_alerts[0], indent=1))}</pre>")
    else:
        parts.append("<p class='muted'>Not run yet.</p>")
    parts.append("<p><b>Retraining policy:</b> retrain when the drift alert fired on 3 consecutive days, or when "
                 "accuracy on a labelled sample of recent traffic falls more than 5 percentage points below the "
                 "deployment accuracy. The new model must pass the same regression test before it is deployed.</p>")

    parts.append("<h2>Hidden technical debt</h2><ol>")
    for title, text in DEBT:
        parts.append(f"<li><b>{e(title)}.</b> {e(text)}</li>")
    parts.append("</ol>")
    parts.append(f"<p class='muted'>Code: <a href='{e(CODE_URL)}'>{e(CODE_URL.removeprefix('https://'))}</a>. "
                 "Built by <code>src/make_report.py</code> from the files in <code>results/</code> and <code>logs/</code>.</p>")
    parts.append("</body></html>\n")
    return "\n".join(parts)


def main() -> None:
    d = collect()
    (LAB / "report.md").write_text(markdown(d), encoding="utf-8")
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(page(d), encoding="utf-8")
    (DOCS / ".nojekyll").touch()
    print(f"Saved {LAB / 'report.md'} and {DOCS / 'index.html'}")


if __name__ == "__main__":
    main()
