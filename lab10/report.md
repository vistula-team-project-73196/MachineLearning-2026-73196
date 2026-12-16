# Lab 10: Deployment and MLOps

A FastAPI service for the Fashion-MNIST classifier of Labs 7–8, with tests in CI, a load test, request logging and drift monitoring. Code: https://github.com/vistula-team-project-73196/MachineLearning-2026-73196/tree/main/lab10. Page: https://vistula-team-project-73196.github.io/MachineLearning-2026-73196/lab10/docs/

## Item 1: model artifact and schemas

**Model:** `model/model.onnx` (1,000,690 parameters, 3,910 KB), lab08/runs/baseline.onnx: ONNX export (opset 17) of the Lab 7 float baseline CNN. Lab 8 accuracy on the 10,000 test images: 0.9220.

Lab 8 recommended #6 (static int8 quantization) for the Cloud tier. That model is a PyTorch quantized module, so serving it would put PyTorch with the fbgemm backend into the service and into every CI run. The float baseline is within the 0.25-point tie rule of Lab 8 (92.20% against 92.23%), and its ONNX export runs on ONNX Runtime alone, which Lab 8 showed gives the same 10,000 predictions as PyTorch and is 7× faster for one image. The deployed artifact is therefore the ONNX float baseline.

**Input schema:** JSON `{"image": [[...28 numbers], ...28 rows]}`, one 28×28 grayscale image, float32, normalised as (pixel / 255 - 0.2860) / 0.3530, so every value lies in [-0.810, 2.023]. **Output schema:** `probabilities` (10 numbers that sum to 1), `class_id`, `class_name`, `confidence`, `latency_ms`.

## Item 2: REST service

`src/service.py`. The ONNX session is created once in the FastAPI lifespan handler and kept in `app.state`; requests only run it. `POST /predict` validates shape (28×28), finite values and range, and answers 400 with a message that names the problem; a body that is not `{"image": ...}` also gets 400 (FastAPI's default would be 422). `GET /health` returns the model name, its SHA-256 prefix, load time and uptime. Start: `cd src && uvicorn service:app --host 127.0.0.1 --port 8000`.

## Item 3: tests

`pytest` on this machine: **34 passed in 1.55s**. Regression set: test images 0–999; accuracy **0.9230**, threshold 0.902 (Lab 8 accuracy 0.922 minus 0.02).

`tests/test_preprocess.py` (normalisation, schema checks, softmax, input hash), `tests/test_api.py` (TestClient: health, valid prediction, model loaded once, seven kinds of bad input → 400, request log), `tests/test_regression.py` (accuracy on the fixed 1000 images, API agrees with the model), `tests/test_monitoring.py` (KS/PSI, alert file, retraining policy).

## Item 4: load test

Locust 2.28.0, headless, 30 s per level, users spawned at once and sending the next request as soon as the previous answer arrives (no wait time). Server: one uvicorn worker, ONNX Runtime with 1 thread, on 127.0.0.1 of the same machine (Intel(R) Xeon(R) W-2295 CPU @ 3.00GHz, 4 logical cores, shared). Latency is Locust's, client side, in ms.

| Users | Requests | Failures | Requests/s | p50 | p95 | p99 |
|---|---|---|---|---|---|---|
| 1 | 5,511 | 0 | 189.9 | 4 | 10 | 15 |
| 10 | 12,016 | 0 | 412.9 | 22 | 33 | 48 |
| 50 | 11,691 | 0 | 402.6 | 110 | 180 | 200 |
| 100 | 12,722 | 0 | 429.6 | 220 | 280 | 330 |

Offline, in one process (`src/bench_offline.py`, 1000 calls, one image): ONNX Runtime alone p50 0.368 ms, p95 0.861, p99 2.392; validation + model + softmax as in the handler p50 0.446 ms. Lab 9 measured its CNN (a smaller 20,490-parameter model, PyTorch, 2 threads) at p50 0.536 ms, p95 0.841, p99 1.501. 

With one user the median answer takes 4 ms against 0.45 ms for the same work offline; the difference is the HTTP round trip, parsing 784 JSON numbers into the request model, and Locust's own client. From 10 users on the throughput stays at 403–430 requests/s: one worker answers one request at a time, so it is saturated and the extra users only wait in its queue. Latency then grows with the number of users as Little's law predicts: 100 users / 430 requests/s = 233 ms, measured mean 227 ms. More throughput needs more uvicorn workers (4 cores here) or batching requests into one model call, not a faster model: offline the model alone needs 0.37 ms. Locust reports percentiles rounded to two significant digits.

## Item 5: CI

`.github/workflows/lab10.yml` at the root of the course repository (GitHub runs workflows only from there): on every push and pull request, Ubuntu, Python 3.11, in the folder `lab10`: `pip install -r requirements.txt`, `pytest -v`. All runs: https://github.com/vistula-team-project-73196/MachineLearning-2026-73196/actions/workflows/lab10.yml. Passing run: https://github.com/vistula-team-project-73196/MachineLearning-2026-73196/actions/workflows/lab10.yml. Deliberately failing run: https://github.com/vistula-team-project-73196/MachineLearning-2026-73196/actions/workflows/lab10.yml.

## Item 6: monitoring

Every answered request is logged to `logs/requests.jsonl` (time, input hash, prediction, confidence, latency, mean intensity). `src/simulate_drift.py` sent 5 simulated days of 200 requests through the service: days with unchanged test images, then days with shifted images (+0.15 on every pixel (0..1 scale), clipped at 1; they still pass the input schema). After each day the drift check (`src/monitoring.py`) compared that day's mean intensities with 10,000 training images; alert when KS p < 0.01 or PSI > 0.2. The retraining policy was evaluated after each day with the day's accuracy (the simulation knows the labels).

| Day | Inputs | KS p | PSI | Alert | Accuracy | Retrain |
|---|---|---|---|---|---|---|
| 1 | clean | 0.3 | 0.032 | no | 0.925 | no |
| 2 | clean | 0.87 | 0.042 | no | 0.925 | no |
| 3 | shifted | 5.3e-37 | 4.173 | ALERT | 0.870 | yes: accuracy 0.8700 is 5.2 points below 0.9220 |
| 4 | shifted | 1.6e-36 | 4.064 | ALERT | 0.880 | no |
| 5 | shifted | 8.4e-36 | 3.163 | ALERT | 0.895 | yes: drift alert on 3 consecutive days |

Unchanged days: mean intensity 0.294 against 0.287 in training, no alert. Shifted days: 0.431, every check alerts, and accuracy falls from 0.925 to 0.882. On day 3 the accuracy rule fired before the 3-day rule, on one day of 200 labelled requests; with so few labels one day moves by about ±2 points, so in production the accuracy rule should use a larger labelled sample or a rolling week. The rule of 3 consecutive alert days fired on day 5.

The first alert as it stands in `logs/alerts.jsonl`:

```
{"time": "2026-12-16T16:56:45+00:00", "level": "ALERT", "type": "input_drift", "label": "day 3: shifted inputs (+0.15 brightness)", "message": "input distribution drifted: KS p=5.32e-37 < 0.01; PSI=4.173 > 0.2", "ks_pvalue": 5.316364959381904e-37, "psi": 4.172955603160009, "window": 200}
```

**Retraining policy** (`monitoring.retraining_decision`): retrain when the drift alert fired on each of the last 3 days (one daily check over that day's requests), or when accuracy on a labelled sample of recent traffic is more than 5 percentage points below the deployment accuracy. A single alert day does not retrain. After a retrain the new model must pass the same regression test before it replaces this one.

**Hidden technical debt:**

1. **Training/serving skew through duplicated preprocessing.** The normalisation constants (mean 0.2860, std 0.3530) live twice: in the Lab 7 training code and in src/preprocess.py of the service, and every client must apply them too, because the API takes normalised floats. Nothing ties the copies together: if the model is retrained with other constants, the service keeps accepting inputs and answering, only worse. The regression test runs the service's own copy against the model, so it catches a mismatch between those two (that is the deliberately failing CI run), but not a client that normalises with other constants: most such inputs still pass the range check and get an answer. Fix: ship the constants inside the model artifact (or export the normalisation into the ONNX graph and accept raw 0..255 pixels), and test the card against the training config.

2. **Model artifact without lineage, monitoring on a proxy.** model/model.onnx is a file copied by hand from lab08/runs; the training data version, code commit and hyperparameters that produced it are not recorded with it, so a retrain triggered by the policy cannot reproduce or compare against it (Sculley et al.: undeclared data dependencies, pipeline jungle). The drift monitor in turn watches one hand-picked feature, the mean intensity of the image: a shift that keeps the mean (a rotated or mirrored photo, a new kind of garment) passes unseen, and the accuracy trigger needs labels that production traffic does not have. Fix: a model registry entry (MLflow) per artifact, and drift on the model's own confidence and embedding as well as on the input.

## Item 7

Everything is in this repository; Docker was not used. The page `docs/index.html` is the GitHub Pages view of this report. GitHub Pages serves static files only, so the API itself runs locally (or on any host that runs Python), not on the page.
