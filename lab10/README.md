# ML Systems Lab 10: Deployment and MLOps

FastAPI service for the Fashion-MNIST classifier of Labs 7–8, tests in GitHub Actions, a Locust load test, request logging and drift monitoring. The report is `report.md`; the same content as a page is `docs/index.html`, published by GitHub Pages of the course repository (branch `main`, folder `/ (root)`) at https://vistula-team-project-73196.github.io/MachineLearning-2026-73196/lab10/docs/. GitHub Pages serves static files, so the API itself runs locally. All commands below run from this folder, `lab10`.

    pip install -r requirements.txt
    pytest                                   # what CI runs
    cd src
    uvicorn service:app --host 127.0.0.1 --port 8000

    curl http://127.0.0.1:8000/health
    python client_example.py                 # posts one test image to /predict

Layout:

- `model/model.onnx`, `model/model.json`: the deployed model (Lab 8 ONNX export of the float baseline) and its card with the regression threshold.
- `data/test_1000.npz`: the fixed 1000 test images of the regression test; `data/reference.npz`: mean intensity of 10,000 training images, the drift reference.
- `src/service.py` (the API), `src/preprocess.py` (input schema), `src/monitoring.py` (KS/PSI drift check, alerts, retraining policy).
- `tests/`: preprocessing, API (TestClient), regression, monitoring. `.github/workflows/lab10.yml` at the root of the course repository runs them on every push, with `lab10` as its working directory.
- `src/load_test.py` + `src/locustfile.py` (item 4, needs `requirements-load.txt`), `src/bench_offline.py`, `src/simulate_drift.py` (item 6), `src/make_report.py` (report and page), `src/run_all.py` (all of it in order).
- `logs/`: `requests.jsonl` (one line per request), `drift.jsonl` (every drift check), `alerts.jsonl` (alerts) from the drift simulation.
- `src/make_fixtures.py` built `model/` and `data/` from the course folder (Lab 8 and the Fashion-MNIST files); it is kept for the record and is not needed to run anything here.
