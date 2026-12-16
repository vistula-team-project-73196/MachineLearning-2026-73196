"""Shared fixtures: src/ on the import path, the regression set, and a test client whose request
log goes to a temporary file instead of logs/requests.jsonl."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "src"))


@pytest.fixture(scope="session")
def card() -> dict:
    return json.loads((LAB / "model" / "model.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def test_set() -> tuple[np.ndarray, np.ndarray]:
    data = np.load(LAB / "data" / "test_1000.npz")
    return data["images"], data["labels"]


@pytest.fixture(scope="session")
def log_path(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("logs") / "requests.jsonl"


@pytest.fixture(scope="session")
def client(log_path):
    os.environ["LOG_PATH"] = str(log_path)
    import service
    service.LOG_PATH = log_path
    from fastapi.testclient import TestClient
    with TestClient(service.app) as test_client:   # the with-block runs the startup (model load)
        yield test_client
