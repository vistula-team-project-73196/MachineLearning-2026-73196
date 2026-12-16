"""Lab 10, item 4: Locust user for the load test (run by load_test.py).

Each user posts one of the fixed 1000 test images to /predict and sends the next request as soon
as the answer arrives (no wait time), so N users keep N requests in flight.
"""
import random
from pathlib import Path

import numpy as np
from locust import HttpUser, constant, task

from preprocess import normalize

LAB = Path(__file__).resolve().parents[1]
_images = np.load(LAB / "data" / "test_1000.npz")["images"]
PAYLOADS = [{"image": normalize(img).tolist()} for img in _images[:200]]


class Client(HttpUser):
    wait_time = constant(0)

    @task
    def predict(self):
        with self.client.post("/predict", json=random.choice(PAYLOADS), catch_response=True) as answer:
            if answer.status_code != 200:
                answer.failure(f"status {answer.status_code}")
