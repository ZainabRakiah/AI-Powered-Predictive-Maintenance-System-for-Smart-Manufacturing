"""Regression tests for JSON validation at the Flask prediction endpoint."""
import unittest
from unittest.mock import patch

import numpy as np
from app import app, JSON_TO_COL


class FakeModel:
    def __init__(self):
        self.calls = 0

    def predict_proba(self, X):
        self.calls += 1
        if not np.isfinite(X.drop(columns=["Type"]).to_numpy(dtype=float)).all():
            raise ValueError("non-finite sensor value")
        return np.array([[0.8, 0.2]])


class PredictValidationTest(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.artifact = {
            "model": self.model,
            "feature_cols": list(JSON_TO_COL.values()),
        }
        self.client = app.test_client()
        self.valid = {
            "type": "M", "air_temp": 300, "process_temp": 310,
            "rpm": 1500, "torque": 40, "tool_wear": 50,
        }
        self.load = patch("app.load_artifact", return_value=self.artifact)
        self.load_mock = self.load.start()
        self.addCleanup(self.load.stop)

    def test_non_object_payloads(self):
        for payload in (42, True, ["type"], "type"):
            with self.subTest(payload=payload):
                response = self.client.post("/predict", json=payload)
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.get_json())
        self.load_mock.assert_not_called()

    def test_invalid_sensor_readings(self):
        for value in ("nan", "inf", "-inf", True, "not a number", 10**400):
            with self.subTest(value=value):
                response = self.client.post("/predict", json={**self.valid, "rpm": value})
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.get_json())
        self.load_mock.assert_not_called()
        self.assertEqual(self.model.calls, 0)

    def test_missing_and_invalid_type(self):
        for payload in ({"type": "M"}, {**self.valid, "type": "Z"}):
            with self.subTest(payload=payload):
                response = self.client.post("/predict", json=payload)
                self.assertEqual(response.status_code, 400)
        self.load_mock.assert_not_called()

    def test_valid_request(self):
        response = self.client.post("/predict", json={**self.valid, "rpm": "1500"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"prediction": "Machine Healthy", "failure_probability": 0.2})
        self.assertEqual(self.model.calls, 1)


if __name__ == "__main__":
    unittest.main()
