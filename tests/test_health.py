"""
Tests for the /health endpoint.
"""

import os
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "app.config")

from unittest.mock import patch, MagicMock
import django
django.setup()

from django.test import TestCase
from rest_framework.test import APIClient


class HealthEndpointTest(TestCase):
    """Tests for GET /health."""

    def setUp(self):
        self.client = APIClient()

    def test_health_returns_200_when_model_loaded(self):
        """When the model is loaded, /health should return 200 with status 'ok'."""
        mock_model = MagicMock()
        mock_tokenizer = MagicMock()
        mock_tokenizer.vocab_size = 50257

        with patch("app.ml.inference.get_model", return_value=mock_model), \
             patch("app.ml.inference.get_tokenizer", return_value=mock_tokenizer):
            response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["model_loaded"])
        self.assertEqual(data["vocab_size"], 50257)

    def test_health_returns_503_when_model_not_loaded(self):
        """When model is not loaded, /health should return 503 with status 'degraded'."""
        with patch(
            "app.ml.inference.get_model",
            side_effect=RuntimeError("Model not loaded"),
        ):
            response = self.client.get("/health")

        self.assertEqual(response.status_code, 503)
        data = response.json()
        self.assertEqual(data["status"], "degraded")
        self.assertFalse(data["model_loaded"])

    def test_health_includes_endpoints_list(self):
        """Health response should list available endpoints."""
        mock_model = MagicMock()
        mock_tokenizer = MagicMock()
        mock_tokenizer.vocab_size = 50257

        with patch("app.ml.inference.get_model", return_value=mock_model), \
             patch("app.ml.inference.get_tokenizer", return_value=mock_tokenizer):
            response = self.client.get("/health")

        data = response.json()
        self.assertIn("endpoints", data)
        self.assertIsInstance(data["endpoints"], list)
        self.assertTrue(len(data["endpoints"]) >= 2)
