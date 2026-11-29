"""
Tests for POST /api/stories/generate endpoint.
"""

import os
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "app.config")

from unittest.mock import patch
import django
django.setup()

from django.test import TestCase
from rest_framework.test import APIClient


VALID_PAYLOAD = {
    "genre": "Fantasy",
    "character": "Alex",
    "setting": "Magical Forest",
    "tone": "Adventure",
    "length": "medium",
}

MOCK_STORY_RESULT = {
    "title": "Alex's Adventure in the Magical Forest",
    "story": (
        "Alex stepped into the forest, eyes wide with wonder. "
        "Ancient trees towered overhead, their branches whispering secrets "
        "in a language only the wind understood."
    ),
}


class StoryGenerateEndpointTest(TestCase):
    """Tests for POST /api/stories/generate."""

    def setUp(self):
        self.client = APIClient()
        self.url = "/api/stories/generate"

    # ------------------------------------------------------------------
    # Happy-path tests
    # ------------------------------------------------------------------

    def test_generate_returns_200_with_valid_payload(self):
        """A valid request should return 200 with title and story."""
        with patch(
            "app.services.story_service.generate_story",
            return_value=MOCK_STORY_RESULT,
        ):
            response = self.client.post(self.url, VALID_PAYLOAD, format="json")

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("title", data)
        self.assertIn("story", data)
        self.assertIsInstance(data["title"], str)
        self.assertIsInstance(data["story"], str)

    def test_generate_with_custom_prompt(self):
        """Custom prompt should be accepted and forwarded to the service."""
        payload = {**VALID_PAYLOAD, "custom_prompt": "In a land far away,"}
        with patch(
            "app.services.story_service.generate_story",
            return_value=MOCK_STORY_RESULT,
        ) as mock_service:
            response = self.client.post(self.url, payload, format="json")

        self.assertEqual(response.status_code, 200)
        call_kwargs = mock_service.call_args.kwargs
        self.assertEqual(call_kwargs["custom_prompt"], "In a land far away,")

    def test_generate_with_short_length(self):
        """Length 'short' should be accepted."""
        payload = {**VALID_PAYLOAD, "length": "short"}
        with patch(
            "app.services.story_service.generate_story",
            return_value=MOCK_STORY_RESULT,
        ):
            response = self.client.post(self.url, payload, format="json")

        self.assertEqual(response.status_code, 200)

    def test_generate_with_long_length(self):
        """Length 'long' should be accepted."""
        payload = {**VALID_PAYLOAD, "length": "long"}
        with patch(
            "app.services.story_service.generate_story",
            return_value=MOCK_STORY_RESULT,
        ):
            response = self.client.post(self.url, payload, format="json")

        self.assertEqual(response.status_code, 200)

    def test_generate_default_length_is_medium(self):
        """Omitting 'length' should default to 'medium'."""
        payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "length"}
        with patch(
            "app.services.story_service.generate_story",
            return_value=MOCK_STORY_RESULT,
        ) as mock_service:
            response = self.client.post(self.url, payload, format="json")

        self.assertEqual(response.status_code, 200)
        call_kwargs = mock_service.call_args.kwargs
        self.assertEqual(call_kwargs["length"], "medium")

    # ------------------------------------------------------------------
    # Validation error tests
    # ------------------------------------------------------------------

    def test_generate_missing_genre_returns_400(self):
        """Omitting 'genre' should return 400."""
        payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "genre"}
        response = self.client.post(self.url, payload, format="json")
        self.assertEqual(response.status_code, 400)

    def test_generate_missing_character_returns_400(self):
        """Omitting 'character' should return 400."""
        payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "character"}
        response = self.client.post(self.url, payload, format="json")
        self.assertEqual(response.status_code, 400)

    def test_generate_missing_setting_returns_400(self):
        """Omitting 'setting' should return 400."""
        payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "setting"}
        response = self.client.post(self.url, payload, format="json")
        self.assertEqual(response.status_code, 400)

    def test_generate_missing_tone_returns_400(self):
        """Omitting 'tone' should return 400."""
        payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "tone"}
        response = self.client.post(self.url, payload, format="json")
        self.assertEqual(response.status_code, 400)

    def test_generate_invalid_length_returns_400(self):
        """An invalid 'length' value should return 400."""
        payload = {**VALID_PAYLOAD, "length": "extra-long"}
        response = self.client.post(self.url, payload, format="json")
        self.assertEqual(response.status_code, 400)

    # ------------------------------------------------------------------
    # Error handling tests
    # ------------------------------------------------------------------

    def test_generate_model_not_loaded_returns_503(self):
        """When the model is not loaded, endpoint should return 503."""
        with patch(
            "app.services.story_service.generate_story",
            side_effect=RuntimeError("Model not loaded"),
        ):
            response = self.client.post(self.url, VALID_PAYLOAD, format="json")

        self.assertEqual(response.status_code, 503)
        data = response.json()
        self.assertIn("error", data)

    def test_generate_internal_error_returns_500(self):
        """Unexpected exceptions should return 500."""
        with patch(
            "app.services.story_service.generate_story",
            side_effect=Exception("Unexpected GPU error"),
        ):
            response = self.client.post(self.url, VALID_PAYLOAD, format="json")

        self.assertEqual(response.status_code, 500)
        data = response.json()
        self.assertIn("error", data)
