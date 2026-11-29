"""
Stories API endpoint.

GET  /api/stories/generate  → Returns available story generation options.
POST /api/stories/generate  → Accepts story parameters and returns a generated title + story.

Age-based content gating
------------------------
If the request carries a valid JWT (Authorization: Bearer <token>), the user's
age_group is extracted from the token and injected into the story prompt so that
Gemini tailors the content appropriately:

  children    → safe, friendly, PG content
  teen        → mild adventure / drama, no explicit content
  young_adult → moderate themes, no graphic violence / adult content
  adult       → unrestricted (within platform policy)

Unauthenticated requests default to "adult" so that existing integrations
(e.g., API testing tools) are not broken.
"""

import logging

from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from app.schemas.story import StoryGenerateRequestSerializer, StoryGenerateResponseSerializer
from app.services import story_service
from app.api.auth import get_user_from_request

logger = logging.getLogger(__name__)


class StoryGenerateView(APIView):
    """
    GET  /api/stories/generate
    Returns available options for story generation (genres, tones, lengths, defaults).
    Useful for the frontend to populate form dropdowns dynamically.

    POST /api/stories/generate
    Generates a short story using the trained SLM.

    Request body (JSON):
        {
            "genre":         "Fantasy",
            "character":     "Alex",
            "setting":       "Magical Forest",
            "tone":          "Adventure",
            "length":        "medium",    # optional, default "medium"
            "custom_prompt": "",          # optional — overrides structured prompt
            "temperature":   0.85,        # optional
            "top_k":         50           # optional
        }

    The age_group field is injected automatically from the JWT — the client
    does NOT need to send it.

    Response (200):
        {
            "title": "...",
            "story": "..."
        }
    """

    authentication_classes = []
    permission_classes = []

    def get(self, request: Request) -> Response:
        """
        GET /api/stories/generate

        Returns the supported options for story generation.
        No body required — use this to populate frontend form fields.
        """
        return Response(
            {
                "endpoint": "POST /api/stories/generate",
                "description": "Generate a short story using the StoryForge SLM.",
                "options": {
                    "genre": {
                        "type": "string",
                        "required": True,
                        "examples": [
                            "Fantasy",
                            "Sci-Fi",
                            "Horror",
                            "Romance",
                            "Mystery",
                            "Adventure",
                            "Thriller",
                            "Historical",
                        ],
                    },
                    "character": {
                        "type": "string",
                        "required": True,
                        "description": "Name of the main character / protagonist.",
                        "examples": ["Alex", "Luna", "Marcus", "Aria"],
                    },
                    "setting": {
                        "type": "string",
                        "required": True,
                        "description": "Where the story takes place.",
                        "examples": [
                            "Magical Forest",
                            "Space Station",
                            "Victorian London",
                            "Desert Island",
                        ],
                    },
                    "tone": {
                        "type": "string",
                        "required": True,
                        "examples": [
                            "Adventure",
                            "Dark",
                            "Romantic",
                            "Humorous",
                            "Mysterious",
                            "Dramatic",
                            "Hopeful",
                        ],
                    },
                    "length": {
                        "type": "string",
                        "required": False,
                        "default": "medium",
                        "choices": {
                            "short": "~100 tokens",
                            "medium": "~250 tokens",
                            "long": "~500 tokens",
                        },
                    },
                    "custom_prompt": {
                        "type": "string",
                        "required": False,
                        "default": "",
                        "description": (
                            "Optional free-form prompt. If provided, overrides the "
                            "structured prompt built from genre/character/setting/tone."
                        ),
                    },
                    "temperature": {
                        "type": "float",
                        "required": False,
                        "default": 0.85,
                        "min": 0.1,
                        "max": 2.0,
                        "description": "Sampling temperature. Lower = more deterministic.",
                    },
                    "top_k": {
                        "type": "integer",
                        "required": False,
                        "default": 50,
                        "min": 0,
                        "max": 500,
                        "description": "Top-k filtering. Set to 0 to disable.",
                    },
                },
                "example_request": {
                    "genre": "Fantasy",
                    "character": "Luna",
                    "setting": "Enchanted Forest",
                    "tone": "Adventure",
                    "length": "medium",
                    "temperature": 0.85,
                    "top_k": 50,
                },
                "example_response": {
                    "title": "Luna's Fantasy Adventure",
                    "story": "Once upon a time, in an enchanted forest...",
                },
            },
            status=status.HTTP_200_OK,
        )

    def post(self, request: Request) -> Response:
        """
        POST /api/stories/generate

        Generates a story from the provided parameters.
        """
        # 1. Extract age_group from JWT (if present); default to "adult"
        user = get_user_from_request(request)
        age_group = user.age_group if user else "adult"

        # 2. Inject age_group into the incoming data for validation
        payload = request.data.copy()
        payload["age_group"] = age_group

        # 3. Validate the request payload
        serializer = StoryGenerateRequestSerializer(data=payload)
        if not serializer.is_valid():
            return Response(
                {"error": "Invalid request parameters.", "detail": serializer.errors},
                status=status.HTTP_400_BAD_REQUEST,
            )

        data = serializer.validated_data

        logger.info(
            "Story request: user=%s age_group=%s genre=%s",
            user.email if user else "anonymous",
            age_group,
            data["genre"],
        )

        # 4. Delegate to the service layer
        try:
            result = story_service.generate_story(
                genre=data["genre"],
                character=data["character"],
                setting=data["setting"],
                tone=data["tone"],
                length=data.get("length", "medium"),
                custom_prompt=data.get("custom_prompt") or None,
                temperature=data.get("temperature", 0.85),
                top_k=data.get("top_k", 50),
                age_group=age_group,
            )
        except RuntimeError as exc:
            logger.exception("Model not ready: %s", exc)
            return Response(
                {
                    "error": "Model is not available.",
                    "detail": (
                        "The SLM checkpoint may not be loaded. "
                        "Place your trained 'best_model_params.pt' in the "
                        "checkpoints/ directory and restart the server."
                    ),
                },
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("Story generation failed: %s", exc)
            return Response(
                {"error": "Story generation failed.", "detail": str(exc)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        # 5. Serialise and return the response
        response_serializer = StoryGenerateResponseSerializer(result)
        return Response(response_serializer.data, status=status.HTTP_200_OK)

