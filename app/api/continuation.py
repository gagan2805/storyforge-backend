"""
Story continuation API endpoint.

POST /api/stories/continue
    Accepts the full story so far + the user's chosen direction and returns
    the new chapter text, an updated full story, and two suggestion chips
    for the next reader choice.
"""

import logging

from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from app.schemas.story import StoryContinueRequestSerializer, StoryContinueResponseSerializer
from app.services import continuation_service
from app.api.auth import get_user_from_request

logger = logging.getLogger(__name__)


class StoryContinueView(APIView):
    """
    POST /api/stories/continue

    Generates the next chapter of an in-progress interactive story.

    Request body (JSON):
        {
            "genre":          "Fantasy",
            "character":      "A brave explorer",
            "setting":        "Magical Forest",
            "tone":           "Adventure",
            "length":         "medium",          # optional, default "medium"
            "story_so_far":   "Chapter 1 text…", # all previous chapters joined
            "chapter_number": 2,                 # chapter number to generate
            "choice":         "Celebrate with the forest creatures under the moonlight",
            "temperature":    0.85,              # optional
            "top_k":          50                 # optional
        }

    Response (200):
        {
            "chapter_number": 2,
            "chapter_title":  "Chapter 2: Celebrate With The",
            "chapter_text":   "New chapter text only…",
            "story_so_far":   "Chapter 1 text…\n\nChapter 2 text…",
            "suggestions":    [
                "Dance with the moonlit sprites until dawn",
                "Discover a hidden map carved into the ancient tree"
            ]
        }
    """

    authentication_classes = []
    permission_classes = []

    def post(self, request: Request) -> Response:
        # 1. Validate the request payload
        serializer = StoryContinueRequestSerializer(data=request.data)
        if not serializer.is_valid():
            logger.warning("Invalid /api/stories/continue payload: %s", serializer.errors)
            return Response(
                {"error": "Invalid request parameters.", "detail": serializer.errors},
                status=status.HTTP_400_BAD_REQUEST,
            )

        data = serializer.validated_data
        user = get_user_from_request(request)
        age_group = user.age_group if user else "adult"

        # 2. Delegate to the continuation service
        try:
            result = continuation_service.continue_story(
                genre=data["genre"],
                character=data["character"],
                setting=data["setting"],
                tone=data["tone"],
                story_so_far=data["story_so_far"],
                chapter_number=data["chapter_number"],
                choice=data["choice"],
                length=data.get("length", "medium"),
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
            logger.exception("Story continuation failed: %s", exc)
            return Response(
                {"error": "Story continuation failed.", "detail": str(exc)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        # 3. Serialise and return
        response_serializer = StoryContinueResponseSerializer(result)
        return Response(response_serializer.data, status=status.HTTP_200_OK)
