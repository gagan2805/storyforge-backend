"""
Health check API endpoint.

GET /health
Returns 200 with model status information.
"""

import logging

from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from app.ml import inference

logger = logging.getLogger(__name__)


class HealthView(APIView):
    """
    GET /health

    Returns server and model health status.
    Does not require authentication.
    """

    authentication_classes = []
    permission_classes = []

    def get(self, request: Request) -> Response:
        """Return 200 with model status, or 503 if the model is not ready."""
        try:
            model = inference.get_model()
            tokenizer = inference.get_tokenizer()
            model_loaded = model is not None
            vocab_size = tokenizer.vocab_size if tokenizer else None
        except RuntimeError:
            model_loaded = False
            vocab_size = None

        status_code = 200 if model_loaded else 503

        return Response(
            {
                "status": "ok" if model_loaded else "degraded",
                "model_loaded": model_loaded,
                "model_architecture": "GPT (nanoGPT-style, 6L-6H-384E)",
                "tokenizer": "tiktoken gpt2",
                "vocab_size": vocab_size,
                "endpoints": [
                    "GET  /health",
                    "POST /api/stories/generate",
                ],
            },
            status=status_code,
        )
