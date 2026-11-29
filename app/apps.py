"""
Django AppConfig for StoryForge.

Loads the SLM model ONCE when Django starts — not on every request.
"""

import logging
from django.apps import AppConfig

logger = logging.getLogger(__name__)


class StoryForgeConfig(AppConfig):
    name = "app"
    verbose_name = "StoryForge"
    default_auto_field = "django.db.models.BigAutoField"

    def ready(self) -> None:
        """
        Called once when Django boots.
        Loads the GPT model and tokenizer into memory.
        Skips loading during management commands that don't need the model.
        """
        import sys

        skip_commands = {"migrate", "makemigrations", "collectstatic", "shell", "test"}
        if any(cmd in sys.argv for cmd in skip_commands):
            logger.info("Skipping model load for management command.")
            return

        from app.ml.inference import load_model
        try:
            load_model()
            logger.info("StoryForge model loaded successfully via AppConfig.ready()")
        except Exception as exc:  # pylint: disable=broad-except
            logger.error("Failed to load model at startup: %s", exc)
            logger.error(
                "The server will start, but story generation will return 503 "
                "until the model is available."
            )
