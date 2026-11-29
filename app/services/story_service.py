"""
Story service — thin business-logic layer between the API views and ML inference.

Keeps the API views clean by delegating to inference.generate_story() and
handling any domain-level errors.

Generation pipeline:
  1. SLM (custom GPT checkpoint) produces a raw story draft.
  2. Gemini post-processes the draft: fixes grammar/inconsistencies, improves
     readability, and organises content into well-structured paragraphs.
  3. The refined story is returned to the caller (API view → frontend).

If Gemini is unavailable (missing API key, network error, etc.) the service
falls back gracefully and returns the raw SLM output instead.
"""

import logging
from typing import Optional

from app.ml import inference
from app.services import gemini_refiner

logger = logging.getLogger(__name__)


def generate_story(
    genre: str,
    character: str,
    setting: str,
    tone: str,
    length: str = "medium",
    custom_prompt: Optional[str] = None,
    temperature: float = 0.85,
    top_k: int = 50,
    age_group: str = "adult",
) -> dict[str, str]:
    """
    Generate a story using the SLM inference pipeline, then refine it with Gemini.

    Args:
        genre:         Story genre.
        character:     Protagonist name.
        setting:       Story setting.
        tone:          Narrative tone.
        length:        Output length ("short" | "medium" | "long").
        custom_prompt: Optional free-form prompt override.
        temperature:   Sampling temperature.
        top_k:         Top-k sampling cutoff.
        age_group:     Content rating derived from the user's DOB.
                       One of: "children" | "teen" | "young_adult" | "adult".

    Returns:
        {"title": str, "story": str}
        where "story" is the Gemini-refined version of the SLM output
        (or the raw SLM output if Gemini is unavailable).

    Raises:
        RuntimeError: If the SLM model is not loaded.
        ValueError:   If generation parameters are invalid.
    """
    logger.info(
        "Generating story: genre=%s, character=%s, setting=%s, tone=%s, length=%s, age_group=%s",
        genre, character, setting, tone, length, age_group,
    )

    # ── Step 1: SLM generation ────────────────────────────────────────────────
    result = inference.generate_story(
        genre=genre,
        character=character,
        setting=setting,
        tone=tone,
        length=length,
        custom_prompt=custom_prompt if custom_prompt else None,
        temperature=temperature,
        top_k=top_k,
    )

    raw_story: str = result.get("story", "")
    logger.info(
        "SLM generation complete: title='%s', story_length=%d chars",
        result.get("title", ""),
        len(raw_story),
    )

    # ── Step 2: Gemini post-processing refinement ─────────────────────────────
    logger.info("Sending SLM output to Gemini for refinement…")
    refined_story: str = gemini_refiner.refine_story(
        raw_story=raw_story,
        genre=genre,
        character=character,
        tone=tone,
        age_group=age_group,
    )

    result["story"] = refined_story
    logger.info(
        "Pipeline complete: title='%s', final_story_length=%d chars",
        result.get("title", ""),
        len(refined_story),
    )
    return result
