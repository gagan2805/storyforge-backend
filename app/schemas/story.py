"""
Django application schemas — request/response models for the Stories API.

Uses Django REST Framework serializers for validation and documentation.
"""

from rest_framework import serializers

# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------

LENGTH_CHOICES = ["short", "medium", "long"]

AGE_GROUP_CHOICES = ["children", "teen", "young_adult", "adult"]


class StoryGenerateRequestSerializer(serializers.Serializer):
    """
    POST /api/stories/generate — request body schema.

    All fields except custom_prompt are required.

    age_group is derived automatically from the user's DOB (via JWT) and
    injected by the view — the client does NOT need to send it explicitly.
    It is included in the schema so it can be validated when present.
    """

    genre = serializers.CharField(
        max_length=100,
        help_text="Story genre, e.g. 'Fantasy', 'Sci-Fi', 'Horror'.",
    )
    character = serializers.CharField(
        max_length=100,
        help_text="Protagonist name, e.g. 'Alex'.",
    )
    setting = serializers.CharField(
        max_length=200,
        help_text="Story setting, e.g. 'Magical Forest'.",
    )
    tone = serializers.CharField(
        max_length=100,
        help_text="Narrative tone, e.g. 'Adventure', 'Dark', 'Romantic'.",
    )
    length = serializers.ChoiceField(
        choices=LENGTH_CHOICES,
        default="medium",
        help_text="'short' (~100 tokens), 'medium' (~250 tokens), 'long' (~500 tokens).",
    )
    custom_prompt = serializers.CharField(
        required=False,
        allow_blank=True,
        default="",
        help_text=(
            "Optional free-form prompt. If provided, overrides the structured "
            "prompt built from genre/character/setting/tone."
        ),
    )
    temperature = serializers.FloatField(
        required=False,
        default=0.85,
        min_value=0.1,
        max_value=2.0,
        help_text="Sampling temperature. Lower = more deterministic. Default: 0.85.",
    )
    top_k = serializers.IntegerField(
        required=False,
        default=50,
        min_value=0,
        max_value=500,
        help_text="Top-k filtering. 0 to disable. Default: 50.",
    )
    age_group = serializers.ChoiceField(
        choices=AGE_GROUP_CHOICES,
        required=False,
        default="adult",
        help_text=(
            "Content rating derived from the user's date of birth. "
            "Injected automatically by the backend from the JWT — "
            "clients do not need to set this. "
            "One of: 'children', 'teen', 'young_adult', 'adult'."
        ),
    )


class StoryContinueRequestSerializer(serializers.Serializer):
    """
    POST /api/stories/continue — request body schema.

    Extends the base generate request with story history so the model can
    produce a contextually coherent next chapter.
    """

    # ── Story metadata (same as generate) ────────────────────────────────────
    genre = serializers.CharField(max_length=100)
    character = serializers.CharField(max_length=100)
    setting = serializers.CharField(max_length=200)
    tone = serializers.CharField(max_length=100)
    length = serializers.ChoiceField(choices=LENGTH_CHOICES, default="medium")

    # ── Continuation-specific fields ──────────────────────────────────────────
    story_so_far = serializers.CharField(
        help_text=(
            "Full story text generated so far (all previous chapters joined). "
            "This is used as context so the new chapter continues the narrative."
        ),
    )
    chapter_number = serializers.IntegerField(
        min_value=2,
        help_text="The chapter number being generated (2, 3, 4 …).",
    )
    choice = serializers.CharField(
        max_length=500,
        help_text=(
            "The user's chosen direction for the next chapter, e.g. "
            "'Celebrate with the forest creatures under the moonlight'."
        ),
    )

    # ── Optional tuning ───────────────────────────────────────────────────────
    temperature = serializers.FloatField(
        required=False, default=0.85, min_value=0.1, max_value=2.0,
    )
    top_k = serializers.IntegerField(
        required=False, default=50, min_value=0, max_value=500,
    )


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------


class StoryGenerateResponseSerializer(serializers.Serializer):
    """
    POST /api/stories/generate — success response body schema.
    """

    title = serializers.CharField(help_text="Generated story title.")
    story = serializers.CharField(help_text="Generated story text.")


class StoryContinueResponseSerializer(serializers.Serializer):
    """
    POST /api/stories/continue — success response body schema.

    Returns only the NEW chapter text so the frontend can append it to the
    existing story display without duplicating earlier chapters.
    """

    chapter_number = serializers.IntegerField()
    chapter_title = serializers.CharField(help_text="Auto-generated title for this chapter.")
    chapter_text = serializers.CharField(help_text="New chapter text only.")
    # Convenience: the full story up to and including this new chapter
    story_so_far = serializers.CharField(
        help_text="Full accumulated story text (all chapters)."
    )
    # Two suggestion chips for the NEXT choice
    suggestions = serializers.ListField(
        child=serializers.CharField(),
        help_text="Two suggestion strings the frontend can display as chips.",
    )


class ErrorResponseSerializer(serializers.Serializer):
    """Generic error response wrapper."""

    error = serializers.CharField()
    detail = serializers.CharField(required=False)
