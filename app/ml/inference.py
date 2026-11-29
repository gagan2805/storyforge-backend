"""
Inference pipeline — ties together the GPT model, tokenizer, and checkpoint loading.

Extracted from SLM_story.ipynb.

Checkpoint loading from the notebook:
    best_model_params_path = "best_model_params.pt"
    model.load_state_dict(
        torch.load(best_model_params_path, map_location=torch.device(device))
    )

The model is loaded ONCE at startup (Django AppConfig.ready() → load_model()),
then reused for every request.  Never re-loads on each request.
"""

import logging
import os
from typing import Optional

import torch

from app.ml.config import GPTConfig, InferenceConfig
from app.ml.model import GPT
from app.ml.tokenizer import StoryTokenizer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Module-level singletons — set once by load_model(), used by generate_story()
# ---------------------------------------------------------------------------
_model: Optional[GPT] = None
_tokenizer: Optional[StoryTokenizer] = None
_device: str = "cpu"


def load_model() -> None:
    """
    Load the GPT model and tokenizer into module-level singletons.

    This must be called ONCE at startup (from Django's AppConfig.ready()).
    It does NOT train the model — it only loads a pre-trained checkpoint.

    Checkpoint format (from the notebook):
        torch.save(model.state_dict(), best_model_params_path)
        model.load_state_dict(torch.load(..., map_location=device))

    If the checkpoint file does not exist, the model is initialised with
    random weights so the server can still start (useful for development).
    """
    global _model, _tokenizer, _device

    inf_cfg = InferenceConfig()
    _device = inf_cfg.device

    # 1. Build tokenizer (fast, no I/O beyond the tiktoken data cache)
    logger.info("Loading tokenizer (tiktoken gpt2)…")
    _tokenizer = StoryTokenizer()

    # 2. Build model config
    #    vocab_size is taken from the tokenizer to ensure consistency.
    model_cfg = GPTConfig(
        vocab_size=_tokenizer.vocab_size,  # 50 257 for gpt2 tiktoken
    )

    # 3. Instantiate model
    logger.info(
        "Initialising GPT model: n_layer=%d, n_head=%d, n_embd=%d, vocab_size=%d",
        model_cfg.n_layer,
        model_cfg.n_head,
        model_cfg.n_embd,
        model_cfg.vocab_size,
    )
    _model = GPT(model_cfg)

    # 4. Load checkpoint if it exists
    checkpoint_path = inf_cfg.checkpoint_path
    if os.path.isfile(checkpoint_path):
        logger.info("Loading checkpoint from '%s'…", checkpoint_path)
        # Matches the notebook exactly:
        #   model.load_state_dict(torch.load(path, map_location=torch.device(device)))
        state_dict = torch.load(
            checkpoint_path,
            map_location=torch.device(_device),
            weights_only=True,   # safer; avoids arbitrary code execution
        )
        # Handle checkpoints saved with/without a "model" key wrapper
        if "model" in state_dict:
            state_dict = state_dict["model"]
        _model.load_state_dict(state_dict)
        logger.info("Checkpoint loaded successfully.")
    else:
        logger.warning(
            "Checkpoint not found at '%s'. "
            "Model has random weights — output will be meaningless until you "
            "place your trained 'best_model_params.pt' in the checkpoints/ folder.",
            checkpoint_path,
        )

    # 5. Set to evaluation mode (disables dropout)
    _model = _model.to(_device)
    _model.eval()
    logger.info("Model ready on device '%s'.", _device)


def get_model() -> GPT:
    """Return the loaded model, lazily loading it if needed."""
    global _model
    if _model is None:
        load_model()
    if _model is None:
        raise RuntimeError(
            "Model is not loaded. Ensure load_model() was called at startup."
        )
    return _model


def get_tokenizer() -> StoryTokenizer:
    """Return the loaded tokenizer, lazily loading it if needed."""
    global _tokenizer
    if _tokenizer is None:
        load_model()
    if _tokenizer is None:
        raise RuntimeError(
            "Tokenizer is not loaded. Ensure load_model() was called at startup."
        )
    return _tokenizer


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

LENGTH_TOKEN_MAP: dict[str, int] = {
    # 1 token ≈ 0.75 words, so multiply target word count by ~1.33
    # to give the model enough room to finish a sentence naturally.
    "short":  150,   # ~100 words target
    "medium": 400,   # ~300 words target
    "long":   700,   # ~500 words target
}


def build_prompt(
    genre: str,
    character: str,
    setting: str,
    tone: str,
    custom_prompt: Optional[str] = None,
    story_so_far: Optional[str] = None,
    choice: Optional[str] = None,
    chapter_number: Optional[int] = None,
) -> str:
    """
    Construct a structured generation prompt from story parameters.

    For the first chapter:
        If the user supplies a custom_prompt, it is used verbatim (after
        stripping).  Otherwise a template prompt is built from the structured
        story parameters.

    For continuation chapters (story_so_far + choice provided):
        The full accumulated story text is prepended so the SLM has narrative
        context, followed by the user's chosen direction and a chapter lead-in.
        This is the key change that makes each chapter coherent with the last.
    """
    # ── Continuation chapter ─────────────────────────────────────────────────
    if story_so_far and choice:
        chapter_num = chapter_number or 2
        # Trim story_so_far to last 800 chars to stay within block_size budget
        # while still giving the model meaningful context.
        context_window = story_so_far[-800:].strip()
        return (
            f"{context_window}\n\n"
            f"[Chapter {chapter_num}: The story continues with — {choice}]\n\n"
            f"Continuing the {tone.lower()} {genre.lower()} adventure,"
        )

    # ── Free-form override ───────────────────────────────────────────────────
    if custom_prompt and custom_prompt.strip():
        return custom_prompt.strip()

    # ── Default structured first-chapter prompt ──────────────────────────────
    return (
        f"Write a {tone.lower()} {genre.lower()} story.\n"
        f"The main character is {character}.\n"
        f"The setting is {setting}.\n\n"
        f"Once upon a time,"
    )


def infer_title(story_text: str, genre: str, character: str) -> str:
    """
    Derive a simple title from the generated story.

    The notebook does not include a separate title-generation step, so we
    produce a heuristic title here.  A future improvement could pass the
    story back through the model for a dedicated title-generation prompt.
    """
    # Grab the first sentence up to the first period / newline as a candidate
    first_line = story_text.split("\n")[0].strip()
    first_sentence = first_line.split(".")[0].strip()

    # If the first sentence is usable (not too short/long), use it
    if 10 <= len(first_sentence) <= 80:
        return first_sentence

    # Fallback: construct a title from the story parameters
    return f"{character}'s {genre} Adventure"


def _trim_to_last_sentence(text: str) -> str:
    """
    Trim generated text to the last complete sentence.

    The SLM has no EOS token and is stopped hard at max_new_tokens, so the
    raw output always ends mid-sentence.  We find the last occurrence of a
    sentence-ending punctuation mark (. ! ?) and return everything up to and
    including it, giving the appearance of a completed story.

    If no sentence-ending punctuation is found (extremely short output), the
    text is returned unchanged so the caller still gets something.
    """
    # Find the last . ! or ? in the text
    last_end = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
    if last_end == -1:
        return text   # no sentence boundary found — return as-is
    return text[: last_end + 1].strip()


def generate_story(
    genre: str,
    character: str,
    setting: str,
    tone: str,
    length: str = "medium",
    custom_prompt: Optional[str] = None,
    temperature: float = 0.85,
    top_k: int = 50,
    story_so_far: Optional[str] = None,
    choice: Optional[str] = None,
    chapter_number: Optional[int] = None,
) -> dict[str, str]:
    """
    End-to-end story generation pipeline.

    Args:
        genre:          Story genre (e.g. "Fantasy").
        character:      Protagonist name (e.g. "Alex").
        setting:        Story setting (e.g. "Magical Forest").
        tone:           Narrative tone (e.g. "Adventure").
        length:         "short" | "medium" | "long".
        custom_prompt:  If provided, replaces the structured prompt entirely.
        temperature:    Sampling temperature (lower = more deterministic).
        top_k:          Top-k filtering (None to disable).
        story_so_far:   Accumulated story text from previous chapters (continuation).
        choice:         User's chosen direction for the next chapter.
        chapter_number: Chapter number being generated (2, 3, 4 …).

    Returns:
        {"title": str, "story": str}
    """
    model = get_model()
    tokenizer = get_tokenizer()

    # Build the input prompt — continuation-aware
    prompt = build_prompt(
        genre, character, setting, tone,
        custom_prompt=custom_prompt,
        story_so_far=story_so_far,
        choice=choice,
        chapter_number=chapter_number,
    )
    max_new_tokens = LENGTH_TOKEN_MAP.get(length.lower(), 250)

    # Tokenise the prompt
    prompt_ids = tokenizer.encode_prompt(prompt)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=_device)

    # Clamp context to block_size (safety guard)
    block_size = model.config.block_size
    if idx.size(1) >= block_size:
        idx = idx[:, -(block_size - 1):]

    # Generate tokens — matches the notebook's generation cell exactly:
    #   model.generate(idx, max_new_tokens, temperature=..., top_k=...)
    with torch.no_grad():
        output_ids = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k if top_k > 0 else None,
        )

    # Decode the generated tokens (including the prompt)
    generated_ids = output_ids[0].tolist()
    full_text = tokenizer.decode(generated_ids)

    # Strip the prompt from the output to get only the new content
    prompt_text = tokenizer.decode(prompt_ids)
    story_text = full_text[len(prompt_text):].strip()

    # If the story is empty (edge case), return the full output
    if not story_text:
        story_text = full_text.strip()

    # The SLM has no EOS token, so it always stops mid-sentence at the token
    # limit.  Trim to the last complete sentence so the story feels finished.
    story_text = _trim_to_last_sentence(story_text)

    title = infer_title(story_text, genre, character)

    return {"title": title, "story": story_text}
