"""
Model configuration for the StoryForge SLM.

Extracted from SLM_story.ipynb (Google Colab notebook).
The architecture is a decoder-only transformer (nanoGPT-style), trained from scratch.

Known values from the notebook:
  - n_layer  = 6
  - n_head   = 6
  - n_embd   = 384
  - dropout  = 0.1
  - bias     = True
  - block_size: set during training — left configurable (default 128 matches notebook context)
  - vocab_size: GPT-2 tiktoken encoding has 50,257 tokens (set as default)

If your training used different hyperparameters, override via .env / environment variables
or pass them directly when constructing GPTConfig.
"""

from dataclasses import dataclass, field
import os


@dataclass
class GPTConfig:
    """
    Configuration class for the GPT model.
    Mirrors the GPTConfig @dataclass from the notebook cell exactly.
    All field types and defaults are preserved from the original code.
    """
    block_size: int = int(os.getenv("MODEL_BLOCK_SIZE", 128))
    vocab_size: int = int(os.getenv("MODEL_VOCAB_SIZE", 50257))  # GPT-2 tiktoken vocab
    n_layer: int = int(os.getenv("MODEL_N_LAYER", 6))
    n_head: int = int(os.getenv("MODEL_N_HEAD", 6))
    n_embd: int = int(os.getenv("MODEL_N_EMBD", 384))
    dropout: float = float(os.getenv("MODEL_DROPOUT", 0.0))   # 0.0 at inference
    bias: bool = True


# ---------------------------------------------------------------------------
# Inference configuration (not part of the model, but used at runtime)
# ---------------------------------------------------------------------------
class InferenceConfig:
    """
    Runtime inference settings, loaded from environment variables.
    All of these can be overridden via .env.
    """
    checkpoint_path: str = os.getenv("CHECKPOINT_PATH", "checkpoints/best_model_params.pt")
    device: str = os.getenv("DEVICE", "cpu")
    default_max_new_tokens: int = int(os.getenv("DEFAULT_MAX_NEW_TOKENS", 300))
    default_temperature: float = float(os.getenv("DEFAULT_TEMPERATURE", 0.85))
    default_top_k: int = int(os.getenv("DEFAULT_TOP_K", 50))
