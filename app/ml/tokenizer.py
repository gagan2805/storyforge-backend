"""
Tokenizer wrapper — extracted from SLM_story.ipynb.

The notebook uses:
    enc = tiktoken.get_encoding("gpt2")
    ids = enc.encode_ordinary(text)  # ignores special tokens

This module provides a thin wrapper around tiktoken for consistent use
across the backend without re-loading the encoding for every request.
"""

import tiktoken


class StoryTokenizer:
    """
    Thin wrapper around tiktoken's GPT-2 encoding.

    The notebook uses tiktoken's "gpt2" encoding exclusively:
        enc = tiktoken.get_encoding("gpt2")
        ids = enc.encode_ordinary(text)   # encode (no special tokens)
        text = enc.decode(ids)            # decode

    This class is a singleton-friendly wrapper — load it once and reuse.
    """

    def __init__(self) -> None:
        # Matches the notebook exactly: tiktoken.get_encoding("gpt2")
        self._enc = tiktoken.get_encoding("gpt2")

    @property
    def vocab_size(self) -> int:
        """GPT-2 encoding has 50,257 tokens."""
        return self._enc.n_vocab

    def encode(self, text: str) -> list[int]:
        """
        Encode text to token ids.
        Uses encode_ordinary (no special tokens) — same as the notebook's
        prepare.py data processing step.
        """
        return self._enc.encode_ordinary(text)

    def decode(self, ids: list[int]) -> str:
        """Decode token ids back to a string."""
        return self._enc.decode(ids)

    def encode_prompt(self, prompt: str) -> list[int]:
        """
        Encode a generation prompt.
        Returns the list of integer token ids for the prompt.
        """
        return self._enc.encode(prompt, allowed_special={"<|endoftext|>"})
