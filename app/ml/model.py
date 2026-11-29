"""
GPT Model — extracted and adapted from SLM_story.ipynb (Google Colab notebook).

Original source:  https://github.com/karpathy/nanoGPT  (MIT licence)
The notebook author trained this architecture on a custom story dataset.

Classes preserved exactly as they appear in the notebook:
  - LayerNorm
  - CausalSelfAttention
  - Block
  - GPT  (forward + generate)

Only changes made for production use:
  - Added module-level docstrings / comments
  - Removed training-only methods (configure_optimizers, estimate_mfu, etc.)
    — those are irrelevant for inference
  - Added type hints for clarity
"""

import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

from app.ml.config import GPTConfig


# ---------------------------------------------------------------------------
# LayerNorm with optional bias (from the notebook)
# ---------------------------------------------------------------------------

class LayerNorm(nn.Module):
    """
    LayerNorm with an optional bias term.
    PyTorch's built-in LayerNorm always uses bias; this version makes it optional.
    Extracted verbatim from the notebook.
    """

    def __init__(self, ndim: int, bias: bool) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


# ---------------------------------------------------------------------------
# Causal Self-Attention (from the notebook)
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """
    Multi-head causal (masked) self-attention.
    Uses Flash Attention when available (PyTorch >= 2.0).
    Extracted verbatim from the notebook.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        assert config.n_embd % config.n_head == 0

        # Key, Query, Value projections for all heads in a single batched operation
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # Regularisation
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

        # Flash Attention: available in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, "scaled_dot_product_attention")
        if not self.flash:
            # Causal mask to ensure attention is only to the left
            self.register_buffer(
                "bias",
                torch.tril(torch.ones(config.block_size, config.block_size)).view(
                    1, 1, config.block_size, config.block_size
                ),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()  # batch, sequence length, embedding dimensionality (n_embd)

        # Compute Q, K, V for all heads in batch, then split into heads
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)

        if self.flash:
            # Efficient attention via Flash Attention CUDA kernels
            y = torch.nn.functional.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            # Manual implementation with causal mask
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v  # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)

        y = y.transpose(1, 2).contiguous().view(B, T, C)  # re-assemble heads
        y = self.resid_dropout(self.c_proj(y))
        return y


# ---------------------------------------------------------------------------
# Transformer Block (from the notebook)
# ---------------------------------------------------------------------------

class Block(nn.Module):
    """
    A single Transformer decoder block: LayerNorm → Attention → LayerNorm → MLP.
    Extracted verbatim from the notebook.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = nn.ModuleDict(
            dict(
                c_fc=nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias),
                c_proj=nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias),
                act=nn.GELU(),
                dropout=nn.Dropout(config.dropout),
            )
        )
        # Shorthand for the MLP forward pass
        m = self.mlp
        self.mlpf = lambda x: m.dropout(m.c_proj(m.act(m.c_fc(x))))  # noqa: E731

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlpf(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# GPT Model (from the notebook)
# ---------------------------------------------------------------------------

class GPT(nn.Module):
    """
    Decoder-only GPT language model.

    Architecture (all from the notebook):
      - Token embedding (wte)
      - Position embedding (wpe)
      - Dropout
      - N transformer blocks (h)
      - Final LayerNorm (ln_f)
      - Language model head (lm_head) — weight-tied with wte

    Only the inference-relevant methods are kept here:
      - __init__, _init_weights, forward, generate
    Training utilities (configure_optimizers, estimate_mfu, crop_block_size)
    are intentionally omitted to keep the inference module clean.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Weight tying (token embedding ↔ lm_head) — same as in the notebook
        self.transformer.wte.weight = self.lm_head.weight

        # Initialise weights
        self.apply(self._init_weights)
        # Special scaled init for residual projections (from the notebook)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        """Weight initialisation — identical to the notebook."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Forward pass.

        Args:
            idx:     Token indices of shape (B, T).
            targets: Optional target indices for computing cross-entropy loss.

        Returns:
            (logits, loss) — loss is None when targets is not provided.
        """
        device = idx.device
        B, T = idx.size()
        assert T <= self.config.block_size, (
            f"Cannot forward sequence of length {T}, "
            f"block_size is {self.config.block_size}"
        )

        pos = torch.arange(0, T, dtype=torch.long, device=device)  # shape (T,)

        # Forward through the transformer
        tok_emb = self.transformer.wte(idx)   # (B, T, n_embd)
        pos_emb = self.transformer.wpe(pos)   # (T, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # Compute cross-entropy loss (training path)
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        else:
            # Inference path: only compute logits for the last position
            logits = self.lm_head(x[:, [-1], :])
            loss = None

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """
        Generate tokens given a conditioning sequence.
        Extracted verbatim from the notebook cell.

        Args:
            idx:            Tensor of shape (B, T) — conditioning token ids.
            max_new_tokens: Number of new tokens to generate.
            temperature:    Softmax temperature (>1 = more random, <1 = more focused).
            top_k:          If set, restrict sampling to top-k most likely tokens.

        Returns:
            Tensor of shape (B, T + max_new_tokens) with generated tokens appended.
        """
        for _ in range(max_new_tokens):
            # Crop the context to block_size if it's too long
            idx_cond = (
                idx if idx.size(1) <= self.config.block_size
                else idx[:, -self.config.block_size:]
            )
            # Forward to get logits for the next token
            logits, _ = self(idx_cond)
            # Pluck logits for the last position and apply temperature
            logits = logits[:, -1, :] / temperature
            # Optional top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            # Convert to probabilities and sample
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            # Append sampled token to the running sequence
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
