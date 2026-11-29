"""
StoryForge SLM — Training Script
=================================

Trains the nanoGPT-style decoder-only transformer on children's story text.

Usage
-----
    # 1. Put your story text file(s) in  data/raw/
    #    (one story per file, or all stories in one big .txt — either works)

    # 2. Run from the project root:
    python train.py

    # With overrides:
    python train.py \
        --data_path   data/raw/stories.txt \
        --out_dir      checkpoints \
        --block_size   256   \
        --n_layer      8     \
        --n_head       8     \
        --n_embd       512   \
        --batch_size   32    \
        --max_iters    5000  \
        --lr           3e-4  \
        --device       cuda

Outputs
-------
    checkpoints/best_model_params.pt   ← best val-loss checkpoint (used by the server)
    checkpoints/last_model_params.pt   ← latest checkpoint (for resuming)

Requirements
------------
    pip install torch tiktoken numpy tqdm
"""

import argparse
import glob
import math
import os
import time
from pathlib import Path

import numpy as np
import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F
from tqdm import tqdm


# ---------------------------------------------------------------------------
# 1.  Model  (self-contained copy so this script needs no Django imports)
# ---------------------------------------------------------------------------

from dataclasses import dataclass


@dataclass
class GPTConfig:
    block_size: int   = 256      # context window (tokens)
    vocab_size: int   = 50257    # GPT-2 tiktoken vocab
    n_layer:    int   = 8        # transformer layers  (was 6 → improved)
    n_head:     int   = 8        # attention heads     (was 6 → improved)
    n_embd:     int   = 512      # embedding dim       (was 384 → improved)
    dropout:    float = 0.1
    bias:       bool  = True


class LayerNorm(nn.Module):
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias   = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn       = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj       = nn.Linear(config.n_embd, config.n_embd,     bias=config.bias)
        self.attn_dropout  = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head  = config.n_head
        self.n_embd  = config.n_embd
        self.dropout = config.dropout
        self.flash = hasattr(torch.nn.functional, "scaled_dot_product_attention")
        if not self.flash:
            self.register_buffer(
                "bias",
                torch.tril(torch.ones(config.block_size, config.block_size))
                    .view(1, 1, config.block_size, config.block_size),
            )

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        if self.flash:
            y = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y   = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1  = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln2  = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp  = nn.ModuleDict(dict(
            c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias),
            c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias),
            act     = nn.GELU(),
            dropout = nn.Dropout(config.dropout),
        ))
        m = self.mlp
        self.mlpf = lambda x: m.dropout(m.c_proj(m.act(m.c_fc(x))))  # noqa

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlpf(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte  = nn.Embedding(config.vocab_size, config.n_embd),
            wpe  = nn.Embedding(config.block_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h    = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight   # weight tying

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

        total = sum(p.numel() for p in self.parameters())
        print(f"Model parameters: {total / 1e6:.2f}M")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        assert T <= self.config.block_size
        pos     = torch.arange(0, T, dtype=torch.long, device=idx.device)
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x      = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
        return logits, loss

    def configure_optimizers(self, lr, weight_decay, device):
        """AdamW with decay only on weight matrices, not biases/norms."""
        decay   = [p for n, p in self.named_parameters() if p.dim() >= 2]
        nodecay = [p for n, p in self.named_parameters() if p.dim() < 2]
        groups  = [
            {"params": decay,   "weight_decay": weight_decay},
            {"params": nodecay, "weight_decay": 0.0},
        ]
        optimizer = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)
        return optimizer

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            probs    = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


# ---------------------------------------------------------------------------
# 2.  Dataset helpers
# ---------------------------------------------------------------------------

def load_and_tokenize(data_path, enc):
    """Load all .txt files under data_path (or a single file) and tokenize."""
    path = Path(data_path)
    if path.is_dir():
        files = sorted(glob.glob(str(path / "**" / "*.txt"), recursive=True))
        if not files:
            raise FileNotFoundError(
                f"No .txt files found under '{data_path}'.\n"
                f"Create data/raw/ and drop your story .txt files there."
            )
        print(f"Found {len(files)} text file(s) under {data_path}")
        text = ""
        for f in files:
            text += Path(f).read_text(encoding="utf-8", errors="replace")
            text += "\n\n"
    else:
        if not path.exists():
            raise FileNotFoundError(
                f"Data file not found: {data_path}\n"
                f"Tip: place your stories.txt in data/raw/ and re-run."
            )
        text = path.read_text(encoding="utf-8", errors="replace")

    print(f"Total characters: {len(text):,}")
    ids = enc.encode_ordinary(text)
    print(f"Total tokens:     {len(ids):,}")
    return np.array(ids, dtype=np.uint16)


def make_splits(tokens, val_fraction=0.05):
    n_val  = max(1, int(len(tokens) * val_fraction))
    train  = tokens[:-n_val]
    val    = tokens[-n_val:]
    print(f"Train: {len(train):,} tokens | Val: {len(val):,} tokens")
    return train, val


def get_batch(split_data, block_size, batch_size, device):
    data = torch.from_numpy(split_data.astype(np.int64))
    ix   = torch.randint(len(data) - block_size, (batch_size,))
    x    = torch.stack([data[i     : i + block_size    ] for i in ix])
    y    = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


# ---------------------------------------------------------------------------
# 3.  Cosine LR schedule with linear warmup
# ---------------------------------------------------------------------------

def get_lr(it, warmup_iters, lr_decay_iters, max_lr, min_lr):
    if it < warmup_iters:
        return max_lr * it / warmup_iters
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff       = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


# ---------------------------------------------------------------------------
# 4.  Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def estimate_loss(model, train_data, val_data, block_size, batch_size,
                  eval_iters, device):
    model.eval()
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y      = get_batch(data, block_size, batch_size, device)
            _, loss   = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# ---------------------------------------------------------------------------
# 5.  Sample generation (smoke-test quality during training)
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_story(model, enc, device, prompt="Once upon a time,",
                 max_new_tokens=200, temperature=0.8, top_k=50):
    model.eval()
    ids  = enc.encode_ordinary(prompt)
    idx  = torch.tensor([ids], dtype=torch.long, device=device)
    out  = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k)
    text = enc.decode(out[0].tolist())
    model.train()
    return text


# ---------------------------------------------------------------------------
# 6.  Training loop
# ---------------------------------------------------------------------------

def train(args):
    # Device
    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    print(f"Device: {device}")

    if "cuda" in device:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32       = True

    enc = tiktoken.get_encoding("gpt2")

    # ── Data ─────────────────────────────────────────────────────────────────
    print("\n── Loading data ─────────────────────────────────────────────────")
    tokens               = load_and_tokenize(args.data_path, enc)
    train_data, val_data = make_splits(tokens)

    # ── Model ────────────────────────────────────────────────────────────────
    print("\n── Building model ───────────────────────────────────────────────")
    config = GPTConfig(
        block_size = args.block_size,
        vocab_size = enc.n_vocab,
        n_layer    = args.n_layer,
        n_head     = args.n_head,
        n_embd     = args.n_embd,
        dropout    = args.dropout,
    )
    model = GPT(config).to(device)

    if args.resume and os.path.isfile(args.resume):
        print(f"Resuming from: {args.resume}")
        state = torch.load(args.resume, map_location=device, weights_only=True)
        if "model" in state:
            state = state["model"]
        model.load_state_dict(state)

    # ── Optimiser ────────────────────────────────────────────────────────────
    optimizer = model.configure_optimizers(
        lr=args.lr, weight_decay=args.weight_decay, device=device
    )

    # ── Mixed-precision scaler (CUDA only) ───────────────────────────────────
    use_amp = "cuda" in device
    scaler  = torch.cuda.GradScaler(enabled=use_amp)

    # ── Output ───────────────────────────────────────────────────────────────
    os.makedirs(args.out_dir, exist_ok=True)
    best_ckpt = os.path.join(args.out_dir, "best_model_params.pt")
    last_ckpt = os.path.join(args.out_dir, "last_model_params.pt")

    best_val_loss = float("inf")
    t0 = time.time()
    min_lr = args.lr / 10.0

    print(f"\n── Training for {args.max_iters} iterations ──────────────────────────────")
    print(f"   batch_size={args.batch_size}  grad_accum={args.grad_accum_steps}  "
          f"effective_batch={args.batch_size * args.grad_accum_steps}")
    print(f"   block_size={args.block_size}  n_layer={args.n_layer}  "
          f"n_head={args.n_head}  n_embd={args.n_embd}\n")

    pbar = tqdm(range(1, args.max_iters + 1), desc="Training", unit="iter")

    for iteration in pbar:
        # LR schedule
        lr = get_lr(iteration, args.warmup_iters, args.max_iters, args.lr, min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Gradient accumulation
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for _ in range(args.grad_accum_steps):
            x, y = get_batch(train_data, args.block_size, args.batch_size, device)
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    _, loss = model(x, y)
                    loss    = loss / args.grad_accum_steps
                scaler.scale(loss).backward()
            else:
                _, loss = model(x, y)
                loss    = loss / args.grad_accum_steps
                loss.backward()
            running_loss += loss.item()

        # Gradient clipping
        if use_amp:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        if use_amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        pbar.set_postfix(loss=f"{running_loss:.4f}", lr=f"{lr:.2e}")

        # Periodic evaluation
        if iteration % args.eval_interval == 0 or iteration == args.max_iters:
            losses  = estimate_loss(
                model, train_data, val_data,
                args.block_size, args.batch_size, args.eval_iters, device,
            )
            elapsed = time.time() - t0
            print(
                f"\n[{iteration:>5}/{args.max_iters}]  "
                f"train={losses['train']:.4f}  val={losses['val']:.4f}  "
                f"lr={lr:.2e}  elapsed={elapsed:.1f}s"
            )
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                torch.save(model.state_dict(), best_ckpt)
                print(f"  ✓ Best val loss {best_val_loss:.4f}  →  {best_ckpt}")
            torch.save(model.state_dict(), last_ckpt)

        # Periodic sample
        if iteration % args.sample_interval == 0:
            print("\n── Story sample ─────────────────────────────────────────────────")
            story = sample_story(model, enc, device,
                                 prompt="Once upon a time, there was a brave little",
                                 max_new_tokens=150, temperature=0.8, top_k=50)
            print(story[:600])
            print("─" * 68 + "\n")

    print(f"\n✅  Done!  Best val loss: {best_val_loss:.4f}")
    print(f"    Best checkpoint  →  {best_ckpt}")
    print(f"    Last checkpoint  →  {last_ckpt}")
    print(f"\n⚙️  Update your .env or config.py if you changed block_size / n_layer / n_head / n_embd.")


# ---------------------------------------------------------------------------
# 7.  CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train the StoryForge SLM")

    # Data
    p.add_argument("--data_path",        default="data/raw",
                   help="Path to a .txt file OR a directory of .txt files")
    p.add_argument("--out_dir",          default="checkpoints")

    # Architecture (improved vs. original notebook)
    p.add_argument("--block_size",       type=int,   default=256)
    p.add_argument("--n_layer",          type=int,   default=8)
    p.add_argument("--n_head",           type=int,   default=8)
    p.add_argument("--n_embd",           type=int,   default=512)
    p.add_argument("--dropout",          type=float, default=0.1)

    # Training
    p.add_argument("--batch_size",       type=int,   default=32)
    p.add_argument("--grad_accum_steps", type=int,   default=4,
                   help="Gradient accumulation steps (effective_batch = batch × this)")
    p.add_argument("--max_iters",        type=int,   default=5000)
    p.add_argument("--lr",               type=float, default=3e-4)
    p.add_argument("--weight_decay",     type=float, default=0.1)
    p.add_argument("--grad_clip",        type=float, default=1.0)
    p.add_argument("--warmup_iters",     type=int,   default=200)

    # Eval / sampling
    p.add_argument("--eval_interval",   type=int,   default=250)
    p.add_argument("--eval_iters",      type=int,   default=50)
    p.add_argument("--sample_interval", type=int,   default=500)

    # Device + resume
    p.add_argument("--device",  default="auto",
                   help="auto | cpu | cuda | mps")
    p.add_argument("--resume",  default="",
                   help="Checkpoint path to resume from (optional)")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
