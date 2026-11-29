# StoryForge Backend

> A Django REST Framework backend for **StoryForge: A Lightweight SLM-Based Interactive Story Generation System**.

The backend exposes two endpoints that drive an interactive story generation interface:

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Server + model status check |
| `POST` | `/api/stories/generate` | Generate a story using the trained SLM |

---

## Architecture

```
storyforge-backend/
├── app/
│   ├── __init__.py          ← Django AppConfig (loads model at startup)
│   ├── main.py              ← URL routing
│   ├── config.py            ← Django settings
│   ├── wsgi.py
│   ├── api/
│   │   ├── health.py        ← GET /health
│   │   └── stories.py       ← POST /api/stories/generate
│   ├── schemas/
│   │   └── story.py         ← DRF serializers (request/response validation)
│   ├── services/
│   │   └── story_service.py ← Business logic layer
│   └── ml/
│       ├── config.py        ← GPTConfig + InferenceConfig (from notebook)
│       ├── model.py         ← GPT, CausalSelfAttention, Block, LayerNorm
│       ├── tokenizer.py     ← tiktoken gpt2 wrapper
│       └── inference.py     ← load_model() + generate_story()
├── checkpoints/             ← Place best_model_params.pt here
├── data/
├── notebooks/               ← Keep SLM_story.ipynb here for reference
├── tests/
│   ├── test_health.py
│   └── test_story.py
├── .env.example
├── requirements.txt
├── run.py                   ← Dev server entry point
└── README.md
```

### Model (extracted from SLM_story.ipynb)

| Parameter | Value |
|-----------|-------|
| Architecture | Decoder-only GPT (nanoGPT-style) |
| Layers (`n_layer`) | 6 |
| Attention heads (`n_head`) | 6 |
| Embedding dim (`n_embd`) | 384 |
| Context length (`block_size`) | 128 |
| Tokenizer | `tiktoken` — `gpt2` encoding (vocab = 50,257) |
| Checkpoint file | `best_model_params.pt` (PyTorch state dict) |

---

## Installation

### 1. Clone & enter the project

```bash
git clone <your-repo-url>
cd storyforge-backend
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate   # macOS / Linux
# venv\Scripts\activate    # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the environment

```bash
cp .env.example .env
# Edit .env and set CHECKPOINT_PATH, DEVICE, and model hyperparameters
```

Key variables in `.env`:

```ini
CHECKPOINT_PATH=checkpoints/best_model_params.pt   # path to your checkpoint
DEVICE=cpu                                          # or "cuda" / "mps"
MODEL_N_LAYER=6      # must match training config
MODEL_N_HEAD=6
MODEL_N_EMBD=384
MODEL_BLOCK_SIZE=128
```

---

## Placing the Model Checkpoint

The notebook saves the checkpoint with:

```python
best_model_params_path = "best_model_params.pt"
model.load_state_dict(torch.load(best_model_params_path, map_location=device))
```

Download your trained `best_model_params.pt` from Google Drive / Colab and copy it to:

```
checkpoints/best_model_params.pt
```

> **Note:** If the checkpoint is missing, the server will still start but will return `503` on story generation requests until the checkpoint is placed correctly.

---

## Running the Server

```bash
python run.py
```

The server starts at **http://127.0.0.1:8000**.

Alternatively:

```bash
python -m django runserver --settings=app.config
```

---

## Testing the Endpoints

### Health check

```bash
curl http://127.0.0.1:8000/health
```

**Response:**

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_architecture": "GPT (nanoGPT-style, 6L-6H-384E)",
  "tokenizer": "tiktoken gpt2",
  "vocab_size": 50257,
  "endpoints": ["GET  /health", "POST /api/stories/generate"]
}
```

### Story generation

```bash
curl -X POST http://127.0.0.1:8000/api/stories/generate \
  -H "Content-Type: application/json" \
  -d '{
    "genre": "Fantasy",
    "character": "Alex",
    "setting": "Magical Forest",
    "tone": "Adventure",
    "length": "medium"
  }'
```

**Response:**

```json
{
  "title": "Alex stepped into the forest",
  "story": "Alex stepped into the forest, eyes wide with wonder. Ancient trees..."
}
```

#### Full request schema

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `genre` | string | ✅ | e.g. `"Fantasy"`, `"Sci-Fi"`, `"Horror"` |
| `character` | string | ✅ | Protagonist name |
| `setting` | string | ✅ | Story location |
| `tone` | string | ✅ | e.g. `"Adventure"`, `"Dark"`, `"Romantic"` |
| `length` | string | ❌ | `"short"` / `"medium"` / `"long"` (default: `"medium"`) |
| `custom_prompt` | string | ❌ | Overrides the structured prompt entirely |
| `temperature` | float | ❌ | 0.1–2.0, default 0.85 |
| `top_k` | int | ❌ | 0 to disable, default 50 |

---

## Running Tests

```bash
python -m pytest tests/ -v
# or
python -m django test tests --settings=app.config
```

---

## What Was Extracted from the Notebook

| Item | Status |
|------|--------|
| **Model architecture** | ✅ Fully extracted — `LayerNorm`, `CausalSelfAttention`, `Block`, `GPT` |
| **Model configuration** | ✅ `n_layer=6, n_head=6, n_embd=384, dropout=0.1, bias=True` |
| **Tokenizer** | ✅ `tiktoken.get_encoding("gpt2")` with `encode_ordinary()` |
| **Generation function** | ✅ `model.generate(idx, max_new_tokens, temperature, top_k)` |
| **Checkpoint path/format** | ✅ `best_model_params.pt` — PyTorch state dict |
| **Checkpoint loading** | ✅ `model.load_state_dict(torch.load(..., map_location=device))` |
| **Dependencies** | ✅ `torch`, `tiktoken`, `math`, `dataclasses` |

### Unknowns / Left Configurable

| Item | Note |
|------|------|
| `block_size` | Defaulted to 128 (common notebook value). Set `MODEL_BLOCK_SIZE` in `.env` if different. |
| Exact training dataset | Not needed for inference |
| Training `dropout` | Set to 0.0 at inference (dropout disabled in eval mode) |
| Model parameter count | ~10M parameters at 6L-6H-384E configuration |

---

## Next Steps (Not Yet Implemented)

- [ ] PostgreSQL / database persistence for generated stories
- [ ] User authentication
- [ ] Docker + production deployment
- [ ] Background task queue (Celery) for long generation requests
- [ ] Streaming response support
- [ ] Next.js frontend integration
