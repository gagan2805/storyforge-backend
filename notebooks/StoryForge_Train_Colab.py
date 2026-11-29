# ============================================================
#  StoryForge SLM — Google Colab Training Notebook
#  Copy each cell block into a Colab cell and run in order.
# ============================================================

# ────────────────────────────────────────────────────────────
# CELL 1 — Install dependencies
# ────────────────────────────────────────────────────────────
# !pip install -q datasets tiktoken tqdm

# ────────────────────────────────────────────────────────────
# CELL 2 — Check GPU
# ────────────────────────────────────────────────────────────
# import torch
# print("GPU available:", torch.cuda.is_available())
# if torch.cuda.is_available():
#     print("GPU name:", torch.cuda.get_device_name(0))
#     print("VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB")

# ────────────────────────────────────────────────────────────
# CELL 3 — Download TinyStories from HuggingFace
# ────────────────────────────────────────────────────────────
# from datasets import load_dataset
# import os
#
# print("Downloading TinyStories dataset from HuggingFace...")
# ds = load_dataset("roneneldan/TinyStories", split="train")
# print(f"Loaded {len(ds):,} stories")
#
# # Concatenate all stories into one big text file
# os.makedirs("data", exist_ok=True)
# with open("data/tinystories.txt", "w", encoding="utf-8") as f:
#     for item in ds:
#         f.write(item["text"].strip())
#         f.write("\n\n")   # story separator
#
# size_mb = os.path.getsize("data/tinystories.txt") / 1e6
# print(f"Saved data/tinystories.txt  ({size_mb:.1f} MB)")

