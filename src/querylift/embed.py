"""The two small models for retrieval: one turns a text into a vector, the other scores a pair of texts."""
from __future__ import annotations

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # never run extra code from the hub

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from .system import full_speed

EMBEDDER = "BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"  # MIT licence, 109M parameters
RERANKER = "BAAI/bge-reranker-base", "2cfc18c9415c912f9d8155881c133215df768a70"  # MIT licence, 278M parameters
# The authors of bge recommend this start for short queries that look for longer texts (step 3: questions that look
# for tables), not for two texts of the same kind (questions that look for questions).
QUERY_START = "Represent this sentence for searching relevant passages: "
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _load(cls, name: str, revision: str):
    full_speed()
    for local in (True, False):  # ask the internet only if the files are not here yet
        try:
            tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=local)
            model = cls.from_pretrained(name, revision=revision, dtype=torch.float32, use_safetensors=True, local_files_only=local)
            return tokenizer, model.to(DEVICE).eval()
        except OSError:
            if not local:
                raise


def _batches(lengths: list[int], size: int):
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])  # similar lengths together: less padding
    return (order[i:i + size] for i in range(0, len(order), size))


class Embedder:
    def __init__(self):
        self.tokenizer, self.model = _load(AutoModel, *EMBEDDER)

    @torch.inference_mode()
    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """One vector of length 1 per text, so that a dot product is the cosine similarity."""
        out = np.zeros((len(texts), self.model.config.hidden_size), np.float32)
        for batch in _batches([len(t) for t in texts], batch_size):
            inputs = self.tokenizer([texts[i] for i in batch], return_tensors="pt", padding=True, truncation=True, max_length=512)
            first = self.model(**inputs.to(DEVICE)).last_hidden_state[:, 0]  # bge puts the meaning into the first token
            out[batch] = torch.nn.functional.normalize(first, dim=-1).cpu().numpy()
        return out


class Reranker:
    def __init__(self):
        self.tokenizer, self.model = _load(AutoModelForSequenceClassification, *RERANKER)

    @torch.inference_mode()
    def scores(self, pairs: list[tuple[str, str]], batch_size: int = 128) -> np.ndarray:
        """Reads both texts of a pair together: slower than comparing vectors, but it sees how their words relate."""
        out = np.zeros(len(pairs), np.float32)
        for batch in _batches([len(a) + len(b) for a, b in pairs], batch_size):
            inputs = self.tokenizer([pairs[i] for i in batch], return_tensors="pt", padding=True, truncation=True, max_length=512)
            with torch.autocast(DEVICE, torch.float16, enabled=DEVICE == "cuda"):
                out[batch] = self.model(**inputs.to(DEVICE)).logits[:, 0].float().cpu().numpy()
        return out
