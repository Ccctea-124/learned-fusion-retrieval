"""Frozen sentence encoder, with a cache for the document vectors.

The encoder is never fine-tuned. That is the point of the comparison: BM25 and a
fixed encoder, then a learned layer on top of both.

Weights are loaded from a local directory because the runtime downloader in this
environment fails partway through the first shard. See scripts/download_model.py.
"""
import time

import numpy as np

import config


class Encoder:
    def __init__(self, model_dir=None, max_len=config.MAX_LEN, batch=config.BATCH):
        import os

        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.dir = str(model_dir or config.MODEL_DIR)
        self.max_len = max_len
        self.batch = batch
        self.tokenizer = AutoTokenizer.from_pretrained(self.dir)
        self.model = AutoModel.from_pretrained(self.dir).eval()
        self.dim = int(self.model.config.hidden_size)

    def encode(self, texts, batch=None):
        """Mean-pooled, L2-normalised vectors.

        Mean pooling over the attention mask, which is what the sentence-transformers
        card for this checkpoint describes. Anything else changes the numbers.
        """
        batch = batch or self.batch
        torch = self.torch
        chunks = []
        with torch.no_grad():
            for start in range(0, len(texts), batch):
                window = texts[start : start + batch]
                encoded = self.tokenizer(
                    window,
                    padding=True,
                    truncation=True,
                    max_length=self.max_len,
                    return_tensors="pt",
                )
                hidden = self.model(**encoded).last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                chunks.append(torch.nn.functional.normalize(pooled, dim=-1))
        if not chunks:
            return np.zeros((0, self.dim), dtype=np.float32)
        return torch.cat(chunks).numpy()


def encode_documents(encoder, texts, cache_dir=None, verbose=True):
    """Encode the corpus once and reuse it. The cache is keyed on the corpus size."""
    cache_dir = cache_dir or config.CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / ("%s_docs_%d.npz" % (config.MODEL_NAME, len(texts)))
    if path.exists():
        vectors = np.load(path)["vectors"]
        if verbose:
            print("dense: loaded cached vectors %s %s" % (path.name, vectors.shape), flush=True)
        return vectors

    start = time.perf_counter()
    vectors = encoder.encode(texts)
    elapsed = time.perf_counter() - start
    np.savez_compressed(path, vectors=vectors)
    if verbose:
        print(
            "dense: encoded %d documents in %.1fs (%.1f ms/doc), dim %d, cached to %s"
            % (len(texts), elapsed, 1000 * elapsed / len(texts), vectors.shape[1], path.name),
            flush=True,
        )
    return vectors


def rank(query_vector, doc_vectors, depth=config.DEPTH):
    """Top-`depth` document positions by cosine similarity.

    Vectors are already normalised, so the dot product is the cosine.
    """
    scores = doc_vectors @ query_vector
    return np.argsort(-scores)[:depth]
