"""Okapi BM25 over the abstract corpus.

Built once over the whole corpus, then scored query by query. The tokenisation
is deliberately the plain one described in the report: lowercase, English
stopwords, words of at least two characters, no stemmer. Adding a stemmer moves
these numbers, so the choice is recorded rather than left implicit.
"""
import time

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

import config

TOKEN_PATTERN = r"(?u)\b[a-z][a-z0-9]+\b"


class BM25Index:
    def __init__(self, texts, k1=config.K1, b=config.B):
        self.k1 = k1
        self.b = b
        self.vectorizer = CountVectorizer(
            lowercase=True,
            stop_words="english",
            token_pattern=TOKEN_PATTERN,
        )
        self.counts = self.vectorizer.fit_transform(texts).astype(np.float32)
        self.vocab = self.vectorizer.vocabulary_
        self.analyzer = self.vectorizer.build_analyzer()

        n_docs = self.counts.shape[0]
        doc_freq = np.asarray((self.counts > 0).sum(axis=0)).ravel()
        self.idf = np.log(1 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5)).astype(np.float32)
        lengths = np.asarray(self.counts.sum(axis=1)).ravel().astype(np.float32)
        self.avgdl = float(lengths.mean())
        self.norm = (k1 * (1 - b + b * lengths / self.avgdl)).astype(np.float32)

    def terms(self, query):
        """Vocabulary ids for the query, deduplicated and sorted, like the reference code."""
        return sorted({self.vocab[t] for t in self.analyzer(query) if t in self.vocab})

    def score(self, query):
        """Score against every document. Returns 0 everywhere for an out-of-vocabulary query."""
        scores = np.zeros(self.counts.shape[0], dtype=np.float32)
        terms = self.terms(query)
        if not terms:
            return scores
        sub = self.counts[:, terms].toarray().astype(np.float32)
        numerator = sub * (self.k1 + 1)
        denominator = sub + self.norm[:, None]
        ratio = np.divide(
            numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0
        )
        return ratio @ self.idf[np.array(terms)]

    def rank(self, query, depth=config.DEPTH):
        """Top-`depth` document positions, best first."""
        return np.argsort(-self.score(query))[:depth]


def build(texts, verbose=True):
    start = time.perf_counter()
    index = BM25Index(texts)
    if verbose:
        print(
            "bm25 index: %d documents, %d terms, avgdl %.1f, %.1fs"
            % (index.counts.shape[0], index.counts.shape[1], index.avgdl, time.perf_counter() - start),
            flush=True,
        )
    return index
