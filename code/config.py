"""Paths and fixed settings.

Every setting here is a constant of the experiment, not a knob to tune. If one
changes, the change belongs in results/PREREGISTRATION.md with a date.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(os.environ.get("SCIFACT_DATA", ROOT / "data"))
MODEL_DIR = Path(os.environ.get("MINILM_DIR", ROOT / "models" / "minilm"))
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
CACHE_DIR = RESULTS_DIR / "vectors"

BEIR_ROOT = DATA_DIR / "scifact"
CORPUS_FILE = BEIR_ROOT / "corpus.jsonl"
QUERIES_FILE = BEIR_ROOT / "queries.jsonl"
QRELS_FILES = {split: BEIR_ROOT / "qrels" / f"{split}.tsv" for split in ("train", "test")}

# BM25, at the values BEIR reports for its own runs.
K1 = 0.9
B = 0.4

# Reciprocal rank fusion.
RRF_K = 60

# Every arm is ranked to this depth; the fusion candidate set is the union of
# the two retrievers' top DEPTH documents.
DEPTH = 100

# Encoder.
MODEL_NAME = "all-MiniLM-L6-v2"
MAX_LEN = 256
BATCH = 64

# Statistics.
SEED = 0
BOOTSTRAP_DRAWS = 5000
