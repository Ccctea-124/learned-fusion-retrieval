"""Fetch the encoder weights into models/minilm/.

    python code/scripts/download_model.py

The Hugging Face downloader is not used. On this machine it fails partway through
the first shard, and the checkpoint is small enough that plain HTTP is simpler and
leaves a directory that can be loaded offline.
"""
import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config

REPO = "sentence-transformers/all-MiniLM-L6-v2"
FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "model.safetensors",
]


def fetch(url, target):
    if target.exists() and target.stat().st_size > 0:
        print("  %-24s present (%d bytes)" % (target.name, target.stat().st_size))
        return
    request = urllib.request.Request(url, headers={"User-Agent": "scifact-retrieval/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, open(target, "wb") as fh:
        while True:
            block = response.read(1 << 16)
            if not block:
                break
            fh.write(block)
    if target.stat().st_size == 0:
        raise SystemExit("empty download: %s" % url)
    print("  %-24s %d bytes" % (target.name, target.stat().st_size))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    parser.add_argument("--repo", default=REPO)
    args = parser.parse_args()

    target_dir = config.MODEL_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    base = "%s/%s/resolve/main" % (args.endpoint.rstrip("/"), args.repo)
    print("downloading %s into %s" % (args.repo, target_dir))
    for name in FILES:
        fetch("%s/%s" % (base, name), target_dir / name)

    with open(target_dir / "config.json", encoding="utf-8") as fh:
        cfg = json.load(fh)
    print("hidden size %s, %s layers" % (cfg.get("hidden_size"), cfg.get("num_hidden_layers")))
    print("\nnext: python code/evaluate.py")


if __name__ == "__main__":
    main()
