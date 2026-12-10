# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Open data and models for the language-model measurements (stage 11), fetched from the
Hugging Face Hub into build/llm/hf:

  * models: HuggingFaceTB/SmolLM2-135M and -360M (Apache-2.0);
  * WikiText-2 raw (Salesforce/wikitext, CC BY-SA): train for calibration, test for perplexity;
  * ARC-Easy (allenai/ai2_arc, CC BY-SA): multiple-choice science questions.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("PULSAR_LLM_CACHE", ROOT / "build" / "llm" / "hf"))
MODELS = {"SmolLM2-135M": "HuggingFaceTB/SmolLM2-135M", "SmolLM2-360M": "HuggingFaceTB/SmolLM2-360M"}


def model_dir(name: str) -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(MODELS[name], cache_dir=CACHE, allow_patterns=[
        "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json"]))


def tokenizer(name: str):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(model_dir(name) / "tokenizer.json"))


def _parquet(repo: str, file: str):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    return pq.read_table(hf_hub_download(repo, file, repo_type="dataset", cache_dir=CACHE)).to_pylist()


def wikitext(split: str, tok) -> np.ndarray:
    """WikiText-2 raw, one token stream (the lines joined as they are, the usual way)."""
    rows = _parquet("Salesforce/wikitext", f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet")
    text = "".join(r["text"] for r in rows)
    return np.array(tok.encode(text, add_special_tokens=False).ids, np.int64)


def windows(stream: np.ndarray, length: int, count: int | None = None, start: int = 0) -> list:
    """Non-overlapping windows of ``length`` tokens."""
    n = (len(stream) - start) // length
    n = n if count is None else min(n, count)
    return [stream[start + i * length:start + (i + 1) * length] for i in range(n)]


def arc_easy(tok, split: str = "test", count: int | None = None) -> list:
    """[(context ids, [continuation ids per choice], index of the right choice)]."""
    out = []
    for r in _parquet("allenai/ai2_arc", f"ARC-Easy/{split}-00000-of-00001.parquet")[:count]:
        ctx = tok.encode(f"Question: {r['question']}\nAnswer:", add_special_tokens=False).ids
        conts = [tok.encode(" " + c, add_special_tokens=False).ids for c in r["choices"]["text"]]
        out.append((ctx, conts, r["choices"]["label"].index(r["answerKey"])))
    return out
