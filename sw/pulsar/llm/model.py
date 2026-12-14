# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""A decoder-only transformer of the Llama family (RMSNorm, rotary positions, grouped-query
attention, gated SiLU MLP, tied embedding / output table) as plain arrays, and its float
forward pass with taps.

The float pass is the baseline the integer reference (``intref``) is measured against and
the source of the activation ranges for calibration. Weight names follow the Hugging Face
``LlamaForCausalLM`` checkpoint layout.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LINEARS = ("q", "k", "v", "o", "gate", "up", "down")          # per block, in calibration order
_HF = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj",
       "o": "self_attn.o_proj", "gate": "mlp.gate_proj", "up": "mlp.up_proj",
       "down": "mlp.down_proj"}


@dataclass(frozen=True)
class Config:
    d: int                 # hidden size
    layers: int
    heads: int
    kv_heads: int
    ffn: int               # MLP inner size
    vocab: int
    rope_theta: float = 10000.0
    eps: float = 1e-5
    max_seq: int = 0       # context length the model was trained with (0: not recorded)

    @property
    def head_dim(self) -> int:
        return self.d // self.heads


@dataclass
class Model:
    cfg: Config
    w: dict                # name -> float64 array; linear weights are [out, in]

    def linear_names(self) -> list:
        return [f"{i}.{k}" for i in range(self.cfg.layers) for k in LINEARS]

    def n_weights(self) -> int:
        return int(sum(v.size for v in self.w.values()))


def load_hf(folder: str | Path) -> Model:
    """A LlamaForCausalLM snapshot folder (config.json + model.safetensors)."""
    folder = Path(folder)
    c = json.loads((folder / "config.json").read_text())
    assert c["model_type"] == "llama" and c.get("tie_word_embeddings", False), "Llama, tied table"
    assert c["hidden_act"] == "silu" and not c.get("attention_bias", False)
    cfg = Config(d=c["hidden_size"], layers=c["num_hidden_layers"], heads=c["num_attention_heads"],
                 kv_heads=c["num_key_value_heads"], ffn=c["intermediate_size"],
                 vocab=c["vocab_size"], rope_theta=float(c["rope_theta"]), eps=float(c["rms_norm_eps"]))
    g = _safetensors(folder / "model.safetensors")
    w = {"emb": g("model.embed_tokens.weight"), "norm": g("model.norm.weight")}
    for i in range(cfg.layers):
        p = f"model.layers.{i}."
        w[f"{i}.norm1"] = g(p + "input_layernorm.weight")
        w[f"{i}.norm2"] = g(p + "post_attention_layernorm.weight")
        for k, name in _HF.items():
            w[f"{i}.{k}"] = g(p + name + ".weight")
    return Model(cfg, w)


def load_llama2c(path: str | Path) -> Model:
    """A llama2.c checkpoint (``stories15M.bin`` ...): 7 int32 (dim, hidden_dim, n_layers,
    n_heads, n_kv_heads, vocab_size, max_seq_len), then float32 tensors in a fixed order.
    A negative vocab_size would mean an output table of its own (not supported here).

    llama2.c rotates adjacent pairs (2i, 2i + 1) of a head; this module rotates element i
    with element i + head_dim / 2. The rows of q and k are permuted inside every head (even
    elements first), which changes no score: q . k is a sum over the same pairs."""
    raw = np.memmap(Path(path), np.uint8, "r")
    d, f, layers, heads, kv, vocab, seq = (int(v) for v in raw[:28].view("<i4"))
    assert vocab > 0 and kv == heads, "tied table, as many key / value heads as heads"
    cfg = Config(d=d, layers=layers, heads=heads, kv_heads=kv, ffn=f, vocab=vocab, max_seq=seq)
    pos = [28]

    def take(*shape):
        n = int(np.prod(shape)) * 4
        a = raw[pos[0]:pos[0] + n].view("<f4").astype(np.float64).reshape(shape)
        pos[0] += n
        return a

    w = {"emb": take(vocab, d)}
    n1 = take(layers, d)
    lin = {k: take(layers, *s) for k, s in (("q", (d, d)), ("k", (d, d)), ("v", (d, d)), ("o", (d, d)))}
    n2 = take(layers, d)
    lin["gate"], lin["down"], lin["up"] = take(layers, f, d), take(layers, d, f), take(layers, f, d)
    w["norm"] = take(d)
    hd = d // heads
    perm = np.concatenate([h * hd + np.r_[np.arange(0, hd, 2), np.arange(1, hd, 2)] for h in range(heads)])
    for i in range(layers):
        w[f"{i}.norm1"], w[f"{i}.norm2"] = n1[i], n2[i]
        for k in LINEARS:
            w[f"{i}.{k}"] = lin[k][i][perm] if k in ("q", "k") else lin[k][i]
    assert len(raw) - pos[0] in (0, seq * hd * 4), "tail: nothing or the legacy rotation tables"
    return Model(cfg, w)


def load_llama2c_vocab(path: str | Path, vocab: int) -> list:
    """llama2.c ``tokenizer.bin``: int32 longest token, then per token float32 score,
    int32 length, bytes. Returns the token byte strings."""
    raw = Path(path).read_bytes()
    pos, out = 4, []
    for _ in range(vocab):
        n = int.from_bytes(raw[pos + 4:pos + 8], "little")
        out.append(raw[pos + 8:pos + 8 + n])
        pos += 8 + n
    return out


def _safetensors(path: Path):
    """Reader of a .safetensors file (8-byte header length, JSON header, raw little-endian
    tensors): name -> float64 array. BF16 is the upper half of a float32."""
    raw = np.memmap(path, np.uint8, "r")
    n = int(raw[:8].view("<u8")[0])
    head = json.loads(bytes(raw[8:8 + n]))

    def get(name):
        h = head[name]
        lo, hi = h["data_offsets"]
        b = raw[8 + n + lo:8 + n + hi]
        if h["dtype"] == "BF16":
            a = (b.view("<u2").astype(np.uint32) << 16).view(np.float32)
        else:
            a = b.view({"F32": "<f4", "F16": "<f2", "F64": "<f8"}[h["dtype"]])
        return a.astype(np.float64).reshape(h["shape"])
    return get


def random_model(cfg: Config, seed: int = 0) -> Model:
    """A small random model for tests (no download)."""
    rng = np.random.default_rng(seed)
    d, f, kd = cfg.d, cfg.ffn, cfg.kv_heads * cfg.head_dim
    shapes = {"q": (d, d), "k": (kd, d), "v": (kd, d), "o": (d, d), "gate": (f, d), "up": (f, d),
              "down": (d, f)}
    w = {"emb": rng.normal(0, 0.5, (cfg.vocab, d)), "norm": 1 + 0.1 * rng.normal(size=d)}
    for i in range(cfg.layers):
        w[f"{i}.norm1"] = 1 + 0.1 * rng.normal(size=d)
        w[f"{i}.norm2"] = 1 + 0.1 * rng.normal(size=d)
        for k, s in shapes.items():
            w[f"{i}.{k}"] = rng.normal(0, 1.0 / np.sqrt(s[1]), s)
    return Model(cfg, w)


def rope_angles(cfg: Config, t: int) -> np.ndarray:
    """[t, head_dim / 2] rotation angles (position x frequency)."""
    hd = cfg.head_dim
    inv = 1.0 / cfg.rope_theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd)
    return np.arange(t, dtype=np.float64)[:, None] * inv[None, :]


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _rms(x, g, eps):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * g


def _rope(x, ang):               # x [t, heads, hd]
    h = x.shape[-1] // 2
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    a, b = x[..., :h], x[..., h:]
    return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)


def forward(m: Model, tokens: np.ndarray, taps: dict | None = None, logits: bool = True,
            keep=None):
    """Float forward of one sequence [t] -> logits [t, vocab] (or the final hidden state
    after the last norm when ``logits`` is False). ``taps``: a dict that receives the named
    intermediate tensors (appended to lists; or a function (name, tensor)); ``keep(name)`` selects which."""
    cfg, w = m.cfg, m.w
    t = len(tokens)
    def tap(key, val):
        if callable(taps):
            taps(key, val)
        elif taps is not None and (keep is None or keep(key)):
            taps.setdefault(key, []).append(val)
    ang = rope_angles(cfg, t)
    mask = np.triu(np.full((t, t), -np.inf), 1)
    rep = cfg.heads // cfg.kv_heads
    x = w["emb"][tokens]
    for i in range(cfg.layers):
        tap(f"{i}.res", x)
        h = _rms(x, w[f"{i}.norm1"], cfg.eps)
        tap(f"{i}.n1", h)
        q = _rope((h @ w[f"{i}.q"].T).reshape(t, cfg.heads, -1), ang)
        k = _rope((h @ w[f"{i}.k"].T).reshape(t, cfg.kv_heads, -1), ang)
        v = (h @ w[f"{i}.v"].T).reshape(t, cfg.kv_heads, -1)
        tap(f"{i}.q", q), tap(f"{i}.k", k), tap(f"{i}.v", v)
        k, v = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)
        s = np.einsum("thd,uhd->htu", q, k) / np.sqrt(cfg.head_dim) + mask
        p = np.exp(s - s.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        a = np.einsum("htu,uhd->thd", p, v).reshape(t, -1)
        tap(f"{i}.a", a)
        d1 = a @ w[f"{i}.o"].T
        tap(f"{i}.do", d1)
        x = x + d1
        h = _rms(x, w[f"{i}.norm2"], cfg.eps)
        tap(f"{i}.n2", h)
        g, u = h @ w[f"{i}.gate"].T, h @ w[f"{i}.up"].T
        tap(f"{i}.g", g), tap(f"{i}.u", u)
        sg = silu(g)
        tap(f"{i}.sg", sg)
        mm = sg * u
        tap(f"{i}.m", mm)
        d2 = mm @ w[f"{i}.down"].T
        tap(f"{i}.dd", d2)
        x = x + d2
    tap("res", x)
    h = _rms(x, w["norm"], cfg.eps)
    tap("nf", h)
    return h @ w["emb"].T if logits else h


def nll(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Negative log-likelihood (nats) of targets [t] under logits [t, vocab]."""
    z = logits - logits.max(axis=-1, keepdims=True)
    return np.log(np.exp(z).sum(axis=-1)) - z[np.arange(len(targets)), targets]
