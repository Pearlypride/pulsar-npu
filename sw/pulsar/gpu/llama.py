# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""The float Llama decoder of ``pulsar.llm.model`` in PyTorch, for the GPU comparison of
stage 19 (ADR-0031).

Same weights (``load_llama2c``: q and k rows already permuted so that rotary positions rotate
element i with element i + head_dim / 2), same order of operations as
``pulsar.llm.model.forward``. One call of ``step`` advances every row of a batch by one
position: row b takes ``tokens[b]`` at position ``pos`` (step-synchronous batching: every
row is its own sequence from position 0, as PULSAR runs a token; no padding).

Modes (``MODES``):
  fp32  weights and activations float32, TF32 off
  bf16  weights and activations bfloat16; the RMS statistic and the softmax in float32
  int8  linear layers through bitsandbytes ``Linear8bitLt`` (int8 weights, fp16
        activations); the tied output table in fp16
The logits come back in the dtype they were computed in (float32 for fp32, bfloat16 for
bf16, float16 for int8).
"""
from __future__ import annotations

import math

import numpy as np
import torch

MODES = ("fp32", "bf16", "int8")
_DTYPE = {"fp32": torch.float32, "bf16": torch.bfloat16, "int8": torch.float16}
LINEARS = ("q", "k", "v", "o", "gate", "up", "down")


def logit_bytes(row: torch.Tensor) -> bytes:
    """The bytes of a logit row as computed (bf16 / fp16 as their 16-bit patterns)."""
    r = row.detach().contiguous().cpu()
    if r.dtype in (torch.bfloat16, torch.float16):
        return r.view(torch.int16).numpy().tobytes()
    return r.numpy().tobytes()


class Llama:
    def __init__(self, model, device: str = "cuda", mode: str = "fp32", batch: int = 1,
                 context: int | None = None):
        assert mode in MODES, mode
        if device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        c, w = model.cfg, model.w
        self.cfg, self.mode, self.device = c, mode, device
        self.dtype = _DTYPE[mode]
        self.ctx = context or c.max_seq
        self.hd = c.d // c.heads

        def t(a, dtype=None):
            return torch.tensor(np.asarray(a, np.float32), device=device).to(dtype or self.dtype)

        self.emb = t(w["emb"])
        self.norm = t(w["norm"], torch.float32)
        self.layers = []
        for i in range(c.layers):
            L = {"norm1": t(w[f"{i}.norm1"], torch.float32), "norm2": t(w[f"{i}.norm2"], torch.float32)}
            for k in LINEARS:
                L[k] = self._linear(w[f"{i}.{k}"])
            self.layers.append(L)
        hd = self.hd
        inv = 1.0 / c.rope_theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd)
        ang = np.arange(self.ctx, dtype=np.float64)[:, None] * inv[None, :]
        self.cos = t(np.cos(ang), torch.float32)
        self.sin = t(np.sin(ang), torch.float32)
        self.reset(batch)

    def _linear(self, wt):
        if self.mode != "int8":
            W = torch.tensor(np.asarray(wt, np.float32), device=self.device).to(self.dtype)
            return lambda x, W=W: torch.nn.functional.linear(x, W)
        import bitsandbytes as bnb
        out, inp = wt.shape
        lin = bnb.nn.Linear8bitLt(inp, out, bias=False, has_fp16_weights=False, threshold=6.0)
        lin.weight = bnb.nn.Int8Params(torch.tensor(np.asarray(wt, np.float32)).to(torch.float16),
                                       requires_grad=False, has_fp16_weights=False)
        lin = lin.to(self.device)
        return lin

    def reset(self, batch: int) -> None:
        c = self.cfg
        shape = (c.layers, batch, c.heads, self.ctx, self.hd)
        self.kc = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.vc = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.batch = batch

    def _rms(self, x, g):
        xf = x.float()
        return (xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + self.cfg.eps) * g).to(self.dtype)

    def _rope(self, x, pos):            # x [B, H, hd]
        h = self.hd // 2
        c, s = self.cos[pos], self.sin[pos]
        a, b = x[..., :h].float(), x[..., h:].float()
        return torch.cat([a * c - b * s, b * c + a * s], -1).to(self.dtype)

    @torch.no_grad()
    def step(self, tokens: torch.Tensor, pos: int) -> torch.Tensor:
        """tokens [B] (long, on the device) at position ``pos`` -> logits [B, vocab]."""
        c, B, H, hd = self.cfg, self.batch, self.cfg.heads, self.hd
        x = self.emb[tokens]
        scale = 1.0 / math.sqrt(hd)
        for i, L in enumerate(self.layers):
            h = self._rms(x, L["norm1"])
            q = self._rope(L["q"](h).view(B, H, hd), pos)
            k = self._rope(L["k"](h).view(B, H, hd), pos)
            self.kc[i, :, :, pos] = k
            self.vc[i, :, :, pos] = L["v"](h).view(B, H, hd)
            K, V = self.kc[i, :, :, :pos + 1], self.vc[i, :, :, :pos + 1]       # [B, H, t, hd]
            s = torch.einsum("bhd,bhtd->bht", q.float(), K.float()) * scale
            p = torch.softmax(s, -1).to(self.dtype)
            a = torch.einsum("bht,bhtd->bhd", p, V).reshape(B, c.d)
            x = x + L["o"](a)
            h = self._rms(x, L["norm2"])
            g, u = L["gate"](h), L["up"](h)
            x = x + L["down"](torch.nn.functional.silu(g) * u)
        h = self._rms(x, self.norm)
        return torch.nn.functional.linear(h, self.emb)


def greedy(llm: Llama, prompts: list, steps: int, on_step=None) -> torch.Tensor:
    """Step-synchronous greedy decoding of a batch: row b feeds ``prompts[b]`` then its own
    arg-max. Returns tokens [B, steps + 1] (position 0 .. steps). ``on_step(pos, logits)`` is
    called after every step with the logits [B, vocab] (no host synchronisation here)."""
    B = len(prompts)
    assert B == llm.batch
    dev = llm.device
    n = max(len(p) for p in prompts)
    P = torch.full((B, max(n, steps + 1)), -1, dtype=torch.long, device=dev)
    for b, p in enumerate(prompts):
        P[b, :len(p)] = torch.tensor(p, dtype=torch.long)
    out = torch.empty((B, steps + 1), dtype=torch.long, device=dev)
    out[:, 0] = P[:, 0]
    cur = P[:, 0]
    for pos in range(steps):
        logits = llm.step(cur, pos)
        if on_step is not None:
            on_step(pos, logits)
        nxt = logits.argmax(-1)
        given = P[:, pos + 1]
        cur = torch.where(given >= 0, given, nxt)
        out[:, pos + 1] = cur
    return out
