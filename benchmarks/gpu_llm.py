#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 19 (ADR-0031): stories15M on a GPU, "one answer under any load" and the spread of
token time.

  benchmarks/gpu_llm.py prep
      (cloud worker, where the stage-18 files are) -> benchmarks/results/gpu_inputs.json:
      SHA-256 of stories15M.bin and of the tokenizer, the 8 prompts of session s4, a pool of
      neighbour prompts (openings of TinyStories validation stories)
  benchmarks/gpu_llm.py run --out DIR [--modes fp32,bf16,int8] [--repeats 3]
      (the GPU instance) -> DIR/<mode>.json, DIR/env.json: every run raw
  benchmarks/gpu_llm.py load --stop FILE
      background load: bf16 matrix products on the same GPU until FILE exists

A run decodes one tracked prompt greedily to the full context inside a batch (step-
synchronous: every row its own sequence from position 0). Recorded for the tracked row at
every step: the token, the SHA-256 of its logit row as computed, the largest absolute
difference from the first batch-1 run of the same prompt and mode, and the GPU time of the
step (torch.cuda.Event around it). Nothing is thrown away: the files are stored as written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "benchmarks"))

INPUTS = ROOT / "benchmarks" / "results" / "gpu_inputs.json"
BATCHES = (4, 16, 64)
LOAD_BATCHES = (1, 16)
POOL = 512
MODEL_URL = "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin"


def inputs_path(name: str) -> Path:
    """gpu_inputs.json for stories15M (stage 19); gpu_inputs_<name>.json for another model (stage 23)."""
    return INPUTS if name == "stories15M" else INPUTS.with_name(f"gpu_inputs_{name}.json")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ prep (cloud worker)
def prep(name: str = "stories15M", bundle: str | None = None) -> None:
    import sentencepiece
    import llm_f2
    wfile, text, tok = llm_f2.files(name)
    sp = sentencepiece.SentencePieceProcessor(model_file=str(tok))
    if bundle:          # stage 23: the prompts and the image of a bundle of llm_f2.py --card
        b = json.loads((ROOT / "benchmarks" / "results" / "llm_f2_bundle" / bundle / "bundle.json").read_text())
        card = {"image_sha256": b["sha256"], "prompts": b["prompts"]}
    else:
        card = json.loads((ROOT / "benchmarks" / "results" / "llm_f2_stories15M.json").read_text())["card"]
    stories = [s.strip() for s in Path(text).read_text(encoding="utf-8").split("<|endoftext|>") if s.strip()]
    rng = random.Random(19)
    pool = []
    for s in rng.sample(stories, POOL):
        ids = sp.encode(s)[:rng.randint(3, 15)]
        pool.append([llm_f2.BOS, *ids])
    out = {"model": name, "model_file": f"{name}.bin", "model_url": MODEL_URL.replace("stories15M", name),
           "model_sha256": sha256(wfile), "tokenizer_sha256": sha256(tok),
           "image_sha256": card["image_sha256"],
           "prompts": [{"text": p["text"], "prompt_tokens": p["prompt_tokens"]} for p in card["prompts"]],
           "pool": pool, "pool_source": "openings (3 to 15 tokens) of 512 stories of TinyStories-valid.txt, seed 19"}
    inputs_path(name).write_text(json.dumps(out) + "\n")
    print(f"{inputs_path(name)}: model {out['model_sha256'][:16]}, tokenizer {out['tokenizer_sha256'][:16]}, "
          f"{len(out['prompts'])} prompts, pool {len(pool)}")


# ------------------------------------------------------------------ background load
def load(stop: str) -> None:
    import torch
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    n = 0
    while not os.path.exists(stop):
        for _ in range(20):
            a = (a @ a).clamp_(-1, 1)
        torch.cuda.synchronize()
        n += 20
    print(f"load: {n} products of 4096 x 4096")


# ------------------------------------------------------------------ run (GPU)
def env() -> dict:
    import torch
    e = {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
         "gpu": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
         "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
         "python": sys.version.split()[0]}
    try:
        e["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,vbios_version,"
                                          "memory.total,clocks.max.sm,power.limit", "--format=csv"],
                                         capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError) as x:
        e["nvidia_smi"] = repr(x)
    try:
        import bitsandbytes
        e["bitsandbytes"] = bitsandbytes.__version__
    except Exception as x:          # noqa: BLE001 - recorded, the mode is dropped
        e["bitsandbytes"] = None
        e["bitsandbytes_error"] = repr(x)[:500]
    return e


class Runner:
    def __init__(self, model, mode: str, ctx: int, device: str = "cuda"):
        import torch
        from pulsar.gpu.llama import Llama
        self.torch, self.model, self.mode, self.ctx, self.device = torch, model, mode, ctx, device
        self.llm = {}
        self.Llama = Llama
        self.refs = {}         # prompt index -> logits [ctx - 1, vocab], tokens, logit hashes of batch 1

    def get(self, batch):
        if batch not in self.llm:
            self.llm[batch] = self.Llama(self.model, self.device, self.mode, batch=batch, context=self.ctx)
        llm = self.llm[batch]
        llm.reset(batch)
        return llm

    def run(self, k: int, prompts: list, row: int) -> dict:
        torch = self.torch
        from pulsar.gpu.llama import greedy, logit_bytes
        llm = self.get(len(prompts))
        steps = self.ctx - 1
        buf = torch.empty((steps, self.model.cfg.vocab), dtype=llm.dtype, device=self.device)
        cuda = self.device.startswith("cuda")
        if cuda:
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(steps + 1)]
        else:                                  # CPU (tests): wall time of a step
            ev = [0.0] * (steps + 1)

        def on_step(pos, logits):
            buf[pos].copy_(logits[row])
            if cuda:
                ev[pos + 1].record()
            else:
                ev[pos + 1] = time.perf_counter()

        if cuda:
            torch.cuda.synchronize()
            ev[0].record()
        else:
            ev[0] = time.perf_counter()
        out = greedy(llm, prompts, steps, on_step=on_step)
        if cuda:
            torch.cuda.synchronize()
            ms = [ev[i].elapsed_time(ev[i + 1]) for i in range(steps)]
        else:
            ms = [1e3 * (ev[i + 1] - ev[i]) for i in range(steps)]
        toks = out[row].tolist()
        host = buf.cpu()
        sha = [hashlib.sha256(logit_bytes(host[i])).hexdigest() for i in range(steps)]
        if k not in self.refs:
            self.refs[k] = (buf.clone(), toks, sha)
        ref, rtoks, rsha = self.refs[k]
        diff = (buf.float() - ref.float()).abs().amax(-1).tolist()
        first = next((i for i, (a, b) in enumerate(zip(toks, rtoks)) if a != b), None)
        fl = next((i for i, (a, b) in enumerate(zip(sha, rsha)) if a != b), None)
        return {"tokens": toks, "logit_sha256": sha, "max_abs_diff": diff, "step_ms": ms,
                "tokens_equal_ref": first is None, "first_token_diff": first,
                "logits_equal_ref": fl is None, "first_logit_diff": fl}


def run(out: Path, modes: list, repeats: int, model_path: str | None, device: str = "cuda",
        model=None, name: str = "stories15M") -> None:
    import torch
    from pulsar.llm import model as M
    out.mkdir(parents=True, exist_ok=True)
    ipath = inputs_path(name)
    inp = json.loads(ipath.read_text())
    mp = Path(model_path or (ROOT / "build" / "gpu" / inp.get("model_file", "stories15M.bin")))    # not under out/: not raw data
    mp.parent.mkdir(parents=True, exist_ok=True)
    if model is not None:
        got = "test"
    elif not mp.exists():
        import urllib.request
        urllib.request.urlretrieve(inp["model_url"], mp)
    if model is None:
        got = sha256(mp)
        assert got == inp["model_sha256"], f"{mp.name} differs from the file of the PULSAR run: {got}"
        model = M.load_llama2c(mp)
    e = env() if device.startswith("cuda") else {"device": device}
    e.update(model_sha256=got, inputs_sha256=sha256(ipath), started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    (out / "env.json").write_text(json.dumps(e, indent=1) + "\n")
    print(json.dumps({k: v for k, v in e.items() if k != "nvidia_smi"}), flush=True)
    prompts, pool = [p["prompt_tokens"] for p in inp["prompts"]], inp["pool"]
    ctx = model.cfg.max_seq
    for mode in modes:
        if mode == "int8" and e.get("bitsandbytes") is None:
            print("int8: bitsandbytes is not available, mode dropped", flush=True)
            (out / "int8.json").write_text(json.dumps({"mode": "int8", "dropped": e.get("bitsandbytes_error")}) + "\n")
            continue
        try:
            R = Runner(model, mode, ctx, device)
            rng = random.Random(f"{mode}-19")
            runs = []
            t0 = time.time()

            def one(k, batch, rep, load):
                row = 0 if batch == 1 else rng.randrange(batch)
                nb = [rng.randrange(len(pool)) for _ in range(batch - 1)]
                rows = [pool[i] for i in nb]
                rows.insert(row, prompts[k])
                r = R.run(k, rows, row)
                r.update(mode=mode, prompt=k, batch=batch, row=row, rep=rep, load=load, neighbours=nb)
                runs.append(r)
                return r

            for rep in range(repeats):                    # batch 1 first: the reference
                for k in range(len(prompts)):
                    one(k, 1, rep, False)
            for b in BATCHES:
                for rep in range(repeats):
                    for k in range(len(prompts)):
                        one(k, b, rep, False)
            if device.startswith("cuda"):          # the same runs while another process loads the GPU
                stop = out.parent / f"stop-{out.name}-{mode}"
                stop.unlink(missing_ok=True)
                bg = subprocess.Popen([sys.executable, __file__, "load", "--stop", str(stop)],
                                      stdout=open(out / f"load-{mode}.log", "w"), stderr=subprocess.STDOUT)
                time.sleep(5)
                try:
                    for b in LOAD_BATCHES:
                        for rep in range(max(2, repeats - 1)):
                            for k in range(len(prompts)):
                                one(k, b, rep, True)
                finally:
                    stop.touch()
                    bg.wait(timeout=120)
                    stop.unlink(missing_ok=True)
            res = {"mode": mode, "seconds": time.time() - t0, "runs": runs}
        except Exception as x:          # noqa: BLE001 - written down, the other modes go on
            import traceback
            res = {"mode": mode, "error": traceback.format_exc()[-3000:]}
            print(f"{mode}: FAILED {x!r}", flush=True)
        (out / f"{mode}.json").write_text(json.dumps(res) + "\n")
        if "runs" in res:
            rs = res["runs"]
            print(f"{mode}: {len(rs)} runs in {res['seconds']:.0f} s; tokens equal batch 1: "
                  f"{sum(r['tokens_equal_ref'] for r in rs)}/{len(rs)}; logits equal: "
                  f"{sum(r['logits_equal_ref'] for r in rs)}/{len(rs)}", flush=True)
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run", "load"])
    ap.add_argument("--out", default="build/gpu/hw/g1")
    ap.add_argument("--modes", default="fp32,bf16,int8")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--model", default=None, help="stories15M.bin (default: downloaded into --out)")
    ap.add_argument("--stop", default=None)
    ap.add_argument("--name", default="stories15M", help="the model: stories15M (stage 19) or stories42M (stage 23)")
    ap.add_argument("--bundle", default=None, help="prep: the bundle whose prompts and image are used")
    a = ap.parse_args()
    if a.cmd == "prep":
        prep(a.name, a.bundle)
    elif a.cmd == "load":
        load(a.stop)
    else:
        run(Path(a.out), a.modes.split(","), a.repeats, a.model, name=a.name)


if __name__ == "__main__":
    main()
