# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""The Lab's receipt button (stage 19, ADR-0031): check a receipt of docs/evidence/receipts
in software, in a background thread, optionally after changing one thing in it on purpose
(a token, a cycle count, a byte of the model image) to show the refusal.

  GET /api/receipt/verify?name=s4-prompt0&tokens=4&tamper=none|token|cycles|weight -> {"id"}
  GET /api/receipt/job?id=N -> {"state": running|done|error, "done", "total", "result"}

A short check (a prefix of K token runs) takes about 2.6 s per token on the golden machine
plus about 30 s for each of the two cycle-model runs (measured on the development laptop).
"""
from __future__ import annotations

import copy
import itertools
import re
import threading
from dataclasses import replace
from pathlib import Path

DIR = ("docs", "evidence", "receipts")
BUNDLE = ("benchmarks", "results", "llm_f2_bundle", "stories15M")
TAMPER = ("none", "token", "cycles", "weight")
_jobs: dict = {}
_ids = itertools.count(1)
_lock = threading.Lock()


def receipts(root: Path) -> list:
    """Summaries of the stored receipts."""
    import json
    out = []
    for p in sorted((root.joinpath(*DIR)).glob("s4-prompt*.json")):
        try:
            r = json.loads(p.read_text())
        except ValueError:
            continue
        out.append({"name": p.stem, "input_tokens": len(r["input_tokens"]), "output_tokens": len(r["output_tokens"]),
                    "logits_sha256": r["logits_sha256"], "image_sha256": r["model"]["image_sha256"],
                    "cycles": sorted(set(r["cycles"])), "afi": r["hardware"].get("afi"),
                    "session": r["hardware"].get("session"), "commit": r["compiler"].get("commit")})
    return out


def start(root: Path, q: dict) -> dict:
    name, tamper = q.get("name", ""), q.get("tamper", "none")
    if not re.fullmatch(r"s4-prompt\d", name) or tamper not in TAMPER:
        return {"error": "bad request"}
    p = root.joinpath(*DIR, name + ".json")
    if not p.is_file():
        return {"error": "no such receipt"}
    k = max(1, min(int(q.get("tokens", 4) or 4), 32))
    with _lock:
        if sum(j["state"] == "running" for j in _jobs.values()) >= 2:
            return {"error": "busy"}
        jid = next(_ids)
        _jobs[jid] = {"state": "running", "done": 0, "total": k, "name": name, "tamper": tamper, "result": None}
    threading.Thread(target=_run, args=(root, jid, p, k, tamper), daemon=True).start()
    return {"id": jid}


def job(q: dict) -> dict:
    try:
        return dict(_jobs[int(q.get("id", 0))])
    except (KeyError, ValueError):
        return {"error": "no such job"}


def _run(root: Path, jid: int, p: Path, k: int, tamper: str) -> None:
    from pulsar import receipt as R
    from pulsar.f2 import llm as L
    j = _jobs[jid]
    try:
        rec = R.load(p)
        b = L.Bundle.load(root.joinpath(*BUNDLE))
        what = ""
        if tamper == "token":
            rec = copy.deepcopy(rec)
            i = min(k - len(rec["input_tokens"]), len(rec["output_tokens"])) - 1
            i = max(i, 0)
            rec["output_tokens"][i] = (rec["output_tokens"][i] + 1) % b.shape["vocab"]
            what = f"output token {i} + 1"
        elif tamper == "cycles":
            rec = copy.deepcopy(rec)
            rec["cycles"][k - 1] -= 1000
            what = f"cycles of token run {k - 1} − 1000"
        elif tamper == "weight":
            d = bytearray(b.data)
            off = b.init_addr // 2                       # inside the weights (the programs come last)
            d[off] ^= 0x5A
            b = replace(b, data=bytes(d))
            rec = copy.deepcopy(rec)
            rec["model"]["image_sha256"] = b.sha256      # a forger who also fixed the hash
            what = f"byte {off} of the image changed, the receipt's image hash forged to match"

        def prog(i, n):
            j["done"] = i
        res = R.verify(rec, b, tokens=k, progress=prog)
        j.update(state="done", result={**res, "tamper": what})
    except Exception as x:          # noqa: BLE001 - shown in the Lab
        j.update(state="error", result={"error": repr(x)[:300]})
