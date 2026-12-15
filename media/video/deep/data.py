# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 21: every number of the video "PULSAR inside", read from its source file.

numbers() -> {key: {"value", "places", "source", "sha256", "how", "label"}}. Nothing is typed
here except the two public timings of the Thinking Machines post, which live in sources.json
with their URL and date. The stage-20 loader (media/video/build.py: load) is reused for the
s4 / s5 / g1 numbers, so those are read after their SHA-256 is checked against the hash lists
made on the instances.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RES = ROOT / "benchmarks" / "results"
EVID = HERE / "evidence"
sys.path.insert(0, str(ROOT / "media" / "video"))
sys.path.insert(0, str(ROOT / "sw"))

MEASURED, SIM, ESTIMATE, PUBLIC, PLAN, DESIGN = "measured", "simulation", "estimate", "public", "plan", "design"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


class Numbers:
    def __init__(self):
        self.items = {}

    def put(self, key, value, src, how, label=MEASURED, places=None, digest=None):
        if isinstance(src, Path):
            digest, src = digest or sha(src), rel(src)
        self.items[key] = {"value": value, "places": places, "source": src, "sha256": digest, "how": how,
                           "label": label}
        return value


def _line_number(path: Path, pattern: str) -> float:
    m = re.search(pattern, path.read_text(), re.M)
    assert m, f"{rel(path)}: no match for {pattern!r}"
    return m.group(1)


@lru_cache(maxsize=1)
def stage20():
    """The stage-20 loader: s5 recordings, s4 histograms, g1 bf16, the s5 receipt."""
    import build as v20
    N = v20.Numbers()
    D = v20.load(N)
    return v20, N, D


def numbers() -> dict:
    N = Numbers()
    v20, N20, D = stage20()
    for k in ("sram_cycles", "s4_sram_tokens", "s4_sram_distinct", "ddr_distinct", "ddr_runs", "ddr_same_tokens",
              "ddr_total_tokens", "gpu_batched_changed", "gpu_batched_runs", "verify_runs", "s4_passes", "s4_changed"):
        x = N20.items[k]
        N.put(k, x["value"], x["source"], x["how"] + " (stage-20 loader, SHA-256 checked)", digest=x["sha256"])
    x = N20.items["sram_ms"]
    N.put("sram_ms", round(x["value"], 3), x["source"], "cycles / 250 MHz, 3 places", places=3, digest=x["sha256"])
    N.put("instance_s5", N20.items["instance"]["value"], N20.items["instance"]["source"], "meta.instance_id")

    # ---------------------------------------------------------------- the hardware
    from pulsar.f2.spec import CONFIGS
    from pulsar.isa.encoding import End, Program
    from pulsar.perf.f2 import F2_MHZ, SRAM16_AW, SRAM_AW
    from pulsar.wfmt.formats import Fmt, bits_of
    n = CONFIGS["n16t"].cfg.n
    spec = ROOT / "sw" / "pulsar" / "f2" / "spec.py"
    N.put("array_n", n, spec, "PulsarConfig.n of n16t (the array is N x N)", DESIGN)
    N.put("macs", n * n, spec, "N x N multipliers", DESIGN)
    f2py = ROOT / "sw" / "pulsar" / "perf" / "f2.py"
    N.put("clock_mhz", int(F2_MHZ), f2py, "F2_MHZ: clk_main_a0 of the F2 shell", DESIGN)
    N.put("banks", 2 ** (SRAM16_AW - SRAM_AW), f2py, "2**(SRAM16_AW - SRAM_AW): banks of the 16 MiB memory", DESIGN)
    N.put("bank_mib", (64 << SRAM_AW) >> 20, f2py, "64-byte beats << SRAM_AW, in MiB", DESIGN)
    N.put("sram_mib", (64 << SRAM16_AW) >> 20, f2py, "64-byte beats << SRAM16_AW, in MiB", DESIGN)
    N.put("insn_bytes", len(Program([End()]).to_bytes()), ROOT / "sw" / "pulsar" / "isa" / "encoding.py",
          "Program.to_bytes of one instruction", DESIGN)
    N.put("af4_bits", bits_of(Fmt.AF4), ROOT / "sw" / "pulsar" / "wfmt" / "formats.py", "bits_of(Fmt.AF4)", DESIGN)
    from pulsar.config import ACC_W, IN_W
    N.put("in_bits", IN_W, ROOT / "sw" / "pulsar" / "config.py", "IN_W: operand width", DESIGN)
    N.put("acc_bits", ACC_W, ROOT / "sw" / "pulsar" / "config.py", "ACC_W: accumulator width", DESIGN)

    # ---------------------------------------------------------------- the compiler
    llm = RES / "llm_f2_stories15M.json"
    L = json.loads(llm.read_text())
    N.put("llm_insns", L["image"]["instructions"], llm, "image.instructions (init + per-token program)", SIM)
    N.put("llm_image_bytes", L["image"]["bytes"], llm, "image.bytes", SIM)
    N.put("kv_bytes", L["image"]["kv_bytes"], llm, "image.kv_bytes: layers x context x (key + value) x d", SIM)
    N.put("llm_layers", L["shape"]["layers"], llm, "shape.layers", SIM)
    N.put("llm_ctx", L["shape"]["context"], llm, "shape.context", SIM)
    N.put("llm_params_m", round(L["weights"] / 1e6, 1), llm, "weights / 10**6, 1 place", SIM, places=1)
    for k in ("d", "heads", "ffn", "vocab"):
        N.put(f"llm_{k}", L["shape"][k], llm, f"shape.{k}", SIM)
    ppl = {r["name"]: r["test_ppl"] for r in L["rows"]}
    q = ppl["AF4 GPTQ, G = 1, all activations INT8"]
    N.put("ppl_fp", round(ppl["FP"], 3), llm, "test perplexity, float", SIM, places=3)
    N.put("ppl_af4", round(q, 3), llm, "test perplexity, AF4 GPTQ G = 1, all activations INT8", SIM, places=3)
    N.put("ppl_ratio", round(q / ppl["FP"], 3), llm, "test perplexity AF4 GPTQ G=1 INT8 activations / float, "
          f"{q:.3f} / {ppl['FP']:.3f}", SIM, places=3)
    det16 = RES / "f2_det16.json"
    d16 = json.loads(det16.read_text())
    insns = {s["insns"] for s in d16["series"].values() if s["net"] == "resnet18"}
    assert len(insns) == 1, insns
    N.put("r18_insns", insns.pop(), det16, "instructions of the ResNet-18 AF4 program of s3", SIM)
    wf = RES / "wfmt_imagenette.json"
    W = json.loads(wf.read_text())
    int8 = W["rows"][0]["accuracy_imagewoof"]
    af4 = next(r for r in W["rows"] if r.get("format") == "AF4 + GPTQ")["accuracy_imagewoof"]
    N.put("af4_woof_pp", round((af4 - int8) * 100, 2), wf, "top-1 on Imagewoof, AF4 + GPTQ minus INT8, points", SIM,
          places=2)
    N.put("int8_woof", round(int8 * 100, 2), wf, "top-1 on Imagewoof, PULSAR INT8, %", SIM, places=2)
    N.put("af4_woof", round(af4 * 100, 2), wf, "top-1 on Imagewoof, AF4 + GPTQ, %", SIM, places=2)
    N.put("woof_images", W["imagewoof_images"], wf, "imagewoof_images", SIM)

    # ---------------------------------------------------------------- the checks (this stage's make ci)
    ci = EVID / "ci.log"
    t = ci.read_text()
    py = re.findall(r"=+ (\d+) passed(?:, \d+ skipped)?.* in [\d.]+s", t)
    N.put("ci_py", int(py[0]), ci, "pytest summary line of test-sw", SIM)
    N.put("ci_rtl", int(py[1]), ci, "pytest summary line of test-rtl (cocotb + Verilator)", SIM)
    m = re.search(r"random-init: (\d+)/(\d+) seeds passed", t)
    assert m and m.group(1) == m.group(2)
    N.put("ci_seeds", int(m.group(1)), ci, "random-init seeds, all passed", SIM)

    # ---------------------------------------------------------------- the road to hardware
    for cfg, key in (("n16t", "wns_llm"), ("n16v3", "wns_r18")):
        p = EVID / f"{cfg}_timing.txt"
        N.put(key, float(_line_number(p, r"^Slack \(MET\) :\s+([\d.]+)ns")), p,
              f"post-route worst setup slack of {cfg}, ns (Vivado report_timing)", "vivado", places=3)
    p = EVID / "n16t_timing.txt"
    N.put("period_ns", int(float(_line_number(p, r"^\s+Requirement:\s+([\d.]+)ns"))), p, "clock period, ns", "vivado")
    N.put("wns_llm_ps", int(round(N.items["wns_llm"]["value"] * 1000)), p, "the same slack in ps", "vivado")
    aws = ROOT / "docs" / "img" / "aws" / "README.md"
    m = re.search(r"f2\.6xlarge ([\d.]+) h, USD ([\d.]+)", aws.read_text())
    N.put("bill_hours", float(m.group(1)), aws, "Billing, December 2026: f2.6xlarge hours (billing_dec.png)",
          places=3)
    usd = m.group(2)
    N.put("bill_usd", int(usd.split(".")[0]), aws, "the same, whole dollars")
    N.put("bill_cents", int(usd.split(".")[1]), aws, "the same, cents")
    sess = ROOT / "docs" / "evidence" / "sessions.json"
    s4 = next(s for s in json.loads(sess.read_text())["sessions"] if s["session"] == "s4")
    N.put("s4_minutes", s4["minutes"], sess, "sessions[s4].minutes (launch to terminate, CloudTrail)")
    N.put("s4_cents", int(round(s4["usd"] * 100)), sess, "sessions[s4].usd, in cents")

    # ---------------------------------------------------------------- CNN results
    runs, wrong, per = 0, 0, {}
    for net, v in json.loads((RES / "f2_hw.json").read_text())["networks"].items():
        for s in v["series"].values():
            runs += s["runs"]
            per["s1"] = per.get("s1", 0) + s["runs"]
            wrong += s["wrong_output"]
    for f, sess in (("f2_det", "s2"), ("f2_det16", "s3")):
        for s in json.loads((RES / f"{f}.json").read_text())["series"].values():
            runs += s["measured"]["runs"]
            per[sess] = per.get(sess, 0) + s["measured"]["runs"]
            wrong += s["wrong_output"]
    for sess, src in (("s1", "f2_hw.json"), ("s2", "f2_det.json"), ("s3", "f2_det16.json")):
        N.put(f"{sess}_runs", per[sess], RES / src, f"network runs of session {sess} (every series)")
    assert wrong == 0
    N.put("cnn_runs", runs, "benchmarks/results/f2_hw.json + f2_det.json + f2_det16.json",
          "network runs of sessions s1, s2, s3 (the sum of every series); wrong outputs: 0",
          digest=hashlib.sha256(b"".join((RES / f"{f}.json").read_bytes() for f in ("f2_hw", "f2_det", "f2_det16")))
          .hexdigest())
    sram = [s for k, s in d16["series"].items() if k.startswith("sram_") and s["net"] == "resnet18"]
    cyc = {s["measured"]["min"] for s in sram} | {s["measured"]["max"] for s in sram}
    assert len(cyc) == 1
    c = cyc.pop()
    N.put("r18_runs", sum(s["measured"]["runs"] for s in sram), det16, "ResNet-18 AF4 runs from on-chip memory, s3")
    N.put("r18_cycles", c, det16, "their cycle count (min = max in every series)")
    N.put("r18_ms", round(c / 250e3, 3), det16, "cycles / 250 MHz", places=3)
    N.put("r18_ms_int", int(c / 250e3), det16, "the same, whole ms")
    ddr = d16["series"]["ddr_resnet18_af4"]["measured"]
    N.put("r18_ddr_runs", ddr["runs"], det16, "ResNet-18 AF4 runs through DDR4, s3")
    N.put("r18_ddr_distinct", ddr["distinct"], det16, "distinct cycle counts among them")
    N.put("r18_ddr_min", ddr["min"], det16, "their smallest cycle count")
    N.put("r18_ddr_max", ddr["max"], det16, "their largest cycle count")
    sd = d16["series"]["ddr_resnet18_af4"]
    assert sd["above_bound"] == 0
    N.put("r18_ddr_bound", sd["model"]["bound"], det16, "the cycle model's upper bound (WCET) for this series", SIM)

    # ---------------------------------------------------------------- the GPU
    gv = RES / "gpu_vs_pulsar.json"
    G = json.loads(gv.read_text())
    grp = lambda mode: G["gpu"]["modes"][mode]["groups"]                  # noqa: E731
    fp = next(r for r in grp("fp32") if r["batch"] == 1 and not r["load"])
    p50 = G["pulsar"]["series"]["sram"]["ms"]["p50"]
    N.put("gpu_name", G["gpu"]["name"], gv, "gpu.name")
    N.put("gpu_fp32_ms", round(fp["step_ms"]["p50"], 3), gv, "fp32, batch 1, no load: p50 ms per token", places=3)
    N.put("gpu_speedup", round(p50 / fp["step_ms"]["p50"], 2), gv,
          "PULSAR on-chip p50 / GPU fp32 batch-1 p50 (per token)", places=2)
    N.put("gpu_serve", max(r["batch"] for r in grp("fp32")), gv, "largest batch measured (fp32)")
    b64 = next(r for r in grp("fp32") if r["batch"] == N.items["gpu_serve"]["value"] and not r["load"])
    N.put("gpu_b64_ms", round(b64["step_ms"]["p50"], 3), gv, "fp32 at that batch: p50 ms per step", places=3)
    i8 = [r for r in grp("int8") if r["batch"] > 1]
    N.put("gpu_int8_runs", sum(r["runs"] for r in i8), gv, "int8 runs at batch 4 / 16 / 64")
    N.put("gpu_int8_changed", sum(r["runs"] - r["tokens_equal"] for r in i8), gv,
          "of those, runs whose tokens differ from batch 1")
    bf = [r for r in grp("bf16") if r["batch"] > 1]
    assert sum(r["runs"] - r["tokens_equal"] for r in bf) == N.items["gpu_batched_changed"]["value"]

    # ---------------------------------------------------------------- limits
    rep = ROOT / "benchmarks" / "REPORT.md"
    row = next(x for x in rep.read_text().splitlines() if x.startswith("| Jetson AGX Orin 64 GB"))
    orin = float(row.split("|")[4].strip().removesuffix(" ms"))
    N.put("orin_r50_ms", round(orin, 2), rep, "Jetson AGX Orin, ResNet-50 v1.5 INT8, MLPerf v3.1 SingleStream median "
          f"({orin} ms), 2 places", PUBLIC, places=2)
    m = re.search(r"\*\*([\d.]+) – ([\d.]+) TOPS/W\*\*", rep.read_text())
    N.put("tops_w_lo", float(m.group(1)), rep, "TOPS/W on ResNet-18, low end", ESTIMATE, places=3)
    N.put("tops_w_hi", float(m.group(2)), rep, "TOPS/W on ResNet-18, high end", ESTIMATE, places=3)

    # ---------------------------------------------------------------- public, typed once with the source
    src = HERE / "sources.json"
    for k, x in json.loads(src.read_text())["numbers"].items():
        N.put(k, x["value"], src, f"{x['what']} — {x['url']} ({x['date']})", PUBLIC)
    return N.items


def stage20_data():
    return stage20()[2]


def gz_json(p: Path):
    return json.loads(gzip.decompress(p.read_bytes()))


def write() -> dict:
    items = numbers()
    out = HERE / "out"
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers.json").write_text(json.dumps(items, indent=1, ensure_ascii=False) + "\n")
    return items


if __name__ == "__main__":
    for k, x in write().items():
        print(f"{k:22} {x['value']!s:>14}  {x['label']:10} {x['source']}")
