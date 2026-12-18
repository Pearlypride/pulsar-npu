# Evidence package: the AWS F2 sessions

Everything the project claims about real hardware comes from four sessions on an AWS
`f2.6xlarge` (AMD Virtex UltraScale+ VU47P). This package says, for each session, which
bitstream ran on which machine and when, where the raw files are, how to check that they
have not changed, how to compute every published number again from them, and how to repeat a
session on your own F2. Where something was not recorded, it says so.

Machine-readable: [sessions.json](sessions.json). Russian: [README.ru.md](README.ru.md).

## 1. The sessions

| | s1 | s2 | s3 | s4 |
|---|---|---|---|---|
| stage | 13: first run on the card | 14: on-chip memory (1 MiB) vs DDR4 | 15: ResNet-18 from on-chip memory (16 MiB) | 18: a language model whole on the chip |
| AFI (global id) | `agfi-0004fac1139abe576` | `agfi-09c0233d5eaca2723` | `agfi-00861003f9dd3d63a` | `agfi-05420aa03c5406733` |
| AFI id | `afi-00d7d75895cfdb8b9` | `afi-00f8feca0f5b5afc8` | `afi-064e1b9cc2ba5aa4d` | `afi-0ebcc3d7f54e308b9` |
| configuration | `n16` | `n16v2` | `n16v3` | `n16t` |
| AFI created / available (UTC) | 2026-11-30 00:08:52 / 00:25:13 | 2026-12-11 12:27:18 / 12:46:50 | 2026-12-13 11:45:57 / 12:05:25 | 2026-12-14 16:05:11 / 16:27:47 |
| AFI owner account | 998493219292 | 998493219292 | 998493219292 | 998493219292 |
| instance | `i-0b576f67fd740b8ea` | `i-0fd1f59927bc7e672` | `i-0063881d31df4381e` | `i-0216f1a9d6ba71a14` |
| type, zone | f2.6xlarge, us-east-1a | f2.6xlarge, us-east-1a | f2.6xlarge, us-east-1a | f2.6xlarge, us-east-1a |
| AMI | `ami-0ade775ce1137d8d3` ¹ | `ami-0ade775ce1137d8d3` ¹ | `ami-0ade775ce1137d8d3` (metadata service and CloudTrail) | `ami-0ade775ce1137d8d3` (metadata service and CloudTrail) |
| launch → terminate (UTC) | 2026-12-11 08:30:26 → 09:50:49 ² | 2026-12-11 12:47:45 → 13:21:11 ² | 2026-12-13 12:06:00 → 13:11:01 ² | 2026-12-14 16:29:21 → 16:50:52 ² |
| CloudTrail record | [i-0b576f67fd740b8ea.json](cloudtrail/i-0b576f67fd740b8ea.json) | [i-0fd1f59927bc7e672.json](cloudtrail/i-0fd1f59927bc7e672.json) | [i-0063881d31df4381e.json](cloudtrail/i-0063881d31df4381e.json) | [i-0216f1a9d6ba71a14.json](cloudtrail/i-0216f1a9d6ba71a14.json) |
| minutes, cost | 80, $2.65 | 33, $1.10 | 65, $2.15 | 22, $0.71 |
| CL clock, measured against the host clock | 250.0002 MHz | 249.9989 MHz | 250.0010 MHz | 249.9982 MHz |
| `fpga-describe-local-image` | terminal output copied, no file ³ | in the stored session log | two files, saved on the instance | two files, saved on the instance |
| host software commit | not collected | not collected | `7189086` + 23 modified files (`evidence/repo.txt`) | `e1bf963`, no modified files (`evidence/repo.txt`) |
| hash list | `SHA256SUMS.published` (stage 16) ⁴ | `SHA256SUMS.published` (stage 16) ⁴ | `SHA256SUMS`, made on the instance | `SHA256SUMS`, made on the instance |
| raw files | [f2_hw/s1](../../benchmarks/results/f2_hw/s1/) | [f2_hw/s2](../../benchmarks/results/f2_hw/s2/) | [f2_hw/s3](../../benchmarks/results/f2_hw/s3/) | [f2_hw/s4](../../benchmarks/results/f2_hw/s4/) |
| summary | [f2_hw.md](../../benchmarks/results/f2_hw.md), [f2_bus.md](../../benchmarks/results/f2_bus.md) | [f2_det.md](../../benchmarks/results/f2_det.md) | [f2_det16.md](../../benchmarks/results/f2_det16.md) | [f2_llm.md](../../benchmarks/results/f2_llm.md) |

All four AFIs: shell `0x10212415`, PCI `1d0f:f0aa`, not public, load permission: the owner
account only (EC2 `describe-fpga-images` and `describe-fpga-image-attribute`, read
2026-12-13; the s4 AFI 2026-12-14). In every session the CL itself answered with its identification register,
`ID 0x50530110` ("PULSAR AFI: N = 16 …" in the logs).

1. s1, s2: from the CloudTrail `RunInstances` record (it is also the default image fixed in
   `scripts/f2_run.sh`); not read from the instance itself.
2. All four: the CloudTrail `RunInstances` and `TerminateInstances` records (the time AWS
   received the call), read 2026-12-14 with `scripts/evidence_cloudtrail.sh` into
   [cloudtrail/](cloudtrail/); each file has the CloudTrail event ids, so the account owner can
   look them up. EC2 itself has forgotten these instances. The records agree to the second with
   the project's ledger (`build/cloud/ledger`, written by `scripts/f2_run.sh` at launch and at
   `down`) for s1, s2 and with `evidence/launch.json` and `evidence/termination.json` for s3 and s4
   (s4 termination: CloudTrail 16:50:52, the script's record 16:50:53),
   except the s2 launch: ledger 12:47:46, CloudTrail 12:47:45 (the ledger is written after the
   call returns). Each instance has exactly one launch and one termination, no stop.
   CloudTrail keeps 90 days of event history, so these records can be read again only until
   2027-03-11 (s1, s2) 2027-03-13 (s3) and 2027-03-14 (s4); the files here are the copy.
3. s1: `agfi-0004fac1139abe576 loaded, StatusCode 0, ShVersion 0x10212415; AFIDEVICE 1d0f
   0xf0aa 0000:34:00.0`, as printed during the session; the session log on the instance
   starts after the load.
4. s1, s2 had no evidence collection. Their published files were checked in stage 16 against
   the copies pulled from the instances: 32 of 35 are the pulled file with the instance's host
   name removed; 3 long series of s1 (`bench_selftest_100k`, `prefix_mnist`,
   `prefix_selftest`) keep only the counters named in their `packed` field
   (`benchmarks/f2_hw.py pack`). `SHA256SUMS.published` was then made on the published files.
   It proves that they do not change from here on, not that they are what the card produced.
   For s3 and s4 the list was made on the instance before the copy and the files are stored byte for
   byte.

### 1.1 The GPU session of stage 19 (g1)

Not an F2 session: the GPU side of the comparison "PULSAR against a GPU"
([ADR-0031](../decisions/0031-pulsar-vs-gpu.md), report
[gpu_vs_pulsar.md](../../benchmarks/results/gpu_vs_pulsar.md)).

| | g1 |
|---|---|
| instance | `i-049f3fc234170c004`, g5.xlarge (NVIDIA A10G, 23 028 MiB, driver 580.126.09, VBIOS 94.02.75.00.01), us-east-1a, on demand $1.006/h |
| why not g6.xlarge (L4) | InsufficientInstanceCapacity in us-east-1a, b, c, d, f at launch; g5 is the fallback named in the stage plan |
| AMI | `ami-012ba162b9cd2729c`, "Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.7 (Ubuntu 22.04) 20260427", owner amazon (EC2 `describe-images`; the instance's metadata service gives the same id) |
| software | torch 2.7.0+cu128, CUDA 12.8, cuDNN 9.10.2, bitsandbytes 0.51.0, Python 3.12.10, TF32 off (`env.json`) |
| launch → terminate (UTC) | 2026-12-14 18:55:37 → 19:42:29 (CloudTrail [i-049f3fc234170c004.json](cloudtrail/i-049f3fc234170c004.json)); the script's record: 18:55:37 → 19:42:30 |
| minutes, cost | 47, $0.79 (instance); $0.80 with disk and IPv4 |
| host software commit | `b12408f`, no modified files (`evidence/repo.txt`) |
| model | stories15M.bin downloaded on the instance, SHA-256 checked against stage 18 (`cd590644…`) before the run |
| hash list | `SHA256SUMS.instance`, made on the instance before the copy (14 files) and checked here; `SHA256SUMS` of the stored files (JSON gzipped) |
| raw files | [gpu_hw/g1](../../benchmarks/results/gpu_hw/g1/) |

Metadata of the instance (`evidence/instance.jsonl`, `nvidia-smi.*.txt`) was collected at
setup (18:57:50) and at a first copy at 19:21:56. The second copy's line was overwritten by
the first one's because the script copied the local folder back to the instance; fixed in
`scripts/gpu_run.sh` after the session. The raw results are not affected: the instance's own
`SHA256SUMS` was made at the final copy and matches.

### 1.2 The session of stage 20 (s5): the recording for the video

The same AFI and model image as s4, recorded for the video
([media/video](../../media/video/README.md)): four prompts from the on-chip memory, the first
through the DDR4, then on-chip again, each with the host time, text and all counters of every
token run and as a real terminal (asciinema). Raw files, hash list made on the instance, its
log and the AFI/instance evidence: [s5/](s5/README.md).

| | s5 |
|---|---|
| AFI | `agfi-05420aa03c5406733` (`afi-0ebcc3d7f54e308b9`), configuration `n16t` |
| instance | `i-01f587b91058eeee3`, f2.6xlarge, us-east-1a, `ami-0ade775ce1137d8d3` (metadata service and CloudTrail) |
| launch → terminate (UTC) | 2026-12-14 20:37:25 → 20:43:04 (CloudTrail: [i-01f587b91058eeee3.json](cloudtrail/i-01f587b91058eeee3.json); `evidence/termination.json` agrees to the second) |
| minutes, cost | 5.6, $0.19 |
| CL clock against the host clock | 250.020 MHz (one 1 s probe in `demo_sram.json`) |
| host software commit | `f101f4d`, no modified files (`s5/evidence/repo.txt`) |
| model image | SHA-256 `726c321990bb00c7…` — the same image as s4 (`sha256sum` on the instance, `s5/logs/session.log`) |
| result | 6 prompt runs × 255 token runs, every token equal to the integer reference; on-chip memory 1 275 token runs, all 1 741 573 cycles; DDR4 255 token runs, 1 849 643 – 1 852 462 cycles, 244 distinct |
| hash list | `s5/SHA256SUMS` made on the instance; `s5/SHA256SUMS.after-termination` for the file written after the termination |
| receipt | [receipts/s5-prompt0.json](receipts/s5-prompt0.json), checked in full ([verify-s5-0.json](receipts/verify-s5-0.json)) |

### 1.3 The session of stage 22 (s6a): the same AFI, the token program in another order

ADR-0032, option A. The AFI of s4, unchanged. The model image differs from the s4 image only in the
token program: the same 67 518 instructions with the LOADs of step k + 1 before the compute of step k
(`compile_llm(early_load=True)`, bundle `stories15M-early`). Summary:
[f2_llm_s6a.md](../../benchmarks/results/f2_llm_s6a.md) (`make f2-llm-s6a`); raw files:
[f2_hw/s6a](../../benchmarks/results/f2_hw/s6a/).

| | s6a |
|---|---|
| AFI | `agfi-05420aa03c5406733` (`afi-0ebcc3d7f54e308b9`), configuration `n16t` |
| instance | `i-084e0913bfb299025`, f2.6xlarge, us-east-1a, `ami-0ade775ce1137d8d3` (metadata service and CloudTrail) |
| launch → terminate (UTC) | 2026-12-16 10:29:10 → 10:48:18 (CloudTrail: [i-084e0913bfb299025.json](cloudtrail/i-084e0913bfb299025.json); `evidence/termination.json` agrees to the second) |
| minutes, cost | 19.1, $0.63 |
| CL clock against the host clock | 250.006 MHz (one 1 s probe in `sram_llm.json`) |
| host software commit | `b36ecb0`, copied to the instance from a clean tree at the setup. `evidence/repo.txt` was written at the pull and lists 19 files changed on the laptop after the setup (the next step of stage 22); they were not on the instance |
| model image | SHA-256 `b44cae0872bf8c61…` (`sha256sum` on the instance, `session.log`); equal to the s4 image outside the token program (`llm_f2_stories15M-early.json`) |
| result, on-chip memory | 26 520 token runs (8 prompts to the full context; 1 + 10 + 2 passes), every token equal to the integer reference, **all 1 353 362 cycles**, equal to the cycle model in all ten counters. In s4: 1 741 573 |
| result, DDR4 | 22 440 token runs, every token equal to the reference, 1 354 354 – 1 354 863 cycles, 505 distinct |
| control | selftest 2 000 runs, 3 755 cycles; MNIST AF4 2 000 runs, 23 864 cycles; ResNet-18 AF4 300 runs, 10 016 402 cycles: all bit-exact, one cycle count each, equal to the model and to s4 |
| hash list | `f2_hw/s6a/SHA256SUMS` made on the instance (`make evidence-check`: 17 files match) |
| receipts | `receipts/s6a-prompt0.json` … `s6a-prompt7.json`, each checked in full (`verify-s6a-0.json` …; `make receipts-s6a`) |

### 1.4 The session of stage 22 (s6b): a new AFI, the 512-bit weight path

ADR-0032, options A + B + C8 + D. A new AFI, configuration `n16w`: eight weight rows per cycle into the
array (512-bit port and WBUF rows), the side row of a tile read under its first beat, ARGMAX over 16
logits per cycle. Vivado 2025.2, 5 018 s on an r6i.2xlarge, post-route WNS +0.001 ns and WHS +0.008 ns
at 250 MHz (the clock was not lowered). The same quantized model as s4, laid out for this configuration
(bundle `stories15M-n16w`). Summary: [f2_llm_s6b.md](../../benchmarks/results/f2_llm_s6b.md)
(`make f2-llm-s6b`); raw files: [f2_hw/s6b](../../benchmarks/results/f2_hw/s6b/).

| | s6b |
|---|---|
| AFI | `agfi-04d732518d1753a12` (`afi-0360a7612f3b463fd`), configuration `n16w`; created 2026-12-16 13:09:57 UTC, available 13:32:38 |
| instance | `i-0621b25f95505b8b4`, f2.6xlarge, us-east-1a, `ami-0ade775ce1137d8d3` (metadata service and CloudTrail) |
| launch → terminate (UTC) | 2026-12-16 13:33:33 → 13:52:34 (CloudTrail: [i-0621b25f95505b8b4.json](cloudtrail/i-0621b25f95505b8b4.json); `evidence/termination.json` agrees to the second) |
| minutes, cost | 19.0, $0.63 |
| CL clock against the host clock | 250.006 MHz (one 1 s probe in `sram_llm.json`) |
| host software commit | `c79da0e`, copied to the instance from a clean tree at the setup. `evidence/repo.txt` was written at the pull and lists 3 files changed on the laptop after the setup (the summary tool and two summaries); they were not on the instance |
| model image | SHA-256 `904416c340e88a6d…` (`sha256sum` on the instance, `session.log`), 13 889 536 bytes |
| result, on-chip memory | 26 520 token runs (8 prompts to the full context; 1 + 10 + 2 passes), every token equal to the integer reference, **all 471 198 cycles**, equal to the cycle model in all ten counters: 530.6 tokens per second of card time. In s4: 1 741 573 (143.5); in s6a: 1 353 362 (184.7) |
| result, DDR4 | 22 440 token runs, every token equal to the reference, 708 585 – 711 882 cycles, 2 241 distinct |
| control, on-chip memory | selftest 2 000 runs, 2 997 cycles (n16t: 3 755); MNIST AF4 2 000 runs, 18 126 cycles (n16t: 23 864): bit-exact, one cycle count each, equal to the model |
| control, ResNet-18 AF4 | **through the DDR4, not from the on-chip memory**: on n16w a scratchpad row of 16 bytes takes a 64-byte beat in memory, the image is 27.8 MB (14.1 MB on n16t) and does not fit 16 MiB. 300 runs, all bit-exact, 10 220 704 – 10 223 535 cycles, 272 distinct (n16t from the on-chip memory: 10 016 402) |
| hash list | `f2_hw/s6b/SHA256SUMS` made on the instance (`make evidence-check`: 17 files match) |
| receipts | `receipts/s6b-prompt0.json` … `s6b-prompt7.json`, each checked in full (`verify-s6b-0.json` …; `make receipts-s6b`) |

### 1.5 The session of stage 23 (s7): `n16w` rebuilt for timing

ADR-0033, step 1. The same configuration `n16w` and the same image and program as s6b; a new AFI
whose on-chip memory banks are eight columns with their own registered ports, placed and routed
0.12 ns tighter. Vivado 2025.2, 3 366 s on an r6i.2xlarge: slack +0.005 ns in the build's reports
(they include the 0.12 ns), **+0.125 ns at the plain 250 MHz clock** on every clock, hold +0.009 ns
(`fpga/aws_f2/build/scripts/analyze_routed.tcl` on the routed checkpoint; s6b's build: +0.001 ns).
The memory's timing contract is unchanged, so the cycle model is the one of s6b. Summary:
[f2_llm_s7.md](../../benchmarks/results/f2_llm_s7.md) (`make f2-llm-s7`); raw files:
[f2_hw/s7](../../benchmarks/results/f2_hw/s7/).

| | s7 |
|---|---|
| AFI | `agfi-056f9889c8ad24d17` (`afi-012a030ad73c41f4f`), configuration `n16w`; created 2026-12-16 22:28:44 UTC, available 22:51:41 |
| instance | `i-002b89d74b4fc2e48`, f2.6xlarge, us-east-1a, `ami-0ade775ce1137d8d3` (metadata service and CloudTrail) |
| launch → terminate (UTC) | 2026-12-16 22:52:07 → 23:11:46 (CloudTrail: [i-002b89d74b4fc2e48.json](cloudtrail/i-002b89d74b4fc2e48.json); `evidence/termination.json` agrees to the second) |
| minutes, cost | 19.7, $0.65 |
| CL clock against the host clock | 250.003 MHz (one 20 s probe, `session.log`) |
| host software commit | `6c69bd2`, copied to the instance from a clean tree at the setup (`evidence/repo.txt`: 0 modified files) |
| model image | SHA-256 `904416c340e88a6d…`, 13 889 536 bytes: the image of s6b |
| result, on-chip memory | 26 520 token runs (8 prompts to the full context; 1 + 10 + 2 passes), every token equal to the integer reference, **all 471 198 cycles**, equal to the cycle model in all ten counters: 530.6 tokens per second of card time, as in s6b |
| result, DDR4 | 22 440 token runs, every token equal to the reference, 708 988 – 712 108 cycles, 2 175 distinct |
| control, on-chip memory | selftest 2 000 runs, 2 997 cycles; MNIST AF4 2 000 runs, 18 126 cycles: bit-exact, one cycle count each, equal to the model |
| control, ResNet-18 AF4 | through the DDR4 (its image does not fit the on-chip memory of `n16w`; `n16t` is the configuration for CNNs): 300 runs, all bit-exact, 10 221 188 – 10 223 955 cycles, 273 distinct |
| hash list | `f2_hw/s7/SHA256SUMS` made on the instance (`make evidence-check`: 17 files match) |
| receipts | `receipts/s7-prompt0.json` … `s7-prompt7.json`, each checked in full (`verify-s7-0.json` …; `make receipts-s7`) |

### 1.6 The session of stage 23, step 2b (s8): stories42M on one card, `n16x`

ADR-0033, step 2b. Configuration `n16x`: 28 MiB of on-chip memory in 25 banks of UltraRAM and 3
of block RAM (802 UltraRAM blocks of the region's 864), the key / value memory in block RAM.
Vivado 2025.2, 1 h 34 min 37 s on an r6i.2xlarge; at the plain 250 MHz constraint
(`analyze_routed.tcl` on the routed checkpoint) **+0.128 ns on the main clock**, +0.041 ns on the
worst clock (the DDR4 controller's), hold +0.010 ns. Summary:
[f2_llm_s8.md](../../benchmarks/results/f2_llm_s8.md) (`make f2-llm-s8`); raw files:
[f2_hw/s8](../../benchmarks/results/f2_hw/s8/).

| | s8 |
|---|---|
| AFI | `agfi-0ff647d70d8be5bcb` (`afi-01a692908df11782a`), configuration `n16x`; created 2026-12-17 21:23:41 UTC, available 21:52:39 |
| instance | `i-00e8a27fe2e5d8534`, f2.6xlarge, us-east-1a, `ami-0ade775ce1137d8d3` (metadata service and CloudTrail) |
| launch → terminate (UTC) | 2026-12-17 21:53:57 → 22:17:12 (CloudTrail: [i-00e8a27fe2e5d8534.json](cloudtrail/i-00e8a27fe2e5d8534.json); `evidence/termination.json` agrees to a second) |
| minutes, cost | 23.2, $0.77 |
| CL clock against the host clock | 250.003 MHz (one 20 s probe, `session.log`) |
| host software commit | `2c0ff54`; `evidence/repo.txt` lists 2 entries, the modified summary script `benchmarks/f2_llm.py` and an untracked directory, neither among the files copied to the instance |
| model image | stories42M: SHA-256 `782120745bb4463c…`, 28 053 696 bytes; control stories15M: `904416c340e88a6d…`, the image of s6b and s7 |
| result, on-chip memory | 26 520 token runs (8 prompts to the full context; 1 + 10 + 2 passes), every token equal to the integer reference, **all 1 228 951 cycles**, equal to the cycle model in all ten counters: 203.4 tokens per second of card time |
| result, DDR4 | 22 440 token runs, every token equal to the reference, 1 788 433 – 1 793 222 cycles, 3 094 distinct |
| control, stories15M on the same bitstream | 6 120 token runs, every token equal to the reference, all 471 198 cycles, equal to the model (as in s6b and s7) |
| control, on-chip memory | selftest 2 000 runs, 2 997 cycles; MNIST AF4 2 000 runs, 17 923 cycles: bit-exact, one cycle count each, equal to the model |
| control, ResNet-18 AF4 | through the DDR4: 300 runs, all bit-exact, 10 190 485 – 10 193 868 cycles, 277 distinct |
| hash list | `f2_hw/s8/SHA256SUMS` made on the instance (`make evidence-check`: 19 files match) |
| receipts | `receipts/s8-prompt0.json` … `s8-prompt7.json`, each checked in full (`verify-s8-0.json` …; `make receipts-s8`) |

### 1.7 The GPU session of stage 23 (g2): stories42M

The GPU side of the stories42M comparison (ADR-0033, report
[gpu_vs_pulsar_s8.md](../../benchmarks/results/gpu_vs_pulsar_s8.md)). The protocol of g1 with another model.

| | g2 |
|---|---|
| instance | `i-0ead96160346451c6`, g5.xlarge (NVIDIA A10G, 23 028 MiB, driver 580.126.09), us-east-1a, on demand $1.006/h, the AMI and software of g1 (`env.json`) |
| launch → terminate (UTC) | 2026-12-17 23:02:50 → 2026-12-18 01:27:26 (CloudTrail [i-0ead96160346451c6.json](cloudtrail/i-0ead96160346451c6.json)) |
| minutes, cost | 144.6, $2.42 (instance) |
| model | stories42M.bin downloaded on the instance, SHA-256 `9f65a100…` checked against the file the PULSAR bundle was built from |
| modes | fp32 (128 runs, 905 s) and bf16 (128 runs, 1 099 s) complete; **int8 not measured**: the mode had not finished when the instance was terminated |
| context | the GPU ran every prompt to the model's context of 1 024 tokens, the card runs 256; p50 of a batch-1 step on the first 255 positions is 6.337 ms, on all positions 6.355 ms |
| host software | `benchmarks/gpu_llm.py` and `sw/` as committed in `0e4b5d7`; `evidence/repo.txt` was rewritten at the end of the session and names the later commit `ffeda81` |
| hash list | `SHA256SUMS.instance`, made on the instance before the copy (14 files) and checked here; `SHA256SUMS` of the stored files |
| raw files | [gpu_hw/g2](../../benchmarks/results/gpu_hw/g2/) |

## 2. What was not collected

- s1, s2: the instance's own metadata (id, AMI as the instance saw it), the host-software
  commit, `fpga-describe-local-image` as a file, hashes made on the instance.
- All sessions: the ONNX models that ran are not in the repository (`make models` builds
  them; `benchmarks/models/`). The cycle counts are compared with the cycle model of the
  program compiled in the session itself, so a rebuilt model tests the same claim.
- All sessions: power. There is no power reading of the FPGA on F2 that we used; no energy
  number in this project is measured on the card.

## 3. Check it yourself

### 3.1 The files have not changed (seconds, no AWS)

```bash
make evidence-check
```

It unpacks every session into a temporary directory and compares it with its hash list.
Expected: `s1 … 20 files match`, `s2 … 15 files match`, `s3 … 17 files match`, `s4 … 17 files match` (the s3 and s4
lists are the ones made on the instance). By hand for s3:

```bash
cd benchmarks/results/f2_hw/s3 && mkdir -p /tmp/s3/logs && cp -r evidence /tmp/s3/
for f in *.json.gz; do gunzip -c "$f" > "/tmp/s3/${f%.gz}"; done
gunzip -c session.log.gz > /tmp/s3/logs/session.log; gunzip -c steps.sh.gz > /tmp/s3/logs/steps.sh
cd /tmp/s3 && sha256sum -c "$OLDPWD/SHA256SUMS"
```

### 3.2 Every published number again from the raw files (no AWS, no FPGA)

```bash
make venv                       # Python 3.12 environment of the repository
make evidence-recompute CLOUD=0 # f2-hw, f2-bus, f2-det, f2-det16, f2-llm from benchmarks/results/f2_hw/
git diff --stat -- benchmarks/results docs/img
```

The four reports recompute the cycle model for every program and every DDR4 stall phase; on
a 32-core machine this takes tens of minutes (the project runs it on a cloud worker). The
summaries (`f2_hw.md`, `f2_bus.md`, `f2_det.md`, `f2_det16.md`, their `.json` and the figures)
must come out identical: an empty `git diff`. Checked in stage 16 on a 32-core cloud worker
(46 minutes): all four `.md` summaries and the figures came out byte for byte the same.

The s4 summary (`f2_llm.md`, `make f2-llm`) only counts the measured numbers; the cycle
model's number it compares with was computed before the session by `make bench-llm-f2` and
is stored in the raw files (field `predicted`) and in `llm_f2_stories15M.json`.

**Receipts of s4 (stage 19).** `docs/evidence/receipts/s4-prompt0.json` … `s4-prompt7.json`:
one receipt per prompt of s4 (first pass, on-chip memory) with the card's tokens and cycles
and the logit hashes of the golden machine on the same image (format and limits:
[../receipts.md](../receipts.md)). `verify-<k>.json` is the full check made when they were
written (all 255 token runs). Check one yourself, no FPGA:

```bash
pulsar verify docs/evidence/receipts/s4-prompt0.json --bundle benchmarks/results/llm_f2_bundle/stories15M --tokens 8
```

### 3.3 Repeat a session on your own F2

AFIs are private and regional (us-east-1). The owner has to add your AWS account to the load
permission of one AFI. **This has not been done**; the command, for the owner:

```bash
aws ec2 modify-fpga-image-attribute --region us-east-1 --fpga-image-id afi-064e1b9cc2ba5aa4d \
    --operation-type add --user-ids <YOUR_ACCOUNT_ID>
```

Then, in your account (an `f2.6xlarge` costs about $2 per hour on demand; the F instance quota
must allow 24 vCPU):

1. Launch an `f2.6xlarge` in us-east-1 from the FPGA Developer AMI (we used
   `ami-0ade775ce1137d8d3`, 1.19.3, Rocky 8.10).
2. On it: the AWS FPGA tools (`git clone -b f2 https://github.com/aws/aws-fpga`,
   `git checkout v2.4.0`, `source sdk_setup.sh`), this repository, Python 3.12:

   ```bash
   python3.12 -m venv .venv && .venv/bin/pip install 'numpy>=1.26' 'onnx>=1.16' && .venv/bin/pip install --no-deps -e .
   make models            # MNIST-CNN and ResNet-18 INT8 (needs torch; or copy them from a machine that has it)
   ```

3. Load and identify the AFI:

   ```bash
   sudo .venv/bin/pulsar-f2 --config n16v3 afi-load agfi-00861003f9dd3d63a
   sudo fpga-describe-local-image -S 0 -H          # expect: loaded, 0x10212415, 1d0f:f0aa
   ```

4. Run the stage-15 series (`scripts/f2_det16_session.sh` lists them all):

   ```bash
   F="sudo env PATH=$PATH .venv/bin/pulsar-f2 --config n16v3"
   $F --mem sram --wfmt AF4 bench resnet18 --runs 2000 --inputs 4 --probes --out sram_resnet18_af4.json
   $F --wfmt AF4 bench resnet18 --runs 2000 --inputs 4 --probes --out ddr_resnet18_af4.json
   $F --mem sram bench mnist --runs 5000 --probes --out sram_mnist.json
   ```

   In the on-chip mode (`--mem sram`) `pulsar-f2` exits with an error unless every run takes
   exactly the cycle count of the model, which it prints before the runs. Our number for
   ResNet-18 AF4 is 10,016,402; yours should be the same if your ResNet-18 compiles to the
   same program (expected: the cycle model does not read weight values; not checked with a
   rebuilt model).
5. Terminate the instance.

The same works for the older AFIs with `--config n16` (`agfi-0004fac1139abe576`, DDR4 only)
and `--config n16v2` (`agfi-09c0233d5eaca2723`, 1 MiB on-chip memory).

## 4. What is in this package and what is not

Checked in stage 16 (`grep` over every file of the package and the raw files): no access keys,
secret keys, session tokens, passwords, private keys, e-mail addresses or public IP
addresses. What it does contain, on purpose:

- the AWS account id that owns the AFIs (998493219292): it is needed to say whose AFI ran, and
  anyone given access to an AFI sees it anyway; AWS does not treat an account id as a secret;
- in `cloudtrail/`, only the event id, name, time and region, the instance id, type, image and
  zone and the state change; the user, access key id, source IP address, user agent, request
  id, client token and user data of the calls are dropped by `scripts/evidence_cloudtrail.sh`;
- instance ids, AMI ids, AFI ids, the private host name of the s3 instance inside the raw files
  (`ip-172-31-…`, a VPC-internal name; removing it would break the hashes) and the user name of
  the AMI (`rocky`) in command lines of the logs.
