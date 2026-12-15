#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Clean a `make ci` log for publication: no AWS account number, IAM user, IP or host name.

  media/video/deep/clean_log.py build/ci_stage21.log media/video/deep/evidence/ci.log

Removed: the cloud-worker lines that name the IAM user or the account (the CloudWatch warning),
12-digit account numbers, IPv4 addresses and EC2 host names. The header of the output names
the SHA-256 of the raw log and what was done, so the cleaning can be checked against it.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

RULES = [
    (re.compile(r"arn:aws:iam::\d{12}:\S+"), "<removed: IAM ARN>"),
    (re.compile(r"\b\d{12}\b"), "<removed: account>"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "<removed: IP>"),
    (re.compile(r"\bip-\d+-\d+-\d+-\d+(?:\.[\w.-]+)?"), "<removed: host>"),
    (re.compile(r"\bi-[0-9a-f]{8,17}\b"), "<removed: worker instance>"),
]
DROP = re.compile(r"PutMetricAlarm|AccessDenied|user/")


def clean(text: str) -> tuple[str, int]:
    out, dropped = [], 0
    for ln in text.splitlines():
        if DROP.search(ln):
            dropped += 1
            continue
        for rx, rep in RULES:
            ln = rx.sub(rep, ln)
        out.append(ln)
    return "\n".join(out) + "\n", dropped


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    raw = src.read_bytes()
    body, dropped = clean(raw.decode(errors="replace"))
    head = (f"# `make ci` log of stage 21 (cloud worker), cleaned for publication by media/video/deep/clean_log.py\n"
            f"# SHA-256 of the raw log: {hashlib.sha256(raw).hexdigest()}\n"
            f"# {dropped} line(s) dropped (they name the IAM user); account numbers, IPs, host names and the "
            f"worker's instance id replaced\n")
    dst.write_text(head + body)
    print(f"{dst}: {len(body.splitlines())} lines, {dropped} dropped")


if __name__ == "__main__":
    main()
