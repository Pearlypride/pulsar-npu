# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""The evidence package of the F2 sessions (docs/evidence/): check the hashes of the raw files.

  benchmarks/evidence.py check
      every session in benchmarks/results/f2_hw/: unpack the stored files into a temporary
      directory and compare them with the session's hash list
  benchmarks/evidence.py sums s1 s2
      write SHA256SUMS.published for sessions that have no list made on the instance

Two kinds of list, and they prove different things:
  SHA256SUMS            made ON THE INSTANCE before the copy (stage 15 on, scripts/f2_run.sh
                        pull): the stored files are byte for byte what the card's host wrote.
  SHA256SUMS.published  made in stage 16 from the files as stored in the repository (sessions
                        s1, s2, which had no evidence collection). It shows that a file has not
                        changed since it was published, NOT that it equals the card's output.

Nothing here needs AWS or the card; it runs in seconds anywhere.
"""
from __future__ import annotations

import gzip
import hashlib
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HW = ROOT / "benchmarks" / "results" / "f2_hw"


def unpack(session: Path, out: Path) -> None:
    """The stored session as the instance had it: results at the top, logs in logs/,
    evidence/ as it is."""
    (out / "logs").mkdir(parents=True, exist_ok=True)
    for z in sorted(session.glob("*.gz")):
        name = z.name[:-3]
        dst = out / name if name.endswith(".json") else out / "logs" / name
        dst.write_bytes(gzip.decompress(z.read_bytes()))
    ev = session / "evidence"
    if ev.is_dir():
        for f in sorted(ev.iterdir()):
            (out / "evidence").mkdir(exist_ok=True)
            (out / "evidence" / f.name).write_bytes(f.read_bytes())


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_list(lst: Path, base: Path) -> tuple[int, list[str]]:
    ok, bad = 0, []
    for line in lst.read_text().splitlines():
        if not line.strip():
            continue
        h, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        f = base / name
        if not f.exists():
            bad.append(f"{name}: missing")
        elif sha(f) != h:
            bad.append(f"{name}: hash differs")
        else:
            ok += 1
    return ok, bad


def check() -> int:
    rc = 0
    for s in sorted(p for p in HW.iterdir() if p.is_dir()):
        with tempfile.TemporaryDirectory() as t:
            unpack(s, Path(t))
            for lst, what in ((s / "SHA256SUMS", "made on the instance"),
                              (s / "SHA256SUMS.published", "made on the published files")):
                if not lst.exists():
                    continue
                ok, bad = check_list(lst, Path(t))
                print(f"{s.name}: {lst.name} ({what}): {ok} files match"
                      + (f", {len(bad)} do not: {'; '.join(bad)}" if bad else ""))
                rc |= bool(bad)
        if not (s / "SHA256SUMS").exists() and not (s / "SHA256SUMS.published").exists():
            print(f"{s.name}: no hash list")
            rc = 1
    # stage 20: session s5 is stored unpacked, byte for byte, in docs/evidence/s5
    s5 = ROOT / "docs" / "evidence" / "s5"
    for lst, what in ((s5 / "SHA256SUMS", "made on the instance"),
                      (s5 / "SHA256SUMS.after-termination", "made here after the termination")):
        ok, bad = check_list(lst, s5)
        print(f"s5: {lst.name} ({what}): {ok} files match" + (f", {len(bad)} do not: {'; '.join(bad)}" if bad else ""))
        rc |= bool(bad) or ok == 0
    return rc


def sums(names: list[str]) -> None:
    for n in names:
        s = HW / n
        with tempfile.TemporaryDirectory() as t:
            unpack(s, Path(t))
            files = sorted(p.relative_to(t) for p in Path(t).rglob("*") if p.is_file())
            (s / "SHA256SUMS.published").write_text(
                "".join(f"{sha(Path(t) / f)}  ./{f}\n" for f in files))
        print(f"{n}: SHA256SUMS.published, {len(files)} files")


def main() -> int:
    a = sys.argv[1:]
    if a[:1] == ["check"]:
        return check()
    if a[:1] == ["sums"] and len(a) > 1:
        sums(a[1:])
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
