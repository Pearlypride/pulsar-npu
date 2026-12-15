#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Record a command's terminal output as an asciinema v2 file (what the video replays).

  media/video/deep/record_cast.py OUT.cast -- make evidence-check

The command runs in a pseudo-terminal of 100 x 24; every chunk of output is stored with its time.
The header keeps the command line (asciinema's own recorder does not). The home directory is
replaced by "~" in the output.
"""
from __future__ import annotations

import json
import os
import pty
import select
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    out = Path(sys.argv[1])
    cmd = sys.argv[sys.argv.index("--") + 1:]
    home = str(Path.home())
    master, slave = pty.openpty()
    env = {**os.environ, "COLUMNS": "100", "LINES": "24", "TERM": "xterm-256color"}
    t0 = time.time()
    p = subprocess.Popen(cmd, stdin=slave, stdout=slave, stderr=slave, env=env, close_fds=True)
    os.close(slave)
    events = []
    while True:
        r, _, _ = select.select([master], [], [], 0.1)
        if r:
            try:
                b = os.read(master, 4096)
            except OSError:
                b = b""
            if not b:
                break
            events.append([round(time.time() - t0, 6), "o", b.decode(errors="replace").replace(home, "~")])
        elif p.poll() is not None:
            break
    p.wait()
    head = {"version": 2, "width": 100, "height": 24, "timestamp": int(t0), "command": " ".join(cmd),
            "env": {"TERM": "xterm-256color"}}
    out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in [head] + events) + "\n")
    print(f"{out}: {len(events)} events, {events[-1][0] if events else 0:.1f} s, exit {p.returncode}")
    sys.exit(p.returncode)


if __name__ == "__main__":
    main()
