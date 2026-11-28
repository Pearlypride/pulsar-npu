#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Claude Code PostToolUse hook: one line per tool call into .lab/claude_actions.jsonl
for the Lab tab (pulsar-lab). Records only the action type and its path / command:
never file contents, tool output or web queries; secrets-looking tokens are masked."""
import json
import os
import re
import sys
import time

SECRET = [re.compile(r"(?i)\b(token|secret|passw(or)?d|api[_-]?key|authorization|bearer)\b\s*[=:]?\s*\S+"),
          re.compile(r"\bAKIA[0-9A-Z]{16}\b"), re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
          re.compile(r"\b[A-Za-z0-9+/_-]{40,}={0,2}")]


def mask(s: str) -> str:
    for r in SECRET:
        s = r.sub("***", s)
    return s


def main() -> None:
    try:
        ev = json.load(sys.stdin)
    except ValueError:
        return
    root = os.environ.get("CLAUDE_PROJECT_DIR") or ev.get("cwd") or os.getcwd()
    tool = ev.get("tool_name", "?")
    inp = ev.get("tool_input") or {}
    target = ""
    path = inp.get("file_path") or inp.get("notebook_path") or inp.get("path")
    if path:
        target = os.path.relpath(path, root) if os.path.isabs(path) else path
    elif tool == "Bash":
        cmd = (inp.get("command") or "").strip().splitlines()
        target = mask((inp.get("description") or "") + (" | " if inp.get("description") else "")
                      + (cmd[0] if cmd else ""))
    elif tool in ("Grep", "Glob"):
        target = mask(inp.get("pattern", ""))
    elif tool in ("Agent", "Task"):
        target = inp.get("description", "")
    elif tool == "WebFetch":
        m = re.match(r"https?://([^/]+)", inp.get("url", ""))
        target = m.group(1) if m else ""
    line = {"ts": round(time.time(), 2), "tool": tool, "target": target[:240],
            "session": (ev.get("session_id") or "")[:8]}
    out = os.path.join(root, ".lab", "claude_actions.jsonl")
    try:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "a") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    except OSError:
        pass


if __name__ == "__main__":
    main()
