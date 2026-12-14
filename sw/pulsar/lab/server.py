# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""pulsar-lab: the Lab tab, a local live view of PULSAR development (stage 7b).

Run `pulsar-lab` (or `make lab`) and open http://127.0.0.1:8770. Bound to localhost only;
standard library only. A watcher thread re-reads the project's files every second
(cheap: every parser is cached by file mtime / size) and pushes the sections that
changed to every browser over a WebSocket (RFC 6455, text frames). The browser can
subscribe to one log (live tail). Sources: files on disk and /proc, no network.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import queue
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .collect import Collector

STATIC = Path(__file__).parent / "static"
IMG_TYPES = {".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
             ".webp": "image/webp"}
_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
SECTIONS = ("machine", "jobs", "pipelines", "logs", "builds", "tests", "model_vs_rtl", "ci",
            "metrics", "actions", "timeline", "evolution", "openlane", "cloud", "live", "showcase")


class Hub:
    """Latest snapshot + connected WebSocket clients (one queue each)."""

    def __init__(self, collector: Collector, period: float = 1.0):
        self.c, self.period = collector, period
        self.lock = threading.Lock()
        self.state: dict = {}
        self.enc: dict[str, str] = {}
        self.clients: set = set()
        self.version = 0

    def run(self) -> None:
        while True:
            t0 = time.time()
            try:
                snap = self.c.snapshot()
            except Exception as e:  # keep serving; report the error to the page
                snap = {"error": f"{type(e).__name__}: {e}"}
            changed = {}
            with self.lock:
                for k, v in snap.items():
                    s = json.dumps(v, default=str)
                    if self.enc.get(k) != s:
                        self.enc[k], self.state[k] = s, v
                        changed[k] = v
                clients = list(self.clients)
            if changed:
                self.version += 1
                msg = json.dumps({"type": "update", "sections": changed}, default=str)
                for q in clients:
                    q.put(msg)
            for q in clients:                       # live log tails
                q.put(("tick",))
            time.sleep(max(0.2, self.period - (time.time() - t0)))

    def full(self) -> str:
        with self.lock:
            return json.dumps({"type": "update", "sections": self.state}, default=str)


def _ws_send(sock: socket.socket, text: str) -> None:
    data = text.encode()
    n = len(data)
    head = bytes([0x81]) + (bytes([n]) if n < 126 else
                           bytes([126]) + struct.pack(">H", n) if n < 65536 else
                           bytes([127]) + struct.pack(">Q", n))
    sock.sendall(head + data)


def _ws_recv(sock: socket.socket) -> str | None:
    """One client frame (clients always mask); None on close."""
    def exact(k):
        buf = b""
        while len(buf) < k:
            chunk = sock.recv(k - len(buf))
            if not chunk:
                raise ConnectionError
            buf += chunk
        return buf
    b1, b2 = exact(2)
    op, n = b1 & 0x0F, b2 & 0x7F
    if n == 126:
        n = struct.unpack(">H", exact(2))[0]
    elif n == 127:
        n = struct.unpack(">Q", exact(8))[0]
    mask = exact(4) if b2 & 0x80 else b"\0\0\0\0"
    payload = bytes(c ^ mask[i % 4] for i, c in enumerate(exact(n)))
    if op == 0x8:
        return None
    return payload.decode("utf-8", "replace") if op == 0x1 else ""


def bench_api(hub: Hub, what: str, q: dict):
    """Virtual bench (stage 7c): VCD waves, AXI decode, clocks, test runner."""
    from . import bench as B
    root = hub.c.root
    if not hasattr(hub, "runner"):
        hub.runner = B.Runner(root)
    if what == "run":
        return hub.runner.start(q.get("test", ""))
    if what == "tests":
        return hub.runner.status()
    vcd = B.latest_vcd(root)
    if vcd is None:
        return {"error": "нет VCD: запустите тест стенда (RTL N=4 + VCD)", "error_key": "no_vcd"}
    v = B.parse_vcd(vcd)
    if what == "info":
        sigs = [{"name": k, "width": x["width"]} for k, x in sorted(v["signals"].items())
                if k.count(".") <= 1]
        fpga = [{"build": b["name"], "fmax": (b.get("report") or {}).get("fmax")} for b in
                hub.c.builds() if (b.get("report") or {}).get("fmax")]
        clk = B.clock(v)
        return {"vcd": str(vcd.relative_to(root)), "mtime": vcd.stat().st_mtime, "signals": sigs,
                "end": v["end"], "timescale_ps": v["timescale_ps"],
                "clock": {k: clk.get(k) for k in ("name", "mhz", "period")}, "fpga": fpga}
    if what == "waves":
        names = [n for n in q.get("names", "").split(",") if n]
        t0 = int(q["t0"]) if q.get("t0") else None
        t1 = int(q["t1"]) if q.get("t1") else None
        return B.waves(v, names, t0, t1)
    if what == "axi":
        return B.axi(v)
    return {"error": "unknown"}


def make_handler(hub: Hub):
    class Handler(BaseHTTPRequestHandler):
        server_version = "pulsar-lab"

        def log_message(self, *args):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj) -> None:
            self._send(200, json.dumps(obj, default=str).encode(), "application/json")

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/ws":
                return self._websocket()
            if u.path in ("/", "/index.html"):
                return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path.startswith("/static/"):
                f = (STATIC / u.path[len("/static/"):]).resolve()
                if not str(f).startswith(str(STATIC.resolve())) or not f.is_file():
                    return self._send(404, b"not found", "text/plain")
                ctype = {".js": "text/javascript", ".css": "text/css", ".json": "application/json",
                         ".html": "text/html; charset=utf-8"}.get(f.suffix, "application/octet-stream")
                return self._send(200, f.read_bytes(), ctype)
            if u.path.startswith("/docs/img/"):     # the report's figures, for the investor deck
                base = (hub.c.root / "docs" / "img").resolve()
                f = (base / u.path[len("/docs/img/"):]).resolve()
                ctype = IMG_TYPES.get(f.suffix.lower())
                if not f.is_relative_to(base) or not f.is_file() or not ctype:
                    return self._send(404, b"not found", "text/plain")
                return self._send(200, f.read_bytes(), ctype)
            if u.path == "/api/state":
                return self._send(200, hub.full().encode(), "application/json")
            if u.path == "/api/log":
                return self._json(hub.c.log_tail(q.get("path", ""), int(q.get("n", 300))))
            if u.path in ("/api/silicon/geom", "/api/silicon/tile"):   # deep-zoom GDS viewer
                from . import silicon_tiles as St
                code, body, ctype, hdr = St.handle(hub.c.root, u.path.rsplit("/", 1)[1], q)
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                for k, v in hdr.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)
                return
            if u.path.startswith("/api/silicon/"):
                from . import silicon as Si
                what, root = u.path[len("/api/silicon/"):], hub.c.root
                if what == "runs":
                    rs = Si.runs(root)
                    return self._json({"runs": rs, "metrics": {r["path"]: Si.metrics(root / r["path"])
                                                                for r in rs if r["done"]}})
                run = (root / q.get("run", "")).resolve()
                if not str(run).startswith(str(root / "asic")) or not run.is_dir():
                    return self._json({"error": "no such run"})
                if what == "layers":
                    L = Si.gds_layers(run)
                    return self._json({k: v for k, v in L.items() if k != "layers"} |
                                      {"layers": [{"name": n, **{k: x for k, x in L["layers"][n].items() if k != "png"}}
                                                  for n, _l, _r in Si.LAYERS if n in L.get("layers", {})]})
                if what == "layer":
                    L = Si.gds_layers(run)
                    img = L.get("layers", {}).get(q.get("name", ""), {}).get("png")
                    return self._send(200, img, "image/png") if img else self._send(404, b"", "text/plain")
                if what == "steps":
                    out = []
                    for st in Si.steps(run):
                        fr = Si.step_frame(run, st["dir"])
                        out.append({**st, "die_um": fr.get("die_um"), "counts": fr.get("counts"),
                                    "wire_counts": fr.get("wire_counts"), "wires": list(fr.get("wires", {}))})
                    return self._json(out)
                if what == "stepimg":
                    fr = Si.step_frame(run, q.get("dir", ""))
                    kind, name = (q.get("kind", "cells:logic").split(":") + [""])[:2]
                    img = fr.get(kind, {}).get(name)
                    return self._send(200, img, "image/png") if img else self._send(404, b"", "text/plain")
                return self._json({"error": "unknown"})
            if u.path in ("/api/receipt/verify", "/api/receipt/job"):   # stage 19: check a receipt
                from . import receipts as Rc
                return self._json(Rc.start(hub.c.root, q) if u.path.endswith("verify") else Rc.job(q))
            if u.path.startswith("/api/bench/"):
                return self._json(bench_api(hub, u.path[len("/api/bench/"):], q))
            if u.path == "/api/layers":
                from .layers import layers
                d = (hub.c.root / q.get("build", "")).resolve()
                if not str(d).startswith(str(hub.c.root / "build" / "fpga")) or not d.is_dir():
                    return self._json({"error": "no such build"})
                return self._json(layers(d))
            if u.path == "/api/frame":
                return self._json(hub.c.frame(q.get("build", ""), q.get("name", "")))
            self._send(404, b"not found", "text/plain")

        def _websocket(self):
            key = self.headers.get("Sec-WebSocket-Key")
            if not key or self.headers.get("Upgrade", "").lower() != "websocket":
                return self._send(400, b"websocket only", "text/plain")
            accept = base64.b64encode(hashlib.sha1((key + _GUID).encode()).digest()).decode()
            self.send_response(101)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", accept)
            self.end_headers()
            sock = self.connection
            q: queue.Queue = queue.Queue()
            sub = {"log": None, "mtime": None}
            chip: dict = {"stream": None}

            def chip_cmd(m: dict) -> None:
                """Chip 3D tab: start / stop a stream, give credit (chunks), change res."""
                from . import chipsim
                cmd, st = m.get("cmd"), chip["stream"]
                if cmd == "start":
                    if st:
                        st.cancel.set()
                    if m.get("config") not in chipsim.CONFIGS or m.get("net") not in ("mnist", "resnet18", "selftest"):
                        q.put(json.dumps({"type": "chip_error", "error": "unknown config / net"}))
                        return
                    p = chipsim.StreamParams(config=m["config"], net=m["net"],
                                             rate=max(0.001, float(m.get("rate", 1000))),
                                             images=max(1, min(10_000, int(m.get("images", 20)))),
                                             res=max(1, int(m.get("res", 1))))
                    st = chipsim.Stream(p, lambda d: q.put(json.dumps(d, default=str)))
                    chip["stream"] = st
                    threading.Thread(target=st.run, daemon=True).start()
                elif cmd == "credit" and st:
                    for _ in range(max(0, min(512, int(m.get("n", 1))))):
                        st.credit.release()
                elif cmd == "res" and st:
                    st.res_override.append(max(1, int(m.get("res", 1))))
                elif cmd == "stop" and st:
                    st.cancel.set()
                    chip["stream"] = None

            def reader():
                try:
                    while True:
                        msg = _ws_recv(sock)
                        if msg is None:
                            break
                        try:
                            m = json.loads(msg) if msg else {}
                        except ValueError:
                            continue
                        if "log" in m:
                            sub["log"], sub["mtime"] = m["log"], None
                            q.put(("tick",))
                        if "chip" in m:
                            chip_cmd(m["chip"])
                        if m.get("configs"):
                            from . import chipsim
                            q.put(json.dumps({"type": "chip_configs", "configs": [
                                {"key": c.key, "label": c.label, "note": c.note}
                                for c in chipsim.CONFIGS.values()] + chipsim.FUTURE}))
                except (ConnectionError, OSError):
                    pass
                q.put(None)
            threading.Thread(target=reader, daemon=True).start()
            with hub.lock:
                hub.clients.add(q)
            try:
                _ws_send(sock, hub.full())
                while True:
                    item = q.get()
                    if item is None:
                        break
                    if isinstance(item, tuple):          # tick: push the subscribed log
                        if sub["log"]:
                            t = hub.c.log_tail(sub["log"], 300)
                            if t.get("mtime") != sub["mtime"]:
                                sub["mtime"] = t.get("mtime")
                                _ws_send(sock, json.dumps({"type": "log", **t}))
                        continue
                    _ws_send(sock, item)
            except OSError:
                pass
            finally:
                if chip["stream"]:
                    chip["stream"].cancel.set()
                with hub.lock:
                    hub.clients.discard(q)
            self.close_connection = True

    return Handler


def serve(root: Path, host: str = "127.0.0.1", port: int = 8770, period: float = 1.0,
          synth: bool = True):
    col = Collector(root)
    col.live_synth = synth          # Live mode: background Yosys on RTL changes
    hub = Hub(col, period)
    threading.Thread(target=hub.run, daemon=True).start()
    if synth:      # Evolution: Yosys resources of every commit, in the background
        from .evolution import Evolution
        hub.stop = threading.Event()
        threading.Thread(target=Evolution(root).worker, args=(hub.stop,), daemon=True).start()
    httpd = ThreadingHTTPServer((host, port), make_handler(hub))
    httpd.daemon_threads = True
    return httpd, hub


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pulsar-lab", description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[3]),
                    help="PULSAR checkout (default: this package's repository)")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default localhost only)")
    ap.add_argument("--no-synth", action="store_true",
                    help="no background Yosys (Evolution resources, Live block sizes)")
    a = ap.parse_args(argv)
    httpd, _ = serve(Path(a.root), a.host, a.port, synth=not a.no_synth)
    print(f"PULSAR Lab: http://{a.host}:{httpd.server_address[1]}/  (Ctrl+C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
