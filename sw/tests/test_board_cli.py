# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""`pulsar-board` end to end over a pseudo-terminal: a thread plays the board, parsing
the byte stream exactly like pulsar_loader.sv (command byte, fixed argument count,
W payload) and executing START with the golden machine + cycle model."""
from __future__ import annotations

import os
import struct
import threading
import tty
from pathlib import Path

import pytest

from pulsar.board import cli
from pulsar.board import protocol as p
from pulsar.board import session as s

from test_board_protocol import FakeLoader

NARGS = {b"P": 0, b"E": 1, b"W": 8, b"R": 8, b"C": 5, b"c": 1}


class PtyBoard(threading.Thread):
    def __init__(self, loader: FakeLoader):
        super().__init__(daemon=True)
        self.loader = loader
        self.master, slave = os.openpty()
        tty.setraw(slave)
        self.port = os.ttyname(slave)
        self.slave = slave

    def _read(self, n: int) -> bytes:
        out = b""
        while len(out) < n:
            out += os.read(self.master, n - len(out))
        return out

    def run(self):
        while True:
            op = self._read(1)
            if op not in NARGS:
                os.write(self.master, b"?")
                continue
            args = self._read(NARGS[op])
            tx = op + args
            if op == b"W":
                tx += self._read(struct.unpack("<II", args)[1])
            rx_len = {b"P": 8, b"E": 1, b"W": 1, b"C": 1, b"c": 4}.get(op)
            if op == b"R":
                rx_len = struct.unpack("<II", args)[1]
            os.write(self.master, self.loader.do(p.Cmd(tx, rx_len)))


@pytest.fixture(params=[12])
def board(request):
    spec = s.BOARD_SPECS[request.param]
    b = PtyBoard(FakeLoader(spec))
    b.start()
    yield b


def _install(board, net):
    cm = s.compile_for(board.loader.spec, s.board_network(net, cli.ROOT))
    board.loader.words, board.loader.program = cm.words, cm.program


@pytest.mark.parametrize("board", [12, 8], indirect=True)
def test_cli_ping_echo_selftest(board, capsys):
    _install(board, "selftest")
    assert cli.main(["--port", board.port, "ping"]) == 0
    assert cli.main(["--port", board.port, "echo", "--count", "32"]) == 0
    assert cli.main(["--port", board.port, "selftest", "--inputs", "2"]) == 0
    out = capsys.readouterr().out
    assert f"N = {board.loader.spec.cfg.n}" in out and "SELFTEST PASSED" in out and "EXACT" in out
    # second run: the network is recognised as already loaded
    assert cli.main(["--port", board.port, "selftest", "--inputs", "1"]) == 0
    assert "already in board memory" in capsys.readouterr().out


@pytest.mark.skipif(not (cli.ROOT / "benchmarks/models/mnist_cnn_int8.onnx").exists()
                    or not cli.MNIST_IMAGES.exists(), reason="MNIST model / data not built")
def test_cli_run_mnist(board, capsys):
    _install(board, "mnist")
    assert cli.main(["--port", board.port, "run", "mnist", "--image", "0"]) == 0
    out = capsys.readouterr().out
    assert "class: 7 (label 7)" in out and "EXACT" in out, out
