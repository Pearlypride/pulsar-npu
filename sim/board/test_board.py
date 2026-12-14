# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Board top (fpga/qmtech_xc7a100t/pulsar_qmtech_top.sv) driven through its UART pins
with the host protocol of sw/pulsar/board — the same wrapper that goes into the
bitstream, with the PLL replaced by fpga/sim/pulsar_clkgen.sv.

The network (everything except the input) is preloaded into the block RAM through a
simulation backdoor (+PULSAR_MEMH), which stands for `pulsar-board load`; inputs,
CSR accesses and outputs go over the UART bit by bit. Every inference must return the
golden output tensor and all 10 performance counters equal to the cycle-exact
prediction for the board memory timing.

cocotb tests:
  link        ping (ID, N), echo, unknown command, byte-wise memory write/read-back
  inference   two inputs: output tensor and counters vs golden / prediction
"""
from __future__ import annotations

import os

import cocotb
import numpy as np
import pytest
from cocotb.clock import Clock
from cocotb.queue import Queue
from cocotb.triggers import ClockCycles, FallingEdge, Timer, with_timeout

import simlib
from pulsar.board import protocol as p
from pulsar.board import session as s

CLK_NS = 10
# Simulation UART: 8 clock cycles per bit (PLL_DIV 125 -> "8 MHz" core clock at 1 Mbaud;
# the sim clock model passes the testbench clock through); the board uses 115200 baud.
SIM_PARAMS = {"PLL_DIV": 125, "BAUD": 1000000, "POR_BITS": 4}
SIM_UART_DIV = 8


class Uart:
    def __init__(self, dut, div):
        self.dut, self.bit = dut, div * CLK_NS
        self.rx = Queue()
        dut.uart_rx_i.value = 1
        cocotb.start_soon(self._monitor())

    async def _monitor(self):
        tx = self.dut.uart_tx_o
        while True:
            await FallingEdge(tx)
            await Timer(self.bit * 3 // 2, unit="ns")
            v = 0
            for i in range(8):
                v |= int(tx.value) << i
                await Timer(self.bit, unit="ns")
            assert int(tx.value) == 1, "UART stop bit"
            self.rx.put_nowait(v)

    async def send(self, data: bytes):
        pin = self.dut.uart_rx_i
        for b in data:
            for bit in [0] + [(b >> i) & 1 for i in range(8)] + [1]:
                pin.value = bit
                await Timer(self.bit, unit="ns")

    async def do(self, cmd: p.Cmd) -> bytes:
        await self.send(cmd.tx)
        out = bytearray()
        for _ in range(cmd.rx_len):
            out.append(await with_timeout(self.rx.get(), 200 * self.bit, "ns"))
        return bytes(out)

    async def execute(self, seq):
        try:
            cmd = next(seq)
            while True:
                cmd = seq.send(await self.do(cmd))
        except StopIteration as stop:
            return stop.value


async def start(dut) -> Uart:
    Clock(dut.sys_clk_i, CLK_NS, unit="ns").start()
    dut.key_n_i.value = 1
    dut.uart_rx_i.value = 1
    # Listen only after reset: the TX line is undefined before it (randomized state).
    # 4 edges of PLL lock (fpga/sim/pulsar_clkgen.sv), 3 of key sync, 2^POR_BITS + 1 of POR
    await ClockCycles(dut.sys_clk_i, 2 ** SIM_PARAMS["POR_BITS"] + 16)
    return Uart(dut, SIM_UART_DIV)


def spec_n() -> int:
    return int(os.environ.get("BOARD_N", "8"))


def model():
    spec = s.BOARD_SPECS[int(os.environ.get("BOARD_N", "8"))]
    cm = s.compile_for(spec, s.board_network(os.environ["BOARD_NET"], simlib.ROOT))
    return spec, cm


@cocotb.test()
async def link(dut):
    uart = await start(dut)
    info = await uart.execute(s.check_link(8))
    assert info["n"] == simlib.param("N", 8) == spec_n()
    assert await uart.do(p.Cmd(b"x", 1)) == b"?"
    spec, cm = model()
    rng = np.random.default_rng(simlib.seed_from_env())
    base = cm.dram.top + 3                                  # unaligned, beyond the network
    data = rng.integers(0, 256, 61, np.uint8).tobytes()
    await uart.execute(s.write_mem(base, data))
    assert await uart.execute(s.read_mem(base - 2, len(data) + 4)) == \
        bytes(2) + data + bytes(2)                          # neighbours untouched (zeros)


@cocotb.test()
async def inference(dut):
    uart = await start(dut)
    spec, cm = model()
    rng = np.random.default_rng(simlib.seed_from_env())
    x = cm.net.input
    for k in range(2):
        xq = rng.integers(-128, 128, (x.h, x.w, x.c))
        exp = s.expected(spec, cm, xq)
        res = await uart.execute(s.infer(cm, xq))
        errs = s.compare(res, exp)
        dut._log.info("input %d: %d cycles measured, %d predicted; class %d", k,
                      res["cycles"], exp["counters"]["cycles"], int(res["y"].argmax()))
        assert not errs, "; ".join(errs)


@pytest.mark.parametrize("net,n", [("selftest", 8), ("mnist", 8), ("selftest", 12)])
def test_board(net, n, tmp_path):
    if net == "mnist" and not (simlib.ROOT / "benchmarks" / "models" / "mnist_cnn_int8.onnx").exists():
        pytest.skip("MNIST model not built (benchmarks/models/mnist_cnn.py)")
    os.environ["BOARD_NET"], os.environ["BOARD_N"] = net, str(n)
    spec, cm = model()
    words = spec.mem_bytes // spec.cfg.beat_bytes
    memh = tmp_path / "mem.hex"
    memh.write_text(s.memh(cm.dram.data, spec.cfg.beat_bytes, words))
    simlib.run("pulsar_qmtech_top", "test_board", {**SIM_PARAMS, **s.top_params(spec)},
               block=f"board-{net}-n{n}",
               filelist=simlib.ROOT / "fpga" / "qmtech_xc7a100t" / "board_sim.f",
               extra_env={"BOARD_NET": net, "BOARD_N": str(n)},
               plusargs=[f"+PULSAR_MEMH={memh}"])
