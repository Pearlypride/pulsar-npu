# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""UART protocol of fpga/common/pulsar_loader.sv (little-endian fields).

Every command is ``Cmd(tx, rx_len)``: the bytes to send and the exact number of reply
bytes, so the same encoders serve the serial-port ``Board`` here and the cocotb
board testbench (sim/board), which drives the identical RTL top.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

CSR_CTRL, CSR_STATUS, CSR_PROG, CSR_ID, CSR_CNT0 = 0x00, 0x04, 0x08, 0x0C, 0x10
COUNTERS = ("cycles", "array_rows", "array_wait_data", "array_wait_drain", "array_starve",
            "dma_busy", "dma_wait_sync", "insns", "prologue", "array_wait_data_steady")
MAGIC = b"PLSR"


@dataclass(frozen=True)
class Cmd:
    tx: bytes
    rx_len: int


def ping() -> Cmd:
    return Cmd(b"P", 8)


def echo(b: int) -> Cmd:
    return Cmd(bytes([ord("E"), b & 0xFF]), 1)


def mem_write(addr: int, data: bytes) -> Cmd:
    return Cmd(b"W" + struct.pack("<II", addr, len(data)) + bytes(data), 1)


def mem_read(addr: int, n: int) -> Cmd:
    return Cmd(b"R" + struct.pack("<II", addr, n), n)


def csr_write(reg: int, value: int) -> Cmd:
    return Cmd(b"C" + struct.pack("<BI", reg, value & 0xFFFFFFFF), 1)


def csr_read(reg: int) -> Cmd:
    return Cmd(b"c" + bytes([reg]), 4)


def ext_write(addr: int, value: int) -> Cmd:
    """Extended CSR space (phase B: LiteDRAM CSRs), 32-bit address."""
    return Cmd(b"X" + struct.pack("<II", addr, value & 0xFFFFFFFF), 1)


def ext_read(addr: int) -> Cmd:
    return Cmd(b"x" + struct.pack("<I", addr), 4)


@dataclass(frozen=True)
class Wait:
    """Not a command: the executor waits ``seconds`` of board time (a simulation
    executor may skip it when the UART latency already covers it)."""
    seconds: float


def parse_ping(rx: bytes) -> dict:
    if rx[:4] != MAGIC:
        raise IOError(f"bad ping reply {rx!r}")
    ident = struct.unpack("<I", rx[4:8])[0]
    if ident >> 16 != 0x5053:
        raise IOError(f"bad PULSAR ID 0x{ident:08x}")
    return {"id": ident, "version": (ident >> 8) & 0xFF, "n": ident & 0xFF}


def u32(rx: bytes) -> int:
    return struct.unpack("<I", rx)[0]


def ack(rx: bytes) -> None:
    if rx != b"K":
        raise IOError(f"expected 'K', got {rx!r}")


class Board:
    """PULSAR board over a serial port (pyserial); runs the command sequences of
    pulsar.board.session."""

    def __init__(self, port: str, baud: int = 115200, timeout: float = 3.0):
        import serial  # pyserial; imported here so the encoders need no serial port

        self.ser = serial.serial_for_url(port, baud, timeout=timeout)
        self.ser.reset_input_buffer()

    def close(self) -> None:
        self.ser.close()

    def do(self, cmd: Cmd) -> bytes:
        if isinstance(cmd, Wait):
            import time
            time.sleep(cmd.seconds)
            return b""
        self.ser.write(cmd.tx)
        rx = self.ser.read(cmd.rx_len)
        if len(rx) != cmd.rx_len:
            raise TimeoutError(f"reply {len(rx)}/{cmd.rx_len} bytes to {cmd.tx[:1]!r} "
                               "(no answer: check wiring, baud rate, bitstream)")
        return rx

    def execute(self, seq):
        """Drive a session generator (yields Cmd, receives the reply) to completion."""
        try:
            cmd = next(seq)
            while True:
                cmd = seq.send(self.do(cmd))
        except StopIteration as stop:
            return stop.value
