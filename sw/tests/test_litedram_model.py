# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Pure-Python checks of the LiteDRAM model (pulsar.perf.litedram, ADR-0019). The
cycle-exactness itself is checked against the generated RTL in
sim/board_ddr3/test_litedram_model.py (lock-step) and sim/board_ddr3 (whole board)."""
import pytest

from pulsar.compiler.backend import compile_network
from pulsar.compiler.predict import litedram_phases, predict
from pulsar.compiler.testnets import random_net
from pulsar.config import PulsarConfig
from pulsar.perf import litedram as ld
from pulsar.perf.axi_mem import AxiMasterSignals, MemTiming

import numpy as np


def _single_read(m: ld.LiteDramAxi, addr: int, limit: int = 200) -> int:
    """Cycles from ARVALID (accepted at once on an idle port) to the first R beat."""
    o = m.outputs()
    assert o.arready
    m.edge(AxiMasterSignals(arvalid=True, araddr=addr, arlen=0, rready=True))
    for c in range(1, limit):
        if m.outputs().rvalid:
            m.edge(AxiMasterSignals(rready=True))
            return c
        m.edge(AxiMasterSignals(rready=True))
    raise AssertionError("no read data")


def test_refresh_period():
    m = ld.idle_at(100)
    for _ in range(10 * ld.T_REFI // 2):
        m.edge(AxiMasterSignals())
    assert m.refreshes == 10


def test_idle_at_phases():
    with pytest.raises(ValueError):
        ld.idle_at(ld.T_REFI)
    m0, m1 = ld.idle_at(0), ld.idle_at(1)
    assert m0.ref_count == ld.T_REFI - 1 and m0.ref_req == 1      # reload cycle
    assert m1.ref_count == ld.T_REFI - 2 and m1.rf == ld.RF_WAIT
    assert all(not b.opened for b in m0.banks)


def test_row_hit_faster_than_miss():
    """Second read to the open row is faster than one to another row of the same bank."""
    m = ld.idle_at(300)
    first = _single_read(m, 0x10000)               # bank closed: ACT
    hit = _single_read(m, 0x10010)
    miss = _single_read(m, 0x10000 + (1 << 14))    # same bank, next row: PRE + ACT
    assert hit < first <= miss
    assert miss - hit >= 3


def test_read_reservation_limits_outstanding_beats():
    """At most 16 read beats outstanding: a 32-beat burst followed by another AR waits."""
    m = ld.idle_at(300)
    m.edge(AxiMasterSignals(arvalid=True, araddr=0, arlen=31))       # rready low
    waited = 0
    for _ in range(200):
        o = m.outputs()
        m.edge(AxiMasterSignals(arvalid=True, araddr=0x1000, arlen=0))
        if o.arready:
            break
        waited += 1
    assert waited > 0 and m.r_lvl == ld.AXI_BUF


def test_predictions_between_ideal_and_bound():
    """Self-test-like network: the exact model over a few phases lies between the ideal
    memory and the wcet bound of the calibrated model (ADR-0018)."""
    from pulsar.perf.axi_mem import QMTECH_DDR3
    cfg = PulsarConfig(n=8, axi_w=128)
    cm = compile_network(random_net(np.random.default_rng(3), name="t"), cfg)
    cyc = litedram_phases(cm, [0, 200, 400, 600], workers=1)
    ideal = predict(cm, QMTECH_DDR3.ideal()).total_cycles
    bound = predict(cm, QMTECH_DDR3.wcet()).total_cycles
    assert all(ideal < c <= bound for c in cyc), (ideal, cyc, bound)
    # deterministic: the same start state gives the same cycles
    assert predict(cm, ld.idle_at(200)).total_cycles == cyc[1]
    # the DetAxiMem path is unchanged by the AXI ready handling (arready always 1)
    assert predict(cm, MemTiming()).total_cycles > 0
