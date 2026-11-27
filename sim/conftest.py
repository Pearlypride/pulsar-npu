# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Make ``simlib`` importable from every testbench directory.

cocotb's runner forwards pytest's ``sys.path`` to the simulator's Python as
PYTHONPATH, so this also makes it importable inside the simulation.
"""
import sys
from pathlib import Path

_SIM_DIR = str(Path(__file__).resolve().parent)
if _SIM_DIR not in sys.path:
    sys.path.insert(0, _SIM_DIR)
