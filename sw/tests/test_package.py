# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Stage 0 smoke test: the Python package and its subpackages import cleanly."""
import importlib

import pytest

SUBPACKAGES = ["pulsar", "pulsar.golden", "pulsar.isa", "pulsar.compiler", "pulsar.perf"]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_import(name):
    mod = importlib.import_module(name)
    assert mod.__doc__, f"{name} must carry a module docstring describing its role"


def test_version():
    import pulsar

    assert pulsar.__version__.count(".") == 2
