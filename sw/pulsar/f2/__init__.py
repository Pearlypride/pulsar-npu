# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""PULSAR on AWS EC2 F2 (VU47P, Small Shell): configurations, host sequences, devices.

  spec      the F2 configurations (n16: N = 16 at 250 MHz, the main one; n32: N = 32)
  session   host command sequences (generators): probe, DDR wait, clock measurement,
            load, inference; the same code runs on an F2 instance (device.Mmio), in the
            RTL simulation of the whole CL (sim/aws_f2) and against a Python model of the
            card (device.ModelCard)
  device    the backends; pulsar-f2 (cli) is the command line
"""
