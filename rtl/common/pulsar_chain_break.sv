// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_chain_break — a wire inside a hierarchy boundary that synthesis keeps even
// when flattening (keep_hierarchy). Used to stop DSP cascade inference across it
// (pulsar_systolic_array DSP_CHAIN). Functionally q_o = d_i.

(* keep_hierarchy *)
module pulsar_chain_break #(
    parameter int unsigned WIDTH = 32
) (
    input  logic [WIDTH-1:0] d_i,
    output logic [WIDTH-1:0] q_o
);
  assign q_o = d_i;
endmodule
