"""GateGolf — a Bittensor subnet for verifiable Boolean / GF(2) circuit minimization.

Miners compete to produce the cheapest *functionally exact* implementation of a
Boolean function (two-level XOR-aware covers) or a multi-output GF(2) circuit
(XOR-AND graphs, where AND gates are the expensive resource in ZK / FHE / MPC).
Validators verify every answer exactly and cheaply on CPU, then reward the
cheapest valid answers.
"""

__version__ = "0.1.0"

# Bump when the wire format or scoring rules change in a non-backward-compatible way.
SPEC_VERSION = 1
