"""Multi-output GF(2) circuits in the ``exactor-netlist-v1`` JSON format.

Wire format (same as exactor-core-v128-netlist / yosys-exactor)::

    {"format": "exactor-netlist-v1",
     "inputs": ["a0", "a1", ...],
     "gates":  [{"op": "and", "out": "n1", "a": "a0", "b": "a1"}, ...],
     "outputs": [{"name": "y0", "signal": "n1"}, ...]}

Ops: ``not pos alias and or xor xnor nand nor andnot ornot mux const``.
``andnot(a,b) = a & ~b``, ``ornot(a,b) = a | ~b``, ``mux(a,b,s) = s ? b : a``.
Signals ``const0`` / ``const1`` are always available.

Gates must be listed in topological order (operands defined before use);
this makes validation linear-time and rules out cycles by construction.

Equivalence is checked *exhaustively* with bit-parallel simulation: every wire
holds a 2^k-bit truth-table chunk as a Python int, so a 20-input circuit with
thousands of gates is verified in well under a second on one CPU core.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

UNARY = {"not", "pos", "alias"}
BINARY = {"and", "or", "xor", "xnor", "nand", "nor", "andnot", "ornot"}
TERNARY = {"mux"}
NULLARY = {"const"}
ALL_OPS = UNARY | BINARY | TERNARY | NULLARY

AND_LIKE = {"and", "or", "nand", "nor", "andnot", "ornot", "mux"}
XOR_LIKE = {"xor", "xnor"}

MAX_EXHAUSTIVE_INPUTS = 20
CHUNK_BITS = 16

CIRCUIT_COST_MODELS = ("mc", "gates")


class NetlistError(ValueError):
    pass


@dataclass
class Netlist:
    inputs: list          # [name]
    gates: list           # [(op, out, args tuple, value)]
    outputs: list         # [(name, signal)]

    @property
    def n_inputs(self) -> int:
        return len(self.inputs)

    def to_wire(self) -> dict:
        gates = []
        for op, out, args, value in self.gates:
            g = {"op": op, "out": out}
            if op == "const":
                g["value"] = int(value)
            elif op in UNARY:
                g["a"] = args[0]
            elif op in BINARY:
                g["a"], g["b"] = args
            elif op == "mux":
                g["a"], g["b"], g["s"] = args
            gates.append(g)
        return {
            "format": "exactor-netlist-v1",
            "inputs": list(self.inputs),
            "gates": gates,
            "outputs": [{"name": n, "signal": s} for n, s in self.outputs],
        }


def parse_netlist(d: dict, max_gates: int = 200_000) -> Netlist:
    if not isinstance(d, dict):
        raise NetlistError("netlist must be an object")
    fmt = d.get("format", "exactor-netlist-v1")
    if fmt != "exactor-netlist-v1":
        raise NetlistError(f"unsupported format {fmt!r}")
    inputs = d.get("inputs")
    if not isinstance(inputs, list) or not all(isinstance(x, str) for x in inputs):
        raise NetlistError("inputs must be a list of strings")
    if len(set(inputs)) != len(inputs):
        raise NetlistError("duplicate input names")
    defined = set(inputs) | {"const0", "const1"}
    if len(defined) != len(inputs) + 2:
        raise NetlistError("inputs may not be named const0/const1")
    raw_gates = d.get("gates", []) or []
    if not isinstance(raw_gates, list):
        raise NetlistError("gates must be a list")
    if len(raw_gates) > max_gates:
        raise NetlistError(f"too many gates ({len(raw_gates)} > {max_gates})")
    gates = []
    for i, g in enumerate(raw_gates):
        if not isinstance(g, dict):
            raise NetlistError(f"gate {i} is not an object")
        op = str(g.get("op", "")).lower()
        out = g.get("out")
        if op not in ALL_OPS:
            raise NetlistError(f"gate {i}: unknown op {op!r}")
        if not isinstance(out, str) or not out:
            raise NetlistError(f"gate {i}: missing out")
        if out in defined:
            raise NetlistError(f"gate {i}: signal {out!r} redefined")
        if op == "const":
            v = g.get("value")
            if v not in (0, 1):
                raise NetlistError(f"gate {i}: const value must be 0/1")
            args = ()
            value = int(v)
        else:
            keys = ("a",) if op in UNARY else ("a", "b") if op in BINARY else ("a", "b", "s")
            args = tuple(g.get(k) for k in keys)
            for a in args:
                if not isinstance(a, str) or a not in defined:
                    raise NetlistError(f"gate {i}: operand {a!r} undefined (gates must be topologically ordered)")
            value = None
        gates.append((op, out, args, value))
        defined.add(out)
    raw_outs = d.get("outputs")
    if not isinstance(raw_outs, list) or not raw_outs:
        raise NetlistError("outputs must be a non-empty list")
    outputs = []
    names = set()
    for o in raw_outs:
        if not isinstance(o, dict):
            raise NetlistError("output entries must be objects")
        n, s = o.get("name"), o.get("signal")
        if not isinstance(n, str) or n in names:
            raise NetlistError(f"bad/duplicate output name {n!r}")
        if not isinstance(s, str) or s not in defined:
            raise NetlistError(f"output {n!r}: undefined signal {s!r}")
        names.add(n)
        outputs.append((n, s))
    return Netlist(list(inputs), gates, outputs)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def simulate(nl: Netlist, input_words: dict, ones: int) -> dict:
    """Bit-parallel simulation. Returns {output_name: word}."""
    v = dict(input_words)
    v["const0"] = 0
    v["const1"] = ones
    for op, out, args, value in nl.gates:
        if op == "and":
            r = v[args[0]] & v[args[1]]
        elif op == "xor":
            r = v[args[0]] ^ v[args[1]]
        elif op == "not":
            r = v[args[0]] ^ ones
        elif op == "or":
            r = v[args[0]] | v[args[1]]
        elif op == "xnor":
            r = v[args[0]] ^ v[args[1]] ^ ones
        elif op == "andnot":
            r = v[args[0]] & (v[args[1]] ^ ones)
        elif op == "nand":
            r = (v[args[0]] & v[args[1]]) ^ ones
        elif op == "nor":
            r = (v[args[0]] | v[args[1]]) ^ ones
        elif op == "ornot":
            r = v[args[0]] | (v[args[1]] ^ ones)
        elif op == "mux":
            a, b, s = v[args[0]], v[args[1]], v[args[2]]
            r = a ^ (s & (a ^ b))
        elif op in ("pos", "alias"):
            r = v[args[0]]
        elif op == "const":
            r = ones if value else 0
        else:  # pragma: no cover - guarded by parse
            raise NetlistError(op)
        v[out] = r
    return {name: v[sig] for name, sig in nl.outputs}


def _pattern(i: int, k: int) -> int:
    """Truth-table column of variable i over 2^k rows (row r has bit i of r)."""
    length = 1 << k
    period = 1 << (i + 1)
    block = ((1 << (1 << i)) - 1) << (1 << i)
    rep = ((1 << length) - 1) // ((1 << period) - 1)
    return block * rep


def truth_tables(nl: Netlist) -> dict:
    """Full truth tables (one int of 2^n bits per output). n <= 20."""
    n = nl.n_inputs
    if n > MAX_EXHAUSTIVE_INPUTS:
        raise NetlistError("too many inputs for full truth tables")
    words = {name: _pattern(i, n) for i, name in enumerate(nl.inputs)}
    return simulate(nl, words, (1 << (1 << n)) - 1)


@dataclass
class EquivResult:
    ok: bool
    reason: str = ""
    counterexample: Optional[dict] = None


def check_equivalence(ref: Netlist, cand: Netlist) -> EquivResult:
    if set(ref.inputs) != set(cand.inputs):
        return EquivResult(False, "input names differ from task")
    if {n for n, _ in ref.outputs} != {n for n, _ in cand.outputs}:
        return EquivResult(False, "output names differ from task")
    n = ref.n_inputs
    if n > MAX_EXHAUSTIVE_INPUTS:
        return EquivResult(False, f"exhaustive check limited to {MAX_EXHAUSTIVE_INPUTS} inputs")
    k = min(n, CHUNK_BITS)
    ones = (1 << (1 << k)) - 1
    low = {name: _pattern(i, k) for i, name in enumerate(ref.inputs[:k])}
    for chunk in range(1 << (n - k)):
        words = dict(low)
        for j, name in enumerate(ref.inputs[k:]):
            words[name] = ones if (chunk >> j) & 1 else 0
        a = simulate(ref, words, ones)
        b = simulate(cand, words, ones)
        for name, wa in a.items():
            diff = wa ^ b[name]
            if diff:
                row = ((diff & -diff).bit_length() - 1) | (chunk << k)
                cex = {nm: (row >> i) & 1 for i, nm in enumerate(ref.inputs)}
                return EquivResult(False, f"output {name!r} differs", cex)
    return EquivResult(True, "exhaustively equivalent")


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------


def live_gates(nl: Netlist) -> list:
    """Gates in the transitive fan-in of the outputs (dead logic is free)."""
    producer = {out: (op, args) for op, out, args, _ in nl.gates}
    live = set()
    stack = [s for _, s in nl.outputs]
    while stack:
        s = stack.pop()
        if s in live or s not in producer:
            continue
        live.add(s)
        stack.extend(producer[s][1])
    return [g for g in nl.gates if g[1] in live]


def gate_stats(nl: Netlist) -> dict:
    g = live_gates(nl)
    ands = sum(1 for op, *_ in g if op in AND_LIKE)
    xors = sum(1 for op, *_ in g if op in XOR_LIKE)
    nots = sum(1 for op, *_ in g if op == "not")
    return {"and": ands, "xor": xors, "not": nots, "live_gates": len(g), "total_gates": len(nl.gates)}


def netlist_cost(nl: Netlist, model: str) -> float:
    """* ``mc``    — multiplicative complexity (AND-like gates; XOR/NOT free) with a
                     1e-3 XOR tie-breaker. The cost that matters for ZK proving,
                     FHE bootstrapping and MPC communication.
    * ``gates`` — total 2-input gate count (mux = 3), inverters free: hardware area proxy.
    """
    s = gate_stats(nl)
    if model == "mc":
        return float(s["and"]) + 1e-3 * s["xor"]
    if model == "gates":
        muxes = sum(1 for op, *_ in live_gates(nl) if op == "mux")
        return float(s["and"] + s["xor"] + 2 * muxes)
    raise ValueError(f"unknown circuit cost model {model!r}")
