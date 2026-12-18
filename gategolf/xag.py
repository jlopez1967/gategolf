"""XOR-AND graph (XAG) with complemented edges and structural hashing.

A *literal* is ``2*node + complement``. Node 0 is constant 0, so literal 0 is
FALSE and literal 1 is TRUE. AND / XOR constructors apply constant folding,
idempotence and complement rules, and hash-cons identical gates, so simply
re-building a netlist through an XAG already removes trivial redundancy.
"""

from __future__ import annotations

from .netlist import Netlist


class XAG:
    __slots__ = ("nodes", "inputs", "_strash")

    def __init__(self, n_inputs: int = 0):
        self.nodes: list = [("const",)]
        self.inputs: list = []
        self._strash: dict = {}
        for _ in range(n_inputs):
            self.add_input()

    # -- construction -------------------------------------------------------
    def add_input(self) -> int:
        self.nodes.append(("in", len(self.inputs)))
        lit = 2 * (len(self.nodes) - 1)
        self.inputs.append(lit)
        return lit

    def AND(self, a: int, b: int) -> int:
        if a > b:
            a, b = b, a
        if a == 0:
            return 0
        if a == 1:
            return b
        if a == b:
            return a
        if a ^ 1 == b:
            return 0
        key = ("and", a, b)
        node = self._strash.get(key)
        if node is None:
            self.nodes.append(key)
            node = len(self.nodes) - 1
            self._strash[key] = node
        return 2 * node

    def XOR(self, a: int, b: int) -> int:
        c = (a ^ b) & 1
        a &= ~1
        b &= ~1
        if a > b:
            a, b = b, a
        if a == 0:
            return b ^ c
        if a == b:
            return c
        key = ("xor", a, b)
        node = self._strash.get(key)
        if node is None:
            self.nodes.append(key)
            node = len(self.nodes) - 1
            self._strash[key] = node
        return 2 * node ^ c

    @staticmethod
    def NOT(a: int) -> int:
        return a ^ 1

    def OR(self, a: int, b: int) -> int:
        return self.AND(a ^ 1, b ^ 1) ^ 1

    def MUX(self, s: int, if0: int, if1: int) -> int:
        return self.XOR(if0, self.AND(s, self.XOR(if0, if1)))

    def XORN(self, lits) -> int:
        acc = 0
        for x in lits:
            acc = self.XOR(acc, x)
        return acc

    def ANDN(self, lits) -> int:
        acc = 1
        for x in lits:
            acc = self.AND(acc, x)
        return acc

    # -- analysis -----------------------------------------------------------
    def reachable(self, out_lits) -> list:
        """Sorted list of gate node ids reachable from the given literals."""
        seen = set()
        stack = [l >> 1 for l in out_lits]
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            nd = self.nodes[n]
            if nd[0] in ("and", "xor"):
                stack.append(nd[1] >> 1)
                stack.append(nd[2] >> 1)
        return sorted(n for n in seen if self.nodes[n][0] in ("and", "xor"))

    def count(self, out_lits) -> tuple:
        live = self.reachable(out_lits)
        ands = sum(1 for n in live if self.nodes[n][0] == "and")
        return ands, len(live) - ands

    def simulate(self, input_words, ones: int, out_lits) -> list:
        val = [0] * len(self.nodes)
        for i, lit in enumerate(self.inputs):
            val[lit >> 1] = input_words[i]
        for n in self.reachable(out_lits):
            op, a, b = self.nodes[n]
            va = val[a >> 1] ^ (ones if a & 1 else 0)
            vb = val[b >> 1] ^ (ones if b & 1 else 0)
            val[n] = (va & vb) if op == "and" else (va ^ vb)
        return [val[l >> 1] ^ (ones if l & 1 else 0) for l in out_lits]


# ---------------------------------------------------------------------------
# Netlist <-> XAG
# ---------------------------------------------------------------------------


def xag_from_netlist(nl: Netlist):
    """Return (xag, {output_name: literal})."""
    g = XAG(nl.n_inputs)
    sig = {name: g.inputs[i] for i, name in enumerate(nl.inputs)}
    sig["const0"] = 0
    sig["const1"] = 1
    for op, out, args, value in nl.gates:
        a = sig[args[0]] if len(args) > 0 else None
        b = sig[args[1]] if len(args) > 1 else None
        if op == "and":
            r = g.AND(a, b)
        elif op == "xor":
            r = g.XOR(a, b)
        elif op == "not":
            r = a ^ 1
        elif op == "or":
            r = g.OR(a, b)
        elif op == "xnor":
            r = g.XOR(a, b) ^ 1
        elif op == "andnot":
            r = g.AND(a, b ^ 1)
        elif op == "nand":
            r = g.AND(a, b) ^ 1
        elif op == "nor":
            r = g.AND(a ^ 1, b ^ 1)
        elif op == "ornot":
            r = g.OR(a, b ^ 1)
        elif op == "mux":
            r = g.MUX(sig[args[2]], a, b)
        elif op in ("pos", "alias"):
            r = a
        elif op == "const":
            r = 1 if value else 0
        else:  # pragma: no cover
            raise ValueError(op)
        sig[out] = r
    return g, {name: sig[s] for name, s in nl.outputs}


def xag_to_netlist(g: XAG, input_names, outputs) -> Netlist:
    """outputs: list of (name, literal). Emits and/andnot/nor + xor/xnor gates;
    NOT gates only appear on complemented outputs."""
    names = {}
    for i, lit in enumerate(g.inputs):
        names[lit >> 1] = input_names[i]
    gates = []
    for n in g.reachable([l for _, l in outputs]):
        op, a, b = g.nodes[n]
        na, nb = names[a >> 1], names[b >> 1]
        out = f"n{n}"
        if op == "xor":
            gates.append(("xnor" if (a ^ b) & 1 else "xor", out, (na, nb), None))
        else:
            ca, cb = a & 1, b & 1
            if not ca and not cb:
                gates.append(("and", out, (na, nb), None))
            elif not ca and cb:
                gates.append(("andnot", out, (na, nb), None))
            elif ca and not cb:
                gates.append(("andnot", out, (nb, na), None))
            else:
                gates.append(("nor", out, (na, nb), None))
        names[n] = out
    outs = []
    for oname, lit in outputs:
        node = lit >> 1
        if node == 0:
            sig = f"__c{lit & 1}_{oname}"
            gates.append(("const", sig, (), lit & 1))
        elif lit & 1:
            sig = f"__not_{oname}"
            gates.append(("not", sig, (names[node],), None))
        else:
            sig = names[node]
        outs.append((oname, sig))
    return Netlist(list(input_names), gates, outs)
