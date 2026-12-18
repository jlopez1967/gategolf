"""Deterministic task generators.

Every task is a pure function of a 64-bit seed, so any third party can
re-generate and audit what a validator asked and how it scored.

Most families are *planted*: the generator knows a compact hidden solution
(rule cubes, an MC-optimal adder, a compact XAG...) and then publishes only a
bloated / sampled view of it. The planted cost is an upper bound on the optimum
and is used for telemetry ("gap to planted"), never revealed to miners.
"""

from __future__ import annotations

import random
from typing import Callable, Optional

from .cover import Cube, enumerate_cube
from .netlist import Netlist, _pattern, netlist_cost
from .tasks import Task, make_circuit_task, make_cover_task
from .xag import xag_from_netlist, xag_to_netlist


# ---------------------------------------------------------------------------
# Literal netlist builder (no hashing: generators *want* redundancy)
# ---------------------------------------------------------------------------


class NB:
    def __init__(self, inputs, prefix: str = "w"):
        self.inputs = list(inputs)
        self.gates: list = []
        self._k = 0
        self._prefix = prefix

    def g(self, op, *args, value=None, out=None):
        if out is None:
            self._k += 1
            out = f"{self._prefix}{self._k}"
        self.gates.append((op, out, tuple(args), value))
        return out

    def AND(self, a, b): return self.g("and", a, b)
    def OR(self, a, b): return self.g("or", a, b)
    def XOR(self, a, b): return self.g("xor", a, b)
    def NOT(self, a): return self.g("not", a)

    def xor_many(self, sigs):
        sigs = list(sigs)
        if not sigs:
            return "const0"
        acc = sigs[0]
        for s in sigs[1:]:
            acc = self.XOR(acc, s)
        return acc

    def and_many(self, sigs):
        sigs = list(sigs)
        if not sigs:
            return "const1"
        acc = sigs[0]
        for s in sigs[1:]:
            acc = self.AND(acc, s)
        return acc

    def netlist(self, outputs) -> Netlist:
        return Netlist(self.inputs, self.gates, list(outputs))


# ---------------------------------------------------------------------------
# Equivalence-preserving bloat
# ---------------------------------------------------------------------------


def bloat(nl: Netlist, rng: random.Random, intensity: float = 0.5) -> Netlist:
    """Rewrite gates into functionally identical but more expensive forms.

    Mixes rewrites that structural hashing undoes (cheap to recover) with ones
    that need functional reasoning (XOR→AND/OR expansion, absorption, Shannon
    splits), so miners are rewarded for real optimization, not parsing.
    """
    out = NB(nl.inputs, prefix=f"b{rng.getrandbits(24):06x}_")
    pool = list(nl.inputs)
    for op, name, args, value in nl.gates:
        r = rng.random()
        if op == "xor" and r < intensity:
            a, b = args
            if rng.random() < 0.5:   # (a|b) & ~(a&b)
                t1 = out.g("or", a, b)
                t2 = out.g("nand", a, b)
                out.g("and", t1, t2, out=name)
            else:                     # (a&~b) | (~a&b)
                t1 = out.g("andnot", a, b)
                t2 = out.g("andnot", b, a)
                out.g("or", t1, t2, out=name)
        elif op == "and" and r < intensity * 0.6:
            a, b = args
            s = rng.choice(pool)
            choice = rng.random()
            if choice < 0.4:          # Shannon split on a random signal
                t = out.g("and", a, b)
                u = out.g("and", t, s)
                v = out.g("andnot", t, s)
                out.g("xor", u, v, out=name)
            elif choice < 0.7:        # absorption: x | (x & s)
                t = out.g("and", a, b)
                u = out.g("and", t, s)
                out.g("or", t, u, out=name)
            else:                     # De Morgan disguise
                na = out.g("not", a)
                nb = out.g("not", b)
                out.g("nor", na, nb, out=name)
        elif op == "not" and r < intensity * 0.3:
            out.g("nand", args[0], args[0], out=name)
        else:
            out.g(op, *args, value=value, out=name)
        pool.append(name)
    return Netlist(nl.inputs, out.gates, nl.outputs)


def compact(nl: Netlist) -> Netlist:
    g, outs = xag_from_netlist(nl)
    return xag_to_netlist(g, nl.inputs, [(n, outs[n]) for n, _ in nl.outputs])


def _shuffle_inputs(nl: Netlist, rng: random.Random) -> Netlist:
    """Present inputs in a random order with neutral names (anti-lookup)."""
    order = list(range(len(nl.inputs)))
    rng.shuffle(order)
    rename = {nl.inputs[j]: f"x{i}" for i, j in enumerate(order)}
    inputs = [f"x{i}" for i in range(len(order))]

    def rn(s):
        return rename.get(s, s)

    gates = [(op, out, tuple(rn(a) for a in args), v) for op, out, args, v in nl.gates]
    return Netlist(inputs, gates, [(n, rn(s)) for n, s in nl.outputs])


# ---------------------------------------------------------------------------
# Arithmetic circuits (ZK-relevant: adders/comparators dominate SHA/range proofs)
# ---------------------------------------------------------------------------


def _full_adder(b: NB, x, y, c, smart: bool):
    s = b.XOR(b.XOR(x, y), c)
    if smart:  # MAJ with one AND: ((x^c)&(y^c))^c
        carry = b.XOR(b.AND(b.XOR(x, c), b.XOR(y, c)), c)
    else:
        carry = b.OR(b.OR(b.AND(x, y), b.AND(x, c)), b.AND(y, c))
    return s, carry


def _half_adder(b: NB, x, y):
    return b.XOR(x, y), b.AND(x, y)


def build_adder(k: int, smart: bool) -> Netlist:
    ins = [f"a{i}" for i in range(k)] + [f"b{i}" for i in range(k)]
    b = NB(ins)
    s, c = _half_adder(b, "a0", "b0")
    outs = [("s0", s)]
    for i in range(1, k):
        s, c = _full_adder(b, f"a{i}", f"b{i}", c, smart)
        outs.append((f"s{i}", s))
    outs.append((f"s{k}", c))
    return b.netlist(outs)


def _compress_columns(b: NB, cols: list, smart: bool) -> list:
    """Column (Dadda-like) reduction; returns one bit per column."""
    width = len(cols)
    i = 0
    while i < width:
        col = cols[i]
        while len(col) > 1:
            if len(col) >= 3:
                x, y, z = col.pop(0), col.pop(0), col.pop(0)
                s, c = _full_adder(b, x, y, z, smart)
            else:
                x, y = col.pop(0), col.pop(0)
                s, c = _half_adder(b, x, y)
            col.append(s)
            if i + 1 >= width:
                cols.append([])
                width += 1
            cols[i + 1].append(c)
        i += 1
    return [c[0] if c else "const0" for c in cols]


def build_multiplier(k: int, smart: bool) -> Netlist:
    ins = [f"a{i}" for i in range(k)] + [f"b{i}" for i in range(k)]
    b = NB(ins)
    cols = [[] for _ in range(2 * k)]
    for i in range(k):
        for j in range(k):
            cols[i + j].append(b.AND(f"a{i}", f"b{j}"))
    bits = _compress_columns(b, cols, smart)[: 2 * k]
    return b.netlist([(f"p{i}", s) for i, s in enumerate(bits)])


def build_popcount(m: int, smart: bool) -> Netlist:
    ins = [f"x{i}" for i in range(m)]
    b = NB(ins)
    width = m.bit_length()
    cols = [list(ins)] + [[] for _ in range(width - 1)]
    bits = _compress_columns(b, cols, smart)[:width]
    return b.netlist([(f"c{i}", s) for i, s in enumerate(bits)])


def build_less_than(k: int, smart: bool) -> Netlist:
    ins = [f"a{i}" for i in range(k)] + [f"b{i}" for i in range(k)]
    b = NB(ins)
    if smart:  # borrow chain of a-b: borrow' = MAJ(~a, b, borrow)
        borrow = b.g("andnot", "b0", "a0")
        for i in range(1, k):
            na = b.NOT(f"a{i}")
            borrow = b.XOR(b.AND(b.XOR(na, borrow), b.XOR(f"b{i}", borrow)), borrow)
    else:
        borrow = b.g("andnot", "b0", "a0")
        for i in range(1, k):
            lt = b.g("andnot", f"b{i}", f"a{i}")
            eq = b.g("xnor", f"a{i}", f"b{i}")
            borrow = b.OR(lt, b.AND(eq, borrow))
    return b.netlist([("lt", borrow)])


# ---------------------------------------------------------------------------
# S-boxes and Keccak chi (classic multiplicative-complexity benchmarks)
# ---------------------------------------------------------------------------

PRESENT_SBOX = [0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD, 0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2]


def aes_sbox() -> list:
    def mul(a, b):
        r = 0
        while b:
            if b & 1:
                r ^= a
            a = ((a << 1) ^ 0x11B) if a & 0x80 else a << 1
            b >>= 1
        return r

    inv = [0] * 256
    for a in range(1, 256):
        for b in range(1, 256):
            if mul(a, b) == 1:
                inv[a] = b
                break
    out = []
    for x in range(256):
        b = inv[x]
        s = b
        for r in range(1, 5):
            s ^= ((b << r) | (b >> (8 - r))) & 0xFF
        out.append(s ^ 0x63)
    return out


def chi_table() -> list:
    t = []
    for x in range(32):
        y = 0
        for i in range(5):
            xi = x >> i & 1
            x1 = x >> ((i + 1) % 5) & 1
            x2 = x >> ((i + 2) % 5) & 1
            y |= (xi ^ ((x1 ^ 1) & x2)) << i
        t.append(y)
    return t


def anf(tt: int, n: int) -> int:
    """Möbius transform of a 2^n-bit truth table; bit m set ⇔ monomial m present."""
    full = (1 << (1 << n)) - 1
    for i in range(n):
        lo = full ^ _pattern(i, n)  # rows whose bit i is 0
        tt ^= (tt & lo) << (1 << i)
    return tt


def build_from_table(table: list, n_in: int, n_out: int) -> Netlist:
    """Naive ANF realization: every monomial built with its own AND chain."""
    ins = [f"x{i}" for i in range(n_in)]
    b = NB(ins)
    outs = []
    for o in range(n_out):
        tt = 0
        for x, y in enumerate(table):
            if y >> o & 1:
                tt |= 1 << x
        coeffs = anf(tt, n_in)
        terms = []
        m = 0
        while coeffs >> m:
            if coeffs >> m & 1:
                vars_ = [ins[i] for i in range(n_in) if m >> i & 1]
                terms.append(b.and_many(vars_) if vars_ else "const1")
            m += 1
        outs.append((f"y{o}", b.xor_many(terms)))
    return b.netlist(outs)


def npn_table(table: list, n_in: int, n_out: int, rng: random.Random) -> list:
    perm_in = list(range(n_in))
    rng.shuffle(perm_in)
    neg_in = rng.getrandbits(n_in)
    perm_out = list(range(n_out))
    rng.shuffle(perm_out)
    neg_out = rng.getrandbits(n_out)
    out = [0] * (1 << n_in)
    for x in range(1 << n_in):
        xx = 0
        for i in range(n_in):
            if (x ^ neg_in) >> i & 1:
                xx |= 1 << perm_in[i]
        y = table[xx]
        yy = 0
        for i in range(n_out):
            if y >> perm_out[i] & 1:
                yy |= 1 << i
        out[x] = yy ^ neg_out
    return out


# ---------------------------------------------------------------------------
# Random compact XAGs (planted) for the obfuscated family
# ---------------------------------------------------------------------------


def random_compact(rng: random.Random, n_in: int, n_and: int, n_out: int) -> Netlist:
    ins = [f"x{i}" for i in range(n_in)]
    b = NB(ins)
    pool = list(ins)
    ands = 0
    while ands < n_and:
        a, c = rng.sample(pool[-max(6, len(pool) // 2):], 2)
        if rng.random() < 0.55:
            x = b.XOR(a, rng.choice(pool))
            pool.append(x)
            a = x
        op = rng.choice(["and", "and", "andnot", "or"])
        pool.append(b.g(op, a, c))
        ands += 1
    outs = []
    tail = pool[-(n_out * 3):]
    for o in range(n_out):
        s = b.XOR(rng.choice(tail), rng.choice(pool))
        outs.append((f"y{o}", s))
    return compact(b.netlist(outs))


# ---------------------------------------------------------------------------
# Families
# ---------------------------------------------------------------------------


def _random_cube(rng, n, k_lit, k_xor=0, xor_width=(2, 4)):
    bits = rng.sample(range(n), min(n, k_lit + k_xor * xor_width[1]))
    lits = bits[:k_lit]
    mask = sum(1 << i for i in lits)
    value = sum(1 << i for i in lits if rng.random() < 0.5)
    xors = []
    rest = bits[k_lit:]
    for _ in range(k_xor):
        w = rng.randint(*xor_width)
        if len(rest) < w:
            break
        grp, rest = rest[:w], rest[w:]
        xors.append((sum(1 << i for i in grp), rng.getrandbits(1)))
    return Cube(mask, value, tuple(xors))


def _sample_point(rng, n, cube: Cube) -> int:
    x = (rng.getrandbits(n) & ~cube.mask) | cube.value
    for xm, p in cube.xors:
        if (x & xm).bit_count() & 1 != p:
            x ^= xm & -xm  # flip the lowest var of the (disjoint) group
    return x


def fam_waf_rules(rng: random.Random, tid: str) -> Task:
    """Rule-matrix compression from labelled traffic (explicit OFF, up to 128 features).

    ON = observed malicious requests matching hidden rules; OFF = benign traffic,
    including *near misses* (one rule literal flipped) so every literal matters.
    """
    n = rng.choice([24, 32, 48, 64, 96, 128])
    k_rules = rng.randint(3, 12)
    rules = [_random_cube(rng, n, rng.randint(3, 8), 1 if rng.random() < 0.2 else 0) for _ in range(k_rules)]
    n_on = rng.randint(200, 1500)
    on = set()
    while len(on) < n_on:
        on.add(_sample_point(rng, n, rng.choice(rules)))
    off = set()
    on_list = list(on)
    tries = 0
    while len(off) < 2 * n_on and tries < 20 * n_on:
        tries += 1
        if rng.random() < 0.5:
            x = rng.choice(on_list)
            r = next((c for c in rules if c.covers(x)), None)
            bits = [i for i in range(n) if r.mask >> i & 1] if r else []
            if not bits:
                continue
            x ^= 1 << rng.choice(bits)
        else:
            x = rng.getrandbits(n)
        if not any(c.covers(x) for c in rules):
            off.add(x)
    return make_cover_task(tid, "waf_rules", n, on, off=off, mode="explicit_off",
                           cost_model="literals", planted_cubes=rules)


def _explicit_dc_from_cubes(rng, tid, family, n, cubes, dc_frac, cost_model):
    on = set()
    for c in cubes:
        on.update(enumerate_cube(c, n))
    dc = set()
    target = int(len(on) * dc_frac)
    while len(dc) < target:
        x = rng.getrandbits(n)
        if x not in on:
            dc.add(x)
    return make_cover_task(tid, family, n, on, dc=dc, mode="explicit_dc", cost_model=cost_model,
                           planted_cubes=cubes)


def fam_planted_xsop(rng: random.Random, tid: str) -> Task:
    """XOR-structured functions where SOP blows up exponentially but XSOP is tiny."""
    n = rng.randint(10, 18)
    cubes = []
    for _ in range(rng.randint(2, 6)):
        free_target = rng.randint(5, 9)           # ~2^free points per cube
        k_xor = rng.randint(1, 2)
        width = rng.randint(3, 5)
        k_lit = max(0, n - free_target - k_xor * (width - 1) - k_xor)
        k_lit = min(k_lit, n - k_xor * width)
        cubes.append(_random_cube(rng, n, k_lit, k_xor, (width, width)))
    return _explicit_dc_from_cubes(rng, tid, "planted_xsop", n, cubes, 0.02, rng.choice(["mc", "literals"]))


def fam_structured_sop(rng: random.Random, tid: str) -> Task:
    n = rng.randint(12, 24)
    cubes = []
    for _ in range(rng.randint(4, 16)):
        free = rng.randint(3, 10)
        cubes.append(_random_cube(rng, n, n - free))
    return _explicit_dc_from_cubes(rng, tid, "structured_sop", n, cubes, 0.05, "literals")


def fam_random_sparse(rng: random.Random, tid: str) -> Task:
    n = rng.randint(8, 13)
    dens = rng.uniform(0.1, 0.4)
    on, dc = set(), set()
    for x in range(1 << n):
        r = rng.random()
        if r < dens:
            on.add(x)
        elif r < dens + 0.1:
            dc.add(x)
    return make_cover_task(tid, "random_sparse", n, on, dc=dc, mode="explicit_dc", cost_model="literals")


def fam_arith(rng: random.Random, tid: str) -> Task:
    kind = rng.choice(["adder", "adder", "mult", "lt", "popcount"])
    if kind == "adder":
        k = rng.randint(4, 10)
        naive, smart = build_adder(k, False), build_adder(k, True)
    elif kind == "mult":
        k = rng.randint(3, 5)
        naive, smart = build_multiplier(k, False), build_multiplier(k, True)
    elif kind == "lt":
        k = rng.randint(4, 10)
        naive, smart = build_less_than(k, False), build_less_than(k, True)
    else:
        m = rng.randint(6, 16)
        naive, smart = build_popcount(m, False), build_popcount(m, True)
    planted = netlist_cost(compact(smart), "mc")
    nl = _shuffle_inputs(bloat(naive, rng, rng.uniform(0.2, 0.6)), rng)
    return make_circuit_task(tid, f"arith_{kind}", nl, cost_model="mc", planted_cost=planted)


def fam_sbox(rng: random.Random, tid: str) -> Task:
    kind = rng.choices(["present", "random4", "random5", "random6", "aes", "chi"],
                       weights=[2, 3, 2, 1, 1, 2])[0]
    planted = None
    if kind == "present":
        table, ni, no, planted = PRESENT_SBOX, 4, 4, 4.0
    elif kind == "aes":
        table, ni, no, planted = aes_sbox(), 8, 8, 32.0   # Boyar–Peralta
    elif kind == "chi":
        table, ni, no, planted = chi_table(), 5, 5, 5.0
    else:
        ni = no = int(kind[-1])
        table = list(range(1 << ni))
        rng.shuffle(table)
    table = npn_table(table, ni, no, rng)
    nl = bloat(build_from_table(table, ni, no), rng, rng.uniform(0.0, 0.3))
    return make_circuit_task(tid, f"sbox_{kind}", nl, cost_model="mc", planted_cost=planted)


def fam_obfuscated(rng: random.Random, tid: str) -> Task:
    n_in = rng.randint(8, 20)
    base = random_compact(rng, n_in, rng.randint(8, 48), rng.randint(1, 6))
    model = rng.choice(["mc", "mc", "gates"])
    planted = netlist_cost(base, model)
    nl = bloat(bloat(base, rng, 0.7), rng, 0.4)
    nl = _shuffle_inputs(nl, rng)
    return make_circuit_task(tid, "obfuscated", nl, cost_model=model, planted_cost=planted)


FAMILIES: dict = {
    "waf_rules": (fam_waf_rules, 0.20),
    "planted_xsop": (fam_planted_xsop, 0.15),
    "structured_sop": (fam_structured_sop, 0.10),
    "random_sparse": (fam_random_sparse, 0.05),
    "arith": (fam_arith, 0.20),
    "sbox": (fam_sbox, 0.15),
    "obfuscated": (fam_obfuscated, 0.15),
}


def generate_task(seed: int, family: Optional[str] = None) -> Task:
    rng = random.Random(seed)
    if family is None:
        names = list(FAMILIES)
        family = rng.choices(names, weights=[FAMILIES[f][1] for f in names])[0]
    fn: Callable = FAMILIES[family][0]
    tid = f"{family}-{seed & ((1 << 64) - 1):016x}"
    return fn(rng, tid)
