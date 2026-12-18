"""Reference GF(2) circuit optimizer (pure Python).

Pipeline (keeps the cheapest equivalent candidate):

1. XAG re-build with structural hashing + constant/complement folding
   (undoes duplicated logic, De Morgan disguises, x·x, x·¬x, ...).
2. Cut rewriting against the MC-optimal 3-input database: for every node and
   every 3-feasible cut, replace the node's maximum fanout-free cone by the
   database implementation when that saves AND gates (recovers majority /
   XOR / absorption patterns that need functional reasoning).
3. ANF resynthesis with shared monomials for narrow circuits.

This mirrors the classic MC-rewriting flow (Testa et al., DAC'19) at a small
scale; serious miners are expected to beat it with 4/5/6-input databases,
SAT-based exact synthesis, or exactor-core's XOR-native cover engine.
"""

from __future__ import annotations

import time

from ..netlist import Netlist, netlist_cost, truth_tables
from ..xag import XAG, xag_from_netlist, xag_to_netlist
from .mcdb import build_recipe, mc_of, recipe

MAX_CUTS = 12


def _cuts(g: XAG, live: list) -> dict:
    cuts: dict = {0: [frozenset()]}
    for lit in g.inputs:
        cuts[lit >> 1] = [frozenset([lit >> 1])]
    for n in live:
        _, a, b = g.nodes[n]
        ca = cuts.get(a >> 1) or [frozenset([a >> 1])]
        cb = cuts.get(b >> 1) or [frozenset([b >> 1])]
        res = {frozenset([n])}
        for u in ca:
            for v in cb:
                w = u | v
                if len(w) <= 3:
                    res.add(w)
        lst = sorted(res, key=len)
        # remove dominated cuts (supersets of another cut)
        kept = []
        for c in lst:
            if not any(k <= c for k in kept):
                kept.append(c)
        cuts[n] = kept[:MAX_CUTS]
    return cuts


def _cut_tt(g: XAG, root: int, leaves: tuple) -> int:
    val = {leaf: tt for leaf, tt in zip(leaves, (0xAA, 0xCC, 0xF0))}
    val[0] = 0

    def ev(n):
        if n in val:
            return val[n]
        _, a, b = g.nodes[n]
        va = ev(a >> 1) ^ (0xFF if a & 1 else 0)
        vb = ev(b >> 1) ^ (0xFF if b & 1 else 0)
        r = (va & vb) if g.nodes[n][0] == "and" else (va ^ vb)
        val[n] = r
        return r

    return ev(root) & 0xFF


def _mffc_ands(g: XAG, root: int, leaves: frozenset, refs: dict) -> tuple:
    """AND count and node set of root's fanout-free cone bounded by leaves."""
    changed = []
    cone = set()

    def deref(n):
        cone.add(n)
        cnt = 1 if g.nodes[n][0] == "and" else 0
        _, a, b = g.nodes[n]
        for f in (a >> 1, b >> 1):
            if f in leaves or g.nodes[f][0] not in ("and", "xor"):
                continue
            refs[f] -= 1
            changed.append(f)
            if refs[f] == 0:
                cnt += deref(f)
        return cnt

    c = deref(root)
    for f in changed:
        refs[f] += 1
    return c, cone


def rewrite_pass(g: XAG, outs: list):
    """One MC-rewriting pass. Returns (new_xag, new_out_lits)."""
    live = g.reachable(outs)
    refs = {n: 0 for n in live}
    for n in live:
        _, a, b = g.nodes[n]
        for f in (a >> 1, b >> 1):
            if f in refs:
                refs[f] += 1
    for l in outs:
        if (l >> 1) in refs:
            refs[l >> 1] += 1
    cuts = _cuts(g, live)
    decisions = {}
    covered = set()
    for n in reversed(live):
        if n in covered:
            continue
        best = None
        for cut in cuts[n]:
            if n in cut:
                continue
            leaves = tuple(sorted(cut))
            tt = _cut_tt(g, n, leaves)
            new_mc = mc_of(tt)
            old_mc, cone = _mffc_ands(g, n, cut, refs)
            gain = old_mc - new_mc
            if gain > 0 and (best is None or gain > best[0]):
                best = (gain, leaves, tt, cone)
        if best:
            decisions[n] = (best[1], best[2])
            covered |= best[3] - {n}
    if not decisions:
        return g, outs
    h = XAG(len(g.inputs))
    m = {0: 0}
    for i, lit in enumerate(g.inputs):
        m[lit >> 1] = h.inputs[i]

    def lit_of(l):
        return m[l >> 1] ^ (l & 1)

    for n in live:
        if n in decisions:
            leaves, tt = decisions[n]
            m[n] = build_recipe(h, recipe(tt), [m[x] for x in leaves])
        else:
            op, a, b = g.nodes[n]
            m[n] = h.AND(lit_of(a), lit_of(b)) if op == "and" else h.XOR(lit_of(a), lit_of(b))
    return h, [lit_of(l) for l in outs]


def _anf_candidate(nl: Netlist, max_monomials: int = 4000):
    n = nl.n_inputs
    if n > 14:
        return None
    from ..generators import anf  # local import to avoid a cycle

    tts = truth_tables(nl)
    g = XAG(n)
    cache: dict = {0: 1}

    def mono(m):
        if m in cache:
            return cache[m]
        hi = m.bit_length() - 1
        r = g.AND(mono(m & ~(1 << hi)), g.inputs[hi])
        cache[m] = r
        return r

    outs = []
    total = 0
    for name, _ in nl.outputs:
        coeffs = anf(tts[name], n)
        total += coeffs.bit_count()
        if total > max_monomials:
            return None
        acc = 0
        m = 0
        while coeffs >> m:
            if coeffs >> m & 1:
                acc = g.XOR(acc, mono(m))
            m += 1
        outs.append((name, acc))
    return xag_to_netlist(g, nl.inputs, outs)


def optimize_netlist(nl: Netlist, cost_model: str = "mc", budget_s: float = 5.0) -> Netlist:
    deadline = time.time() + budget_s
    g, outmap = xag_from_netlist(nl)
    names = [n for n, _ in nl.outputs]
    outs = [outmap[n] for n in names]
    best = xag_to_netlist(g, nl.inputs, list(zip(names, outs)))
    best_cost = netlist_cost(best, cost_model)
    if netlist_cost(nl, cost_model) < best_cost:
        best, best_cost = nl, netlist_cost(nl, cost_model)
    for _ in range(12):
        if time.time() > deadline:
            break
        g, outs = rewrite_pass(g, outs)
        cand = xag_to_netlist(g, nl.inputs, list(zip(names, outs)))
        c = netlist_cost(cand, cost_model)
        if c < best_cost - 1e-9:
            best, best_cost = cand, c
        else:
            break
    if time.time() < deadline:
        cand = _anf_candidate(nl)
        if cand is not None:
            c = netlist_cost(cand, cost_model)
            if c < best_cost:
                best, best_cost = cand, c
    return best
