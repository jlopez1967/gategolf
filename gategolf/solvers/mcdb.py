"""Multiplicative-complexity-optimal implementations of all 256 3-input functions.

Built once at import by exhaustive search over XAG shapes:

* MC 0: affine functions  L = c ⊕ (subset XOR of x0,x1,x2)
* MC 1: L0 ⊕ (L1 · L2)
* MC 2: g ⊕ (L3 · L4) with g of MC 1, or L0 ⊕ (L1 · g)

Every 3-variable Boolean function has MC ≤ 2, which the search confirms.
Recipes are small expression trees evaluated on 8-bit truth tables
(x0 = 0xAA, x1 = 0xCC, x2 = 0xF0).
"""

from __future__ import annotations

VARS_TT = (0xAA, 0xCC, 0xF0)


def _aff_tt(m: int, c: int) -> int:
    t = 0xFF if c else 0
    for i in range(3):
        if m >> i & 1:
            t ^= VARS_TT[i]
    return t


def _rec_tt(r) -> int:
    if r[0] == "aff":
        return _aff_tt(r[1], r[2])
    a, b = _rec_tt(r[1]), _rec_tt(r[2])
    return (a & b) if r[0] == "and" else (a ^ b)


def _xor_cost(r) -> int:
    if r[0] == "aff":
        return max(0, r[1].bit_count() - 1)
    return _xor_cost(r[1]) + _xor_cost(r[2]) + (1 if r[0] == "xor" else 0)


def _build_db():
    aff = sorted(((m, c) for m in range(8) for c in range(2)), key=lambda mc: (mc[0].bit_count(), mc[1]))
    affs = [("aff", m, c) for m, c in aff]
    db: dict = {}

    def offer(r, mc):
        t = _rec_tt(r)
        cur = db.get(t)
        if cur is None or (mc, _xor_cost(r)) < (cur[0], _xor_cost(cur[1])):
            db[t] = (mc, r)

    for r in affs:
        offer(r, 0)
    nonconst = [r for r in affs if r[1] != 0]
    lvl1 = []
    for l0 in affs:
        for i, l1 in enumerate(nonconst):
            for l2 in nonconst[i:]:
                prod = ("and", l1, l2)
                r = prod if l0[1] == 0 and l0[2] == 0 else ("xor", l0, prod)
                offer(r, 1)
    lvl1 = [rec for (mc, rec) in db.values() if mc == 1]
    missing = [t for t in range(256) if t not in db]
    if missing:
        for g in lvl1:
            for i, l3 in enumerate(nonconst):
                for l4 in nonconst[i:]:
                    offer(("xor", g, ("and", l3, l4)), 2)
        for l0 in affs:
            for l1 in nonconst:
                for g in lvl1:
                    prod = ("and", l1, g)
                    offer(prod if l0[1] == 0 and l0[2] == 0 else ("xor", l0, prod), 2)
    assert len(db) == 256, f"MC database incomplete: {256 - len(db)} functions missing"
    return db


MC3_DB = _build_db()


def mc_of(tt: int) -> int:
    return MC3_DB[tt & 0xFF][0]


def recipe(tt: int):
    return MC3_DB[tt & 0xFF][1]


def build_recipe(g, r, leaves):
    """Instantiate recipe ``r`` in XAG ``g`` over leaf literals (len ≤ 3)."""
    if r[0] == "aff":
        acc = 1 if r[2] else 0
        for i in range(3):
            if r[1] >> i & 1:
                acc = g.XOR(acc, leaves[i] if i < len(leaves) else 0)
        return acc
    a = build_recipe(g, r[1], leaves)
    b = build_recipe(g, r[2], leaves)
    return g.AND(a, b) if r[0] == "and" else g.XOR(a, b)
