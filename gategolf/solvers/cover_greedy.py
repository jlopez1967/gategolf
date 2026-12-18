"""Pure-Python cover heuristics (reference miner).

* explicit_dc : Espresso-style EXPAND (literal dropping, incremental point
  checks) + XOR-EXPAND (merge literal pairs / absorb literals into parity
  factors, exact by construction) + greedy IRREDUNDANT, with random restarts.
* explicit_off: sequential covering (AQ-style): grow each seed minterm into the
  largest cube that avoids every OFF point, then IRREDUNDANT.

These are intentionally *good but beatable* baselines: miners are expected to
bring stronger engines (exactor-core, Espresso-exact, SAT/ILP, learned search).
"""

from __future__ import annotations

import random
import time

from ..cover import Cube, cover_cost


def _irredundant(cubes_pts: list, on: set, rng: random.Random) -> list:
    """Greedy set cover over ON points. cubes_pts: [(cube, frozenset(on_pts))]."""
    remaining = set(on)
    chosen = []
    pool = sorted(cubes_pts, key=lambda cp: -len(cp[1]))
    while remaining:
        best, best_gain = None, 0
        for cp in pool:
            g = len(cp[1] & remaining) if len(cp[1]) > best_gain else 0
            if g > best_gain:
                best, best_gain = cp, g
        if best is None:
            break
        chosen.append(best)
        remaining -= best[1]
    # drop cubes fully covered by the others
    changed = True
    while changed:
        changed = False
        for i in range(len(chosen) - 1, -1, -1):
            others = set()
            for j, cp in enumerate(chosen):
                if j != i:
                    others |= cp[1]
            if chosen[i][1] <= others:
                chosen.pop(i)
                changed = True
                break
    return [c for c, _ in chosen]


# ---------------------------------------------------------------------------
# explicit_dc
# ---------------------------------------------------------------------------


def _expand_dc(seed: int, n: int, allowed: set, on: set, rng: random.Random, use_xor: bool):
    mask = (1 << n) - 1
    value = seed
    xors: list = []          # [(xmask, parity, anchor_bit)]
    pts = [seed]
    order = list(range(n))
    rng.shuffle(order)
    # 1) drop literals
    for i in order:
        b = 1 << i
        if not mask & b:
            continue
        flipped = [p ^ b for p in pts]
        if all(f in allowed for f in flipped):
            mask &= ~b
            value &= ~b
            pts.extend(flipped)
    if use_xor:
        # 2) absorb remaining literal pairs into parity factors
        lits = [i for i in range(n) if mask >> i & 1]
        rng.shuffle(lits)
        improved = True
        while improved:
            improved = False
            # extend existing factors with another literal
            for fi, (xm, par, anchor) in enumerate(xors):
                for k in lits:
                    kb = 1 << k
                    if not mask & kb:
                        continue
                    flipped = [p ^ kb ^ anchor for p in pts]
                    if all(f in allowed for f in flipped):
                        vk = 1 if value & kb else 0
                        mask &= ~kb
                        value &= ~kb
                        xm |= kb
                        par ^= vk
                        xors[fi] = (xm, par, anchor)
                        pts.extend(flipped)
                        improved = True
            # create a new factor from two literals
            cur = [i for i in lits if mask >> i & 1]
            done = False
            for a_i in range(len(cur)):
                for b_i in range(a_i + 1, len(cur)):
                    ab = (1 << cur[a_i]) | (1 << cur[b_i])
                    flipped = [p ^ ab for p in pts]
                    if all(f in allowed for f in flipped):
                        par = ((value & ab).bit_count()) & 1
                        mask &= ~ab
                        value &= ~ab
                        xors.append((ab, par, 1 << cur[a_i]))
                        pts.extend(flipped)
                        improved = done = True
                        break
                if done:
                    break
    cube = Cube(mask, value, tuple((xm, p) for xm, p, _ in xors))
    return cube, frozenset(p for p in pts if p in on)


def solve_explicit_dc(n, on, dc, cost_model, budget_s=5.0, seed=0, use_xor=None) -> list:
    rng = random.Random(seed)
    on_set = set(on)
    allowed = on_set | set(dc)
    if not on_set:
        return []
    if use_xor is None:
        use_xor = True
    deadline = time.time() + budget_s
    best, best_cost = None, float("inf")
    restart = 0
    while True:
        cands = []
        covered = set()
        seeds = list(on_set)
        rng.shuffle(seeds)
        for s in seeds:
            if s in covered:
                continue
            cube, pts = _expand_dc(s, n, allowed, on_set, rng, use_xor and (restart % 2 == 0))
            cands.append((cube, pts))
            covered |= pts
            if time.time() > deadline and best is not None:
                break
        if len(covered) == len(on_set):
            cubes = _irredundant(cands, on_set, rng)
            c = cover_cost(cubes, cost_model)
            if c < best_cost:
                best, best_cost = cubes, c
        restart += 1
        if time.time() > deadline:
            break
    return best


# ---------------------------------------------------------------------------
# explicit_off
# ---------------------------------------------------------------------------


def _grow_off(seed: int, n: int, off: list, rng: random.Random) -> int:
    """Return the mask of the cube grown around `seed` that avoids all OFF points."""
    diffs = [o ^ seed for o in off]
    mask = (1 << n) - 1
    order = list(range(n))
    rng.shuffle(order)
    for i in order:
        b = 1 << i
        m2 = mask & ~b
        ok = True
        for d in diffs:
            if d & m2 == 0:
                ok = False
                break
        if ok:
            mask = m2
    return mask


def solve_explicit_off(n, on, off, cost_model, budget_s=5.0, seed=0) -> list:
    rng = random.Random(seed)
    on_list = list(set(on))
    off = list(set(off))
    if not on_list:
        return []
    deadline = time.time() + budget_s
    best, best_cost = None, float("inf")
    while True:
        cands = []
        uncovered = set(on_list)
        seeds = list(on_list)
        rng.shuffle(seeds)
        for s in seeds:
            if s not in uncovered:
                continue
            mask = _grow_off(s, n, off, rng)
            cube = Cube(mask, s & mask)
            pts = frozenset(x for x in on_list if x & mask == cube.value)
            cands.append((cube, pts))
            uncovered -= pts
        cubes = _irredundant(cands, set(on_list), rng)
        c = cover_cost(cubes, cost_model)
        if c < best_cost:
            best, best_cost = cubes, c
        if time.time() > deadline:
            break
    return best
