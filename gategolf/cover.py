"""Two-level XOR-aware covers ("XSOP"): data model, exact verification and cost.

Semantics
---------
A function over ``n`` variables x0..x{n-1}. A point is an int whose bit ``i``
is the value of ``x_i`` (LSB = x0).

A *cube* is ``(mask, value, xors)``. It covers point ``x`` iff

* ``x & mask == value``                  (ordinary literals), and
* for every ``(xmask, parity)`` in xors: ``popcount(x & xmask) % 2 == parity``
  (parity / XOR factors — free in GF(2) arithmetic).

A cover is the OR of its cubes (this matches the ``EsopTerm`` coverage
predicate used by exactor-core's ``exactor_esop_dump``).

Two task modes
--------------
* ``explicit_dc``  : ON and DC are listed, everything else is OFF (classic
  logic minimization). Verified *exactly* at any ``n`` by enumerating each
  cube's points with GF(2) Gaussian elimination; work is bounded by
  ``|cubes| * |ON ∪ DC|`` thanks to a pigeonhole early-exit.
* ``explicit_off`` : ON and OFF are listed, everything else is don't-care
  (rule learning from labelled traffic, e.g. WAF rule matrices). Verified by
  direct evaluation on every listed point.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator, Optional

MAX_VARS = 128


def parity(x: int) -> int:
    return x.bit_count() & 1


@dataclass(frozen=True)
class Cube:
    mask: int
    value: int
    xors: tuple = ()  # tuple[(xmask, parity), ...]

    def covers(self, x: int) -> bool:
        if (x & self.mask) != self.value:
            return False
        for xm, p in self.xors:
            if ((x & xm).bit_count() & 1) != p:
                return False
        return True

    @property
    def n_literals(self) -> int:
        return self.mask.bit_count()

    @property
    def n_xor_vars(self) -> int:
        return sum(xm.bit_count() for xm, _ in self.xors)

    def to_wire(self) -> dict:
        d = {"mask": hex(self.mask), "value": hex(self.value)}
        if self.xors:
            d["xors"] = [{"mask": hex(xm), "parity": int(p)} for xm, p in self.xors]
        return d

    @staticmethod
    def from_wire(d: dict) -> "Cube":
        mask = _parse_int(d["mask"])
        value = _parse_int(d.get("value", "0x0"))
        xors = tuple(
            (_parse_int(x["mask"]), int(x.get("parity", 0)) & 1) for x in d.get("xors", []) or []
        )
        return Cube(mask, value, xors)

    def pretty(self, n: int) -> str:
        chars = []
        for i in range(n):
            b = 1 << i
            chars.append(("1" if self.value & b else "0") if self.mask & b else "-")
        s = "".join(chars)
        for xm, p in self.xors:
            vs = ",".join(str(i) for i in range(n) if xm >> i & 1)
            s += f" ^({vs})={p}"
        return s


def _parse_int(v) -> int:
    if isinstance(v, int):
        if v < 0:
            raise ValueError("negative integer")
        return v
    if isinstance(v, str):
        v = v.strip().lower()
        if v.startswith("0x"):
            return int(v, 16)
        if v.startswith("0b"):
            return int(v, 2)
        return int(v, 10)
    raise ValueError(f"cannot parse integer from {type(v).__name__}")


# ---------------------------------------------------------------------------
# Cost models
# ---------------------------------------------------------------------------

COVER_COST_MODELS = ("literals", "mc")


def cover_cost(cubes: list, model: str) -> float:
    """Cost of a cover under a named model (lower is better).

    * ``literals`` — classical two-level size (PLA / rule-matrix size):
      ``sum(literals + xor_vars) + number_of_cubes``.
    * ``mc`` — multiplicative complexity of the direct GF(2) realization
      (ZK / FHE / MPC cost): each cube with L literals and F parity factors
      needs ``L + F - 1`` ANDs (parities and negations are free), and OR-ing
      T cubes needs ``T - 1`` more ANDs (x|y = ~(~x & ~y)). A small XOR-count
      tie-breaker (1e-3 per XOR gate) favours simpler parities.
    """
    if model == "literals":
        return float(sum(c.n_literals + c.n_xor_vars for c in cubes) + len(cubes))
    if model == "mc":
        ands = sum(max(0, c.n_literals + len(c.xors) - 1) for c in cubes)
        ands += max(0, len(cubes) - 1)
        xor_gates = sum(max(0, xm.bit_count() - 1) for c in cubes for xm, _ in c.xors)
        return float(ands) + 1e-3 * xor_gates
    raise ValueError(f"unknown cover cost model {model!r}")


# ---------------------------------------------------------------------------
# Exact enumeration of the points of a cube (GF(2) Gaussian elimination)
# ---------------------------------------------------------------------------


class CubeTooLarge(Exception):
    pass


def _reduce_cube(cube: Cube, n: int):
    """Return (fixed_mask, fixed_value, pivots, free_mask) or None if empty.

    pivots: list of (pivot_bit, row_mask, parity) in reduced row-echelon form;
    row_mask contains pivot_bit plus only free bits.
    """
    full = (1 << n) - 1
    mask = cube.mask & full
    value = cube.value
    if value & ~mask or cube.mask & ~full:
        raise ValueError("cube literal outside variable range or value bit outside mask")
    pivots: list = []
    for xm, p in cube.xors:
        if xm & ~full:
            raise ValueError("xor factor references variable outside range")
        p ^= parity(xm & value)  # substitute fixed literals
        xm &= ~mask
        for pb, pm, pp in pivots:
            if xm & pb:
                xm ^= pm
                p ^= pp
        if xm == 0:
            if p:
                return None  # inconsistent → empty cube
            continue
        pb = xm & -xm
        new = []
        for qb, qm, qp in pivots:
            if qm & pb:
                qm ^= xm
                qp ^= p
            new.append((qb, qm, qp))
        new.append((pb, xm, p))
        pivots = new
    pivot_mask = 0
    for pb, _, _ in pivots:
        pivot_mask |= pb
    free_mask = full & ~mask & ~pivot_mask
    return mask, value, pivots, free_mask


def cube_size(cube: Cube, n: int) -> int:
    r = _reduce_cube(cube, n)
    if r is None:
        return 0
    return 1 << r[3].bit_count()


def enumerate_cube(cube: Cube, n: int, limit: Optional[int] = None) -> Iterator[int]:
    """Yield every point covered by ``cube``. Raises CubeTooLarge if > limit."""
    r = _reduce_cube(cube, n)
    if r is None:
        return
    _, value, pivots, free_mask = r
    if limit is not None and free_mask.bit_count() > 62:
        raise CubeTooLarge()
    if limit is not None and (1 << free_mask.bit_count()) > limit:
        raise CubeTooLarge()
    prepared = [(pb, pm ^ pb, pp) for pb, pm, pp in pivots]
    sub = 0
    while True:
        x = value | sub
        for pb, rest, pp in prepared:
            if (pp ^ ((sub & rest).bit_count() & 1)) & 1:
                x |= pb
        yield x
        sub = (sub - free_mask) & free_mask
        if sub == 0:
            break


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


@dataclass
class VerifyResult:
    ok: bool
    reason: str = ""
    checked: int = 0
    counterexample: Optional[int] = None
    extra: dict = field(default_factory=dict)


def verify_explicit_dc(n: int, on: Iterable[int], dc: Iterable[int], cubes: list) -> VerifyResult:
    on_set = set(on)
    allowed = on_set | set(dc)
    limit = max(1, len(allowed))
    covered: set = set()
    checked = 0
    for idx, c in enumerate(cubes):
        try:
            for x in enumerate_cube(c, n, limit):
                checked += 1
                if x not in allowed:
                    return VerifyResult(False, f"cube {idx} covers OFF point", checked, x)
                if x in on_set:
                    covered.add(x)
        except CubeTooLarge:
            return VerifyResult(False, f"cube {idx} covers more points than |ON ∪ DC|", checked)
        except ValueError as e:
            return VerifyResult(False, f"cube {idx} malformed: {e}", checked)
    if len(covered) != len(on_set):
        missing = next(iter(on_set - covered))
        return VerifyResult(False, f"{len(on_set) - len(covered)} ON points uncovered", checked, missing)
    return VerifyResult(True, "exact", checked)


def verify_explicit_off(n: int, on: Iterable[int], off: Iterable[int], cubes: list) -> VerifyResult:
    full = (1 << n) - 1
    for idx, c in enumerate(cubes):
        if c.mask & ~full or c.value & ~c.mask or any(xm & ~full for xm, _ in c.xors):
            return VerifyResult(False, f"cube {idx} malformed")
    checked = 0
    for x in on:
        checked += 1
        if not any(c.covers(x) for c in cubes):
            return VerifyResult(False, "ON point uncovered", checked, x)
    for x in off:
        checked += 1
        for idx, c in enumerate(cubes):
            if c.covers(x):
                return VerifyResult(False, f"cube {idx} covers OFF point", checked, x)
    return VerifyResult(True, "exact on listed points", checked)


def trivial_cover(on: Iterable[int], n: int) -> list:
    full = (1 << n) - 1
    return [Cube(full, x) for x in sorted(set(on))]
