"""Task model, wire encoding and the single entry point validators use to score
an answer: :func:`evaluate`."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

from . import SPEC_VERSION
from .cover import (
    MAX_VARS,
    Cube,
    _parse_int,
    cover_cost,
    trivial_cover,
    verify_explicit_dc,
    verify_explicit_off,
)
from .netlist import (
    MAX_EXHAUSTIVE_INPUTS,
    Netlist,
    NetlistError,
    check_equivalence,
    gate_stats,
    netlist_cost,
    parse_netlist,
)

MAX_SOLUTION_BYTES = 4 * 1024 * 1024


@dataclass
class Task:
    task_id: str
    kind: str            # "cover" | "circuit"
    family: str
    cost_model: str
    timeout_s: float
    payload: dict        # public body (sent to miners)
    planted_cost: Optional[float] = None   # cost of the hidden generator solution (upper bound on optimum)
    baseline_cost: float = 0.0             # cost of the trivial / given implementation
    # parsed, validator-side views (not serialized)
    n: int = 0
    on: list = field(default_factory=list)
    dc: list = field(default_factory=list)
    off: list = field(default_factory=list)
    mode: str = ""
    netlist: Optional[Netlist] = None

    def to_wire(self) -> dict:
        d = {
            "spec_version": SPEC_VERSION,
            "task_id": self.task_id,
            "kind": self.kind,
            "family": self.family,
            "cost_model": self.cost_model,
            "timeout_s": self.timeout_s,
            "baseline_cost": self.baseline_cost,
        }
        d.update(self.payload)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_wire(), separators=(",", ":"))

    def summary(self) -> str:
        if self.kind == "cover":
            return (f"{self.family}[{self.mode}] n={self.n} |ON|={len(self.on)} |DC|={len(self.dc)} "
                    f"|OFF|={len(self.off)} cost={self.cost_model}")
        s = gate_stats(self.netlist)
        return (f"{self.family} in={self.netlist.n_inputs} out={len(self.netlist.outputs)} "
                f"and={s['and']} xor={s['xor']} cost={self.cost_model}")


# ---------------------------------------------------------------------------
# Constructors (used by generators and by miners decoding the wire format)
# ---------------------------------------------------------------------------


def make_cover_task(task_id, family, n, on, dc=(), off=(), mode="explicit_dc", cost_model="literals",
                    timeout_s=12.0, planted_cubes=None) -> Task:
    if not (1 <= n <= MAX_VARS):
        raise ValueError("n out of range")
    on = sorted(set(on))
    dc = sorted(set(dc) - set(on))
    off = sorted(set(off) - set(on))
    payload = {"mode": mode, "n": n, "on": [hex(x) for x in on]}
    if mode == "explicit_dc":
        payload["dc"] = [hex(x) for x in dc]
    elif mode == "explicit_off":
        payload["off"] = [hex(x) for x in off]
    else:
        raise ValueError(mode)
    t = Task(task_id, "cover", family, cost_model, timeout_s, payload,
             n=n, on=on, dc=dc if mode == "explicit_dc" else [], off=off if mode == "explicit_off" else [],
             mode=mode)
    t.baseline_cost = cover_cost(trivial_cover(on, n), cost_model)
    if planted_cubes is not None:
        t.planted_cost = cover_cost(list(planted_cubes), cost_model)
    return t


def make_circuit_task(task_id, family, netlist: Netlist, cost_model="mc", timeout_s=12.0,
                      planted_cost=None) -> Task:
    if netlist.n_inputs > MAX_EXHAUSTIVE_INPUTS:
        raise ValueError("circuit too wide for exhaustive verification")
    t = Task(task_id, "circuit", family, cost_model, timeout_s, {"netlist": netlist.to_wire()},
             netlist=netlist)
    t.baseline_cost = netlist_cost(netlist, cost_model)
    t.planted_cost = planted_cost
    return t


def task_from_wire(d: dict) -> Task:
    """Decode a task received over the network (miner side)."""
    if isinstance(d, str):
        d = json.loads(d)
    kind = d["kind"]
    common = dict(task_id=str(d["task_id"]), family=str(d.get("family", "")),
                  cost_model=str(d["cost_model"]), timeout_s=float(d.get("timeout_s", 12.0)))
    if kind == "cover":
        n = int(d["n"])
        on = [_parse_int(x) for x in d["on"]]
        dc = [_parse_int(x) for x in d.get("dc", [])]
        off = [_parse_int(x) for x in d.get("off", [])]
        return make_cover_task(n=n, on=on, dc=dc, off=off, mode=d["mode"], **common)
    if kind == "circuit":
        return make_circuit_task(netlist=parse_netlist(d["netlist"]), **common)
    raise ValueError(f"unknown task kind {kind!r}")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass
class Evaluation:
    valid: bool
    cost: float = float("inf")
    reason: str = ""
    stats: dict = field(default_factory=dict)


def evaluate(task: Task, solution) -> Evaluation:
    """Verify a miner answer exactly and compute its cost. Never raises."""
    try:
        if solution is None:
            return Evaluation(False, reason="no answer")
        if isinstance(solution, (bytes, bytearray)):
            solution = solution.decode("utf-8", "strict")
        if isinstance(solution, str):
            if len(solution) > MAX_SOLUTION_BYTES:
                return Evaluation(False, reason="answer too large")
            solution = json.loads(solution)
        if not isinstance(solution, dict):
            return Evaluation(False, reason="answer must be a JSON object")
        if task.kind == "cover":
            return _evaluate_cover(task, solution)
        return _evaluate_circuit(task, solution)
    except Exception as e:  # malformed input must never crash a validator
        return Evaluation(False, reason=f"malformed answer: {type(e).__name__}: {e}"[:300])


def _evaluate_cover(task: Task, sol: dict) -> Evaluation:
    raw = sol.get("cubes")
    if not isinstance(raw, list):
        return Evaluation(False, reason="missing 'cubes' list")
    if len(raw) > max(1, len(task.on)):
        return Evaluation(False, reason="more cubes than ON points")
    cubes = [Cube.from_wire(c) for c in raw]
    for c in cubes:
        if len(c.xors) > task.n:
            return Evaluation(False, reason="too many xor factors in a cube")
    if task.mode == "explicit_dc":
        vr = verify_explicit_dc(task.n, task.on, task.dc, cubes)
    else:
        vr = verify_explicit_off(task.n, task.on, task.off, cubes)
    if not vr.ok:
        return Evaluation(False, reason=vr.reason, stats={"checked": vr.checked})
    cost = cover_cost(cubes, task.cost_model)
    return Evaluation(True, cost, "ok", {
        "cubes": len(cubes),
        "literals": sum(c.n_literals for c in cubes),
        "xor_factors": sum(len(c.xors) for c in cubes),
        "checked": vr.checked,
    })


def _evaluate_circuit(task: Task, sol: dict) -> Evaluation:
    raw = sol.get("netlist")
    if raw is None:
        return Evaluation(False, reason="missing 'netlist'")
    limit = max(4 * len(task.netlist.gates), 2_000)
    try:
        cand = parse_netlist(raw, max_gates=limit)
    except NetlistError as e:
        return Evaluation(False, reason=f"bad netlist: {e}")
    eq = check_equivalence(task.netlist, cand)
    if not eq.ok:
        return Evaluation(False, reason=eq.reason, stats={"counterexample": eq.counterexample})
    return Evaluation(True, netlist_cost(cand, task.cost_model), "ok", gate_stats(cand))

