"""Unified solver dispatch for GateGolf miners.

Combines:
- Optional external/proprietary solver binary (``GATEGOLF_SOLVER_BIN``, JSON
  stdin/stdout protocol) for XOR-native ``explicit_dc`` cover minimization.
- Pure-Python Espresso/AQ-style greedy cover solvers (``cover_greedy.py``) as
  open-source baseline and for ``explicit_off`` rule matrices.
- Pure-Python XAG + 3-input MC-optimal cut rewriting + ANF resynthesis
  (``circuit_opt.py``) for GF(2) circuits.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from ..cover import Cube, cover_cost
from ..netlist import netlist_cost
from ..tasks import Task
from .circuit_opt import optimize_netlist
from .cover_greedy import solve_explicit_dc, solve_explicit_off


def find_exactor_binary() -> Optional[str]:
    """Locate the compiled ``gategolf-exactor`` binary if available."""
    env_bin = os.environ.get("GATEGOLF_SOLVER_BIN") or os.environ.get("GATEGOLF_EXACTOR_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "rust" / "gategolf-exactor" / "target" / "release" / "gategolf-exactor.exe",
        repo_root / "rust" / "gategolf-exactor" / "target" / "release" / "gategolf-exactor",
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    return shutil.which("gategolf-exactor")


def solve_with_exactor_rust(
    n: int,
    on: list,
    dc: list,
    cost_model: str,
    timeout_s: float = 8.0,
    binary: Optional[str] = None,
) -> Optional[list]:
    """Invoke ``gategolf-exactor`` and return the cheaper of SOP / ESOP covers."""
    bin_path = binary or find_exactor_binary()
    if not bin_path:
        return None
    payload = {
        "n": n,
        "on": [hex(x) for x in on],
        "dc": [hex(x) for x in dc],
        "mode": "both",
    }
    try:
        proc = subprocess.run(
            [bin_path],
            input=json.dumps(payload).encode("utf-8"),
            capture_output=True,
            timeout=max(1.0, timeout_s),
            check=True,
        )
        data = json.loads(proc.stdout.decode("utf-8"))
    except Exception:
        return None

    candidates = []
    for key in ("esop", "sop"):
        raw = data.get(key) or []
        if raw:
            try:
                cubes = [Cube.from_wire(c) for c in raw]
                candidates.append(cubes)
            except Exception:
                continue
    if not candidates:
        return None
    return min(candidates, key=lambda cs: cover_cost(cs, cost_model))


def solve_task(
    task: Task,
    use_rust: bool = True,
    budget_s: Optional[float] = None,
    seed: int = 0,
) -> dict:
    """Solve a GateGolf task and return the wire-ready solution dict."""
    budget = budget_s if budget_s is not None else max(1.0, task.timeout_s * 0.75)

    if task.kind == "cover":
        if task.mode == "explicit_dc":
            best = None
            best_cost = float("inf")
            if use_rust:
                rust_cubes = solve_with_exactor_rust(
                    task.n, task.on, task.dc, task.cost_model, timeout_s=budget * 0.6
                )
                if rust_cubes is not None:
                    best = rust_cubes
                    best_cost = cover_cost(rust_cubes, task.cost_model)
            # Also run Python heuristic with remaining budget and keep the cheaper cover
            py_cubes = solve_explicit_dc(
                task.n, task.on, task.dc, task.cost_model, budget_s=budget * 0.4, seed=seed
            )
            if py_cubes is not None:
                c = cover_cost(py_cubes, task.cost_model)
                if c < best_cost:
                    best = py_cubes
            if best is None:
                best = []
            return {"cubes": [c.to_wire() for c in best]}

        # explicit_off
        cubes = solve_explicit_off(
            task.n, task.on, task.off, task.cost_model, budget_s=budget, seed=seed
        )
        return {"cubes": [c.to_wire() for c in cubes]}

    if task.kind == "circuit":
        opt = optimize_netlist(task.netlist, cost_model=task.cost_model, budget_s=budget)
        if netlist_cost(opt, task.cost_model) > netlist_cost(task.netlist, task.cost_model):
            opt = task.netlist
        return {"netlist": opt.to_wire()}

    raise ValueError(f"unknown task kind {task.kind!r}")
