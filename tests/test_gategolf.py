"""Unit and end-to-end tests for GateGolf."""

from __future__ import annotations

import threading

from gategolf.cover import Cube, cover_cost, trivial_cover, verify_explicit_dc, verify_explicit_off
from gategolf.generators import FAMILIES, generate_task
from gategolf.netlist import NetlistError, check_equivalence, netlist_cost, parse_netlist
from gategolf.scoring import MinerResult, normalize_weights, score_round, update_ema
from gategolf.solvers import solve_task
from gategolf.tasks import evaluate, make_cover_task, task_from_wire
from neurons.miner import start_miner_server
from neurons.validator import run_round


def test_cover_xor_parity_exact_verification():
    # 4-var even parity: 8 minterms, 1 XSOP cube with 1 XOR factor
    n = 4
    on = [x for x in range(16) if x.bit_count() % 2 == 0]
    xsop = [Cube(mask=0, value=0, xors=((0b1111, 0),))]
    vr = verify_explicit_dc(n, on, [], xsop)
    assert vr.ok
    assert cover_cost(xsop, "mc") < cover_cost(trivial_cover(on, n), "mc")

    # Wrong parity must be rejected with a counterexample
    bad = [Cube(mask=0, value=0, xors=((0b1111, 1),))]
    vr_bad = verify_explicit_dc(n, on, [], bad)
    assert not vr_bad.ok
    assert vr_bad.counterexample is not None


def test_cover_explicit_off_verification():
    n = 8
    on = [0b00001111, 0b10101111]
    off = [0b00001110, 0b11110000]
    good = [Cube(mask=0b00001111, value=0b00001111)]
    assert verify_explicit_off(n, on, off, good).ok
    too_broad = [Cube(mask=0b00001110, value=0b00001110)]
    assert not verify_explicit_off(n, on, off, too_broad).ok


def test_netlist_equivalence_and_rejections():
    ref = parse_netlist({
        "format": "exactor-netlist-v1",
        "inputs": ["a", "b"],
        "gates": [
            {"op": "or", "out": "t1", "a": "a", "b": "b"},
            {"op": "nand", "out": "t2", "a": "a", "b": "b"},
            {"op": "and", "out": "y", "a": "t1", "b": "t2"},
        ],
        "outputs": [{"name": "z", "signal": "y"}],
    })
    opt = parse_netlist({
        "format": "exactor-netlist-v1",
        "inputs": ["a", "b"],
        "gates": [{"op": "xor", "out": "y", "a": "a", "b": "b"}],
        "outputs": [{"name": "z", "signal": "y"}],
    })
    assert check_equivalence(ref, opt).ok
    assert netlist_cost(opt, "mc") < netlist_cost(ref, "mc")

    wrong = parse_netlist({
        "format": "exactor-netlist-v1",
        "inputs": ["a", "b"],
        "gates": [{"op": "and", "out": "y", "a": "a", "b": "b"}],
        "outputs": [{"name": "z", "signal": "y"}],
    })
    eq = check_equivalence(ref, wrong)
    assert not eq.ok
    assert eq.counterexample is not None

    # Non-topological order must fail
    try:
        parse_netlist({
            "format": "exactor-netlist-v1",
            "inputs": ["a"],
            "gates": [{"op": "not", "out": "y", "a": "missing"}],
            "outputs": [{"name": "z", "signal": "y"}],
        })
        assert False, "expected NetlistError"
    except NetlistError:
        pass


def test_all_generator_families_and_python_solver():
    for fam in FAMILIES:
        task = generate_task(12345, family=fam)
        wire = task.to_wire()
        decoded = task_from_wire(wire)
        assert decoded.kind == task.kind
        sol = solve_task(decoded, use_rust=False, budget_s=1.5, seed=7)
        ev = evaluate(task, sol)
        assert ev.valid, f"{fam} failed: {ev.reason}"
        assert ev.cost <= task.baseline_cost + 1e-9


def test_scoring_invalid_zero_and_ema():
    res = [
        MinerResult(uid=0, valid=True, cost=10.0, latency_s=0.5),
        MinerResult(uid=1, valid=True, cost=20.0, latency_s=0.2),
        MinerResult(uid=2, valid=False, cost=1.0, latency_s=0.1, reason="bad"),
    ]
    s = score_round(res, baseline_cost=100.0)
    assert s[2] == 0.0
    assert s[0] > s[1] > 0.0
    ema = update_ema({}, s, beta=0.5)
    w = normalize_weights(ema)
    assert abs(sum(w.values()) - 1.0) < 1e-9
    assert w[2] == 0.0


def test_end_to_end_http_round():
    s0 = start_miner_server("127.0.0.1", 0, solver_mode="python")
    s1 = start_miner_server("127.0.0.1", 0, solver_mode="trivial")
    t0 = threading.Thread(target=s0.serve_forever, daemon=True)
    t1 = threading.Thread(target=s1.serve_forever, daemon=True)
    t0.start()
    t1.start()
    try:
        miners = {
            0: f"http://127.0.0.1:{s0.server_address[1]}",
            1: f"http://127.0.0.1:{s1.server_address[1]}",
        }
        task, results, scores = run_round(miners, seed=99, family="arith")
        assert all(r.valid for r in results)
        assert scores[0] >= scores[1]
    finally:
        s0.shutdown()
        s0.server_close()
        s1.shutdown()
        s1.server_close()


def test_wire_roundtrip_cover_task():
    t = make_cover_task("t0", "unit", 4, [0, 3, 5], dc=[15], mode="explicit_dc", cost_model="mc")
    t2 = task_from_wire(t.to_wire())
    assert t2.n == 4 and t2.on == [0, 3, 5] and t2.dc == [15]
