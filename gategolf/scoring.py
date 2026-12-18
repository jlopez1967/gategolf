"""Incentive mechanism and weight computation for GateGolf.

Design goals
------------
1. **Invalid answers always score 0** (never rewarded, even if fast).
2. **Winner-takes-most, compression-first**: miners that beat the baseline
   (and beat other miners) get exponentially higher scores based on relative
   cost improvement, with a mild latency tie-breaker so ties break in favour
   of faster solvers without sacrificing circuit/cover quality.
3. **Anti-gaming**:
   - Tasks are generated from fresh per-round seeds with shuffled input names
     and equivalence-preserving bloat.
   - Normalized weights sum to 1.0 (or uniform fallback if all miners fail,
     so validators don't emit all-zero weight vectors).
   - Exponential moving average (EMA) across rounds smooths variance and
     prevents single-lucky-task spikes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple


@dataclass
class MinerResult:
    uid: int
    valid: bool
    cost: float
    latency_s: float
    reason: str = ""


def score_round(
    results: Iterable[MinerResult],
    baseline_cost: float,
    alpha: float = 4.0,
    latency_weight: float = 0.05,
    timeout_s: float = 12.0,
) -> Dict[int, float]:
    """Compute per-UID round scores in [0, 1] for a single task.

    For valid miners:
    - Let ``c_min`` be the best valid cost achieved in this round.
    - Quality ratio: ``q = c_min / max(cost, 1e-9)`` in (0, 1].
    - Improvement over baseline: ``imp = max(0.0, 1.0 - cost / max(baseline_cost, 1e-9))``.
      If a miner only echoes the bloated/trivial baseline (imp == 0), it gets
      a tiny epsilon score (0.01) only if everyone else also failed to improve.
    - Score combines ``(q ** alpha) * (0.1 + 0.9 * imp)`` with a small latency
      factor ``1 - latency_weight * min(1.0, latency_s / max(timeout_s, 1e-3))``.
    """
    res_list = list(results)
    valid = [r for r in res_list if r.valid and math.isfinite(r.cost) and r.cost >= 0]
    scores: Dict[int, float] = {r.uid: 0.0 for r in res_list}
    if not valid:
        return scores

    c_min = min(r.cost for r in valid)
    base = max(baseline_cost, 1e-9)

    for r in valid:
        if c_min == 0.0:
            q = 1.0 if r.cost == 0.0 else 0.0
        else:
            q = min(1.0, c_min / max(r.cost, 1e-9))

        imp = max(0.0, 1.0 - r.cost / base)
        lat_pen = 1.0 - latency_weight * min(1.0, max(0.0, r.latency_s) / max(timeout_s, 1e-3))
        raw = (q ** alpha) * (0.02 + 0.98 * imp) * lat_pen
        scores[r.uid] = max(0.0, raw)

    return scores


def update_ema(
    ema_scores: Dict[int, float],
    round_scores: Dict[int, float],
    beta: float = 0.25,
) -> Dict[int, float]:
    """Update moving average scores: ``ema = (1 - beta) * ema + beta * round``."""
    updated = dict(ema_scores)
    for uid, s in round_scores.items():
        prev = updated.get(uid, 0.0)
        updated[uid] = (1.0 - beta) * prev + beta * s
    return updated


def normalize_weights(scores: Dict[int, float]) -> Dict[int, float]:
    """Normalize non-negative scores to sum to 1.0."""
    if not scores:
        return {}
    clean = {uid: max(0.0, float(v)) for uid, v in scores.items()}
    total = sum(clean.values())
    if total <= 0.0:
        n = len(clean)
        return {uid: 1.0 / n for uid in clean}
    return {uid: v / total for uid, v in clean.items()}


def rank_summary(scores: Dict[int, float]) -> List[Tuple[int, float]]:
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
