"""GateGolf Validator neuron.

Generates deterministic tasks per round, queries registered miners over HTTP,
verifies every solution *exhaustively / exactly* on CPU, computes scores & EMA
weights, and emits weights to Bittensor (or prints them in local mode).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gategolf.generators import FAMILIES, generate_task  # noqa: E402
from gategolf.protocol import sign_request  # noqa: E402
from gategolf.scoring import (  # noqa: E402
    MinerResult,
    normalize_weights,
    rank_summary,
    score_round,
    update_ema,
)
from gategolf.tasks import evaluate  # noqa: E402


def query_miner(uid: int, endpoint: str, task_json: bytes, timeout_s: float, wallet=None) -> tuple:
    """Send a task to one miner HTTP endpoint. Returns (uid, sol_dict_or_None, latency_s, err)."""
    url = endpoint.rstrip("/") + "/solve"
    headers = {"Content-Type": "application/json"}
    if wallet is not None:
        headers.update(sign_request(wallet, task_json))
    req = urllib.request.Request(url, data=task_json, headers=headers, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
        latency = time.perf_counter() - t0
        return uid, json.loads(raw.decode("utf-8")), latency, ""
    except urllib.error.HTTPError as e:
        return uid, None, time.perf_counter() - t0, f"HTTP {e.code}"
    except Exception as e:
        return uid, None, time.perf_counter() - t0, f"{type(e).__name__}: {e}"


def run_round(
    miners: Dict[int, str],
    seed: int,
    family: Optional[str] = None,
    wallet=None,
    alpha: float = 4.0,
) -> tuple:
    """Execute one full validation round. Returns (task, results, round_scores)."""
    task = generate_task(seed, family=family)
    task_bytes = task.to_json().encode("utf-8")
    results: List[MinerResult] = []

    with ThreadPoolExecutor(max_workers=max(1, len(miners))) as pool:
        futs = [
            pool.submit(query_miner, uid, url, task_bytes, task.timeout_s, wallet)
            for uid, url in miners.items()
        ]
        for fut in as_completed(futs):
            uid, sol, lat, err = fut.result()
            if sol is None:
                results.append(MinerResult(uid=uid, valid=False, cost=float("inf"), latency_s=lat, reason=err))
                continue
            ev = evaluate(task, sol)
            results.append(
                MinerResult(uid=uid, valid=ev.valid, cost=ev.cost, latency_s=lat, reason=ev.reason)
            )

    results.sort(key=lambda r: r.uid)
    scores = score_round(results, baseline_cost=task.baseline_cost, alpha=alpha, timeout_s=task.timeout_s)
    return task, results, scores


def parse_miner_endpoints(spec: str) -> Dict[int, str]:
    """Parse ``0=http://127.0.0.1:8091,1=http://127.0.0.1:8092`` or URL list."""
    out: Dict[int, str] = {}
    for idx, item in enumerate(s.strip() for s in spec.split(",") if s.strip()):
        if "=" in item:
            uid_s, url = item.split("=", 1)
            out[int(uid_s)] = url.strip()
        else:
            out[idx] = item
    return out


def discover_bittensor_miners(network: str, netuid: int) -> Dict[int, str]:
    import asyncio
    import bittensor as bt  # type: ignore

    async def _fetch():
        async with bt.Subtensor(network=network) as st:
            return await bt.metagraph.fetch(st, netuid, commitments=False)

    mg = asyncio.run(_fetch())
    miners: Dict[int, str] = {}
    for n in mg.neurons:
        ax = getattr(n, "axon", None)
        if ax is None:
            continue
        ip = str(getattr(ax, "ip", "0.0.0.0"))
        port = int(getattr(ax, "port", 0))
        if ip and ip != "0.0.0.0" and port > 0:
            miners[int(n.uid)] = f"http://{ip}:{port}"
    return miners


def emit_bittensor_weights(netuid: int, weights: Dict[int, float], wallet_name: str, hotkey: str, network: str):
    import bittensor as bt  # type: ignore

    try:
        res = bt.set_weights(
            netuid=netuid,
            weights=weights,
            wallet=wallet_name,
            hotkey=hotkey,
            network=network,
        )
        print(f"[validator] set_weights result: {res}")
    except Exception as e:
        print(f"[validator] set_weights skipped/error: {e}")


def main():
    p = argparse.ArgumentParser(description="GateGolf Validator Neuron")
    p.add_argument("--miners", default=None, help="Comma-separated uid=url list (defaults to 0=http://127.0.0.1:8091 in local mode)")
    p.add_argument("--rounds", type=int, default=0, help="Number of rounds to run (0 = infinite)")
    p.add_argument("--seed", type=int, default=42, help="Base PRNG seed")
    p.add_argument("--family", choices=list(FAMILIES), default=None, help="Pin a single task family")
    p.add_argument("--interval", type=float, default=2.0, help="Seconds between rounds")
    p.add_argument("--netuid", type=int, default=None, help="Set to enable Bittensor metagraph + set_weights")
    p.add_argument("--network", default="test")
    p.add_argument("--wallet-name", default="default")
    p.add_argument("--wallet-hotkey", default="default")
    p.add_argument("--weights-every", type=int, default=5, help="Emit weights every N rounds")
    args = p.parse_args()

    wallet = None
    if args.netuid is not None:
        import bittensor as bt  # type: ignore

        wallet = bt.Wallet(name=args.wallet_name, hotkey=args.wallet_hotkey)

    ema: Dict[int, float] = {}
    round_idx = 0
    while args.rounds == 0 or round_idx < args.rounds:
        if args.miners is not None:
            miners = parse_miner_endpoints(args.miners)
        elif args.netuid is not None:
            miners = discover_bittensor_miners(args.network, args.netuid)
        else:
            miners = parse_miner_endpoints("0=http://127.0.0.1:8091")
        if not miners:
            print("[validator] no miners found; sleeping...")
            time.sleep(args.interval)
            continue

        round_seed = args.seed + round_idx * 7919
        task, results, rscores = run_round(miners, seed=round_seed, family=args.family, wallet=wallet)
        ema = update_ema(ema, rscores)
        weights = normalize_weights(ema)

        print(f"\n[round {round_idx}] {task.summary()} | baseline={task.baseline_cost:.1f} planted={task.planted_cost}")
        for r in results:
            status = "OK" if r.valid else f"FAIL({r.reason})"
            print(
                f"  uid={r.uid:<3d} {status:24s} cost={r.cost:10.3f} "
                f"lat={r.latency_s:5.2f}s round_score={rscores[r.uid]:.4f} weight={weights.get(r.uid, 0.0):.4f}"
            )

        if args.netuid is not None and (round_idx + 1) % args.weights_every == 0:
            print(f"[validator] emitting weights on netuid={args.netuid}: {rank_summary(weights)}")
            emit_bittensor_weights(args.netuid, weights, args.wallet_name, args.wallet_hotkey, args.network)

        round_idx += 1
        if args.rounds == 0 or round_idx < args.rounds:
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
