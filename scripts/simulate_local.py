"""Local 3-miner GateGolf simulation (no Bittensor chain required).

Spawns three HTTP miner servers on localhost:
  - UID 0: ``external`` (optional private/external solver binary + Python circuit optimizer)
  - UID 1: ``python``   (pure-Python heuristics only)
  - UID 2: ``trivial``  (unoptimized baseline)

Runs rounds across task families and prints per-round metrics + final weights.
"""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gategolf.generators import FAMILIES  # noqa: E402
from gategolf.scoring import normalize_weights, rank_summary, update_ema  # noqa: E402
from gategolf.solvers import find_exactor_binary  # noqa: E402
from neurons.miner import start_miner_server  # noqa: E402
from neurons.validator import run_round  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="GateGolf local multi-miner simulation")
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    profiles = [(0, "external"), (1, "python"), (2, "trivial")]
    servers = []
    miners = {}
    for uid, mode in profiles:
        srv = start_miner_server(host="127.0.0.1", port=0, solver_mode=mode)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        servers.append(srv)
        miners[uid] = f"http://127.0.0.1:{port}"

    ext_bin = find_exactor_binary()
    print(f"External solver binary: {'configured' if ext_bin else 'NOT SET (using Python baseline)'}")
    print(f"Miners: 0=external ({miners[0]}), 1=python ({miners[1]}), 2=trivial ({miners[2]})")

    fams = list(FAMILIES)
    ema = {}
    try:
        for i in range(args.rounds):
            fam = fams[i % len(fams)]
            task, results, rscores = run_round(miners, seed=args.seed + i * 101, family=fam)
            ema = update_ema(ema, rscores)
            weights = normalize_weights(ema)
            print(f"\n[Round {i + 1}/{args.rounds}] {task.summary()} | baseline={task.baseline_cost:.1f} planted={task.planted_cost}")
            for r in results:
                name = profiles[r.uid][1]
                st = "OK" if r.valid else f"FAIL({r.reason})"
                print(
                    f"  uid={r.uid} ({name:7s}) {st:10s} cost={r.cost:10.3f} "
                    f"lat={r.latency_s:5.2f}s score={rscores[r.uid]:.4f} weight={weights[r.uid]:.4f}"
                )
        print("\n=== Final Normalized Weights ===")
        for uid, w in rank_summary(normalize_weights(ema)):
            print(f"  uid={uid} ({profiles[uid][1]:7s}): {w:.4f}")
    finally:
        for srv in servers:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    main()
