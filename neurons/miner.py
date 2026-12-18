"""GateGolf Miner neuron.

Exposes an HTTP endpoint (``POST /solve``, ``GET /health``) that receives a
GateGolf task JSON, runs the configured solver backend, and returns the
minimized cover or netlist.

Backends (``--solver``):
- ``external`` (default, alias ``exactor``): uses an optional private/external
  solver binary (``GATEGOLF_SOLVER_BIN``) if present, plus the open-source
  Python heuristics and XAG + 3-input MC-optimal circuit optimizer.
- ``python``: pure-Python heuristics only.
- ``trivial``: returns the unoptimized baseline (sanity/control miner).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gategolf import SPEC_VERSION  # noqa: E402
from gategolf.cover import trivial_cover  # noqa: E402
from gategolf.protocol import verify_request  # noqa: E402
from gategolf.solvers import find_exactor_binary, solve_task  # noqa: E402
from gategolf.tasks import task_from_wire  # noqa: E402


def solve_payload(payload: dict, solver_mode: str = "exactor") -> dict:
    task = task_from_wire(payload)
    if solver_mode == "trivial":
        if task.kind == "cover":
            return {"cubes": [c.to_wire() for c in trivial_cover(task.on, task.n)]}
        return {"netlist": task.netlist.to_wire()}
    use_rust = solver_mode in ("external", "exactor")
    return solve_task(task, use_rust=use_rust, budget_s=max(1.0, task.timeout_s * 0.75))


def make_handler(solver_mode: str, require_auth: bool = False, allowed_hotkeys: Optional[set] = None):
    class GateGolfHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet default stderr logging
            pass

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "spec_version": SPEC_VERSION,
                    "solver": solver_mode,
                    "external_solver": bool(find_exactor_binary()),
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/solve":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            if require_auth:
                ok, msg = verify_request(self.headers, body, allowed_hotkeys=allowed_hotkeys)
                if not ok:
                    self._send_json(401, {"error": msg})
                    return
            try:
                req = json.loads(body.decode("utf-8"))
                t0 = time.perf_counter()
                sol = solve_payload(req, solver_mode=solver_mode)
                sol["miner_elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                self._send_json(200, sol)
            except Exception as e:
                self._send_json(400, {"error": f"{type(e).__name__}: {e}"})

    return GateGolfHandler


def start_miner_server(
    host: str = "127.0.0.1",
    port: int = 8091,
    solver_mode: str = "exactor",
    require_auth: bool = False,
    allowed_hotkeys: Optional[set] = None,
) -> ThreadingHTTPServer:
    handler = make_handler(solver_mode, require_auth=require_auth, allowed_hotkeys=allowed_hotkeys)
    return ThreadingHTTPServer((host, port), handler)


def main():
    p = argparse.ArgumentParser(description="GateGolf Miner Neuron")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8091)
    p.add_argument("--solver", choices=["external", "exactor", "python", "trivial"], default="external")
    p.add_argument("--require-auth", action="store_true", help="Verify Bittensor hotkey signatures")
    p.add_argument("--netuid", type=int, default=None, help="Optional Bittensor netuid (for logging/axon)")
    p.add_argument("--network", default="test", help="Bittensor network (test, finney, local)")
    p.add_argument("--wallet-name", default="default")
    p.add_argument("--wallet-hotkey", default="default")
    args = p.parse_args()

    print(
        f"[miner] GateGolf v{SPEC_VERSION} listening on http://{args.host}:{args.port} "
        f"solver={args.solver} external_solver={bool(find_exactor_binary())}"
    )
    server = start_miner_server(
        host=args.host,
        port=args.port,
        solver_mode=args.solver,
        require_auth=args.require_auth,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[miner] shutting down")
        server.shutdown()


if __name__ == "__main__":
    main()
