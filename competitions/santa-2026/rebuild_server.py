"""GPU lateral-rebuild service for the engine's walk (``elf-engine --gpu-socket PATH``).

Each engine thread keeps a connection and sends one JSON line per request:

    {"limit": L, "target": X, "max_cost": k, "available": [...], "seed": s}

and gets back the values to add so that ``X = A op B`` with A and B at most two instructions from
``available``, at the cheapest cost found (at most ``max_cost`` instructions including X):

    {"cost": c, "values": [...]}      or      {"cost": null, "values": []}

Requests are spread over every CUDA device (the CPU without one), a few at a time per device.

uv run --extra gpu python rebuild_server.py --socket /tmp/kego-rebuild.sock
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import socketserver
import threading

import torch
from kick import LateralRebuilder

DEVICES = (
    [torch.device(f"cuda:{index}") for index in range(torch.cuda.device_count())]
    if torch.cuda.is_available()
    else [torch.device("cpu")]
)
_next_device = itertools.count()
_local = threading.local()


def rebuild(request: dict, limits: dict[torch.device, threading.Semaphore], sample: int) -> dict:
    """Answer one request (see the module docstring); ``sample`` as in ``LateralRebuilder.candidates``."""
    if not hasattr(_local, "rebuilder"):
        _local.rebuilder = LateralRebuilder(DEVICES[next(_next_device) % len(DEVICES)])
    rebuilder: LateralRebuilder = _local.rebuilder
    generator = random.Random(request.get("seed", 0))  # noqa: S311 - a search, not cryptography
    available = set(request["available"])
    target, limit = request["target"], request["limit"]
    with limits[rebuilder.device]:
        values, costs = rebuilder.neighbourhood(available, limit)
        options = rebuilder.candidates(target, values, costs, limit, request["max_cost"], keep=16, sample=sample)
        if not options:
            return {"cost": None, "values": []}
        cheapest = [option for option in options if option[0] == options[0][0]]
        for cost, _, left, right in generator.sample(cheapest, min(4, len(cheapest))):
            new_left = rebuilder.derive(left, available)
            new_right = rebuilder.derive(right, available)
            if new_left is not None and new_right is not None:
                added = [value for value, _ in [*new_left, *new_right]]
                return {"cost": cost, "values": list(dict.fromkeys(added))}
    return {"cost": None, "values": []}


class Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        for line in self.rfile:
            if not line.strip():
                continue
            try:
                answer = rebuild(json.loads(line), self.server.limits, self.server.sample)  # type: ignore[attr-defined]
            except Exception as error:  # noqa: BLE001 - one bad request must not end the connection
                answer = {"cost": None, "values": [], "error": str(error)}
            self.wfile.write((json.dumps(answer) + "\n").encode())
            self.wfile.flush()


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--socket", default="/tmp/kego-rebuild.sock")
    parser.add_argument("--workers-per-device", type=int, default=3, help="concurrent joins per device")
    parser.add_argument(
        "--sample", type=int, default=0, help="two-step values tried as the left operand per request (0: all)"
    )
    arguments = parser.parse_args()
    if os.path.exists(arguments.socket):
        os.unlink(arguments.socket)
    server = Server(arguments.socket, Handler)
    server.sample = arguments.sample  # type: ignore[attr-defined]
    server.limits = {device: threading.Semaphore(arguments.workers_per_device) for device in DEVICES}  # type: ignore[attr-defined]
    print(f"rebuild server on {arguments.socket} ({', '.join(map(str, DEVICES))})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
