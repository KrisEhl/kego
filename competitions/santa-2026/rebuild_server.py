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
import time

import torch
from kick import LateralRebuilder

DEVICES = (
    [torch.device(f"cuda:{index}") for index in range(torch.cuda.device_count())]
    if torch.cuda.is_available()
    else [torch.device("cpu")]
)
_next_device = itertools.count()
_local = threading.local()


def rebuild(request: dict, limits: dict[torch.device, threading.Semaphore], settings: argparse.Namespace) -> dict:
    """Answer one request (see the module docstring and ``--help`` for ``settings``)."""
    if not hasattr(_local, "rebuilder"):
        _local.rebuilder = LateralRebuilder(DEVICES[next(_next_device) % len(DEVICES)])
    rebuilder: LateralRebuilder = _local.rebuilder
    generator = random.Random(request.get("seed", 0))  # noqa: S311 - a search, not cryptography
    available = set(request["available"])
    target, limit = request["target"], request["limit"]
    with limits[rebuilder.device]:
        if settings.slow_down:
            time.sleep(settings.slow_down)  # experiments: a slower GPU, holding the device like real work
        if settings.bloom:
            values, costs, lookup = rebuilder.bloom_neighbourhood(available, limit, settings.sample or 1_000_000)
        else:
            values, costs = rebuilder.neighbourhood(available, limit)
            lookup = None
        max_cost = request["max_cost"]
        options = rebuilder.candidates(
            target,
            values,
            costs,
            limit,
            max_cost,
            keep=16,
            sample=0 if settings.bloom else settings.sample,
            lookup=lookup,
        )
        plans = [(cost, [left, right], []) for cost, _, left, right in options]
        if settings.deep:
            plans += rebuilder.deep_plans(target, max_cost)
        if not plans:
            return {"cost": None, "values": []}
        by_cost: dict[int, list] = {}
        for plan in plans:
            by_cost.setdefault(plan[0], []).append(plan)
        tries = 0
        for cost in sorted(by_cost):
            group = by_cost[cost]
            for _, leaves, chain in generator.sample(group, min(4, len(group))):
                tries += 1
                derived = [rebuilder.derive(leaf, available) for leaf in leaves]
                if any(definitions is None for definitions in derived):
                    continue
                added = list(dict.fromkeys([value for definitions in derived for value, _ in definitions] + chain))
                if 1 + len(added) <= max_cost:
                    return {"cost": 1 + len(added), "values": added}
            if tries >= 8:
                break
    return {"cost": None, "values": []}


class Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        for line in self.rfile:
            if not line.strip():
                continue
            try:
                answer = rebuild(json.loads(line), self.server.limits, self.server.settings)  # type: ignore[attr-defined]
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
    parser.add_argument("--slow-down", type=float, default=0.0, help="experiments: extra seconds per request")
    parser.add_argument("--deep", action="store_true", help="also try Horner and factor-offset shapes")
    parser.add_argument("--bloom", action="store_true", help="two-step lookups through a Bloom filter (no sort)")
    parser.add_argument(
        "--sample", type=int, default=0, help="two-step values tried as the left operand per request (0: all)"
    )
    arguments = parser.parse_args()
    if os.path.exists(arguments.socket):
        os.unlink(arguments.socket)
    server = Server(arguments.socket, Handler)
    server.settings = arguments  # type: ignore[attr-defined]
    server.limits = {device: threading.Semaphore(arguments.workers_per_device) for device in DEVICES}  # type: ignore[attr-defined]
    print(f"rebuild server on {arguments.socket} ({', '.join(map(str, DEVICES))})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
