"""Order-preserving parallel map over worker processes, with an optional progress bar."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed

from tqdm import tqdm


def resolve_processes(processes: int) -> int:
    """Worker count: positive values as given, ``-1`` for all CPUs, ``-2`` for all but one, and so on."""
    if processes > 0:
        return processes
    return max(1, (os.cpu_count() or 1) + processes + 1)


def parallel_map[Item, Result](
    function: Callable[[Item], Result],
    items: Iterable[Item],
    processes: int = -1,
    progress: bool = True,
    description: str | None = None,
) -> list[Result]:
    """Apply ``function`` to every item and return the results in input order.

    ``function`` must be picklable (a module-level function or a ``functools.partial`` of one).
    With ``processes == 1`` everything runs in the calling process, which keeps tracebacks and
    debuggers simple.
    """
    items = list(items)
    worker_count = min(resolve_processes(processes), max(1, len(items)))
    with tqdm(total=len(items), desc=description, disable=not progress) as progress_bar:
        if worker_count == 1:
            results = []
            for item in items:
                results.append(function(item))
                progress_bar.update()
            return results
        results_by_index: dict[int, Result] = {}
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = {executor.submit(function, item): index for index, item in enumerate(items)}
            for future in as_completed(futures):
                results_by_index[futures[future]] = future.result()
                progress_bar.update()
    return [results_by_index[index] for index in range(len(items))]
