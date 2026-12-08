import os

import pytest

from kego.parallel import parallel_map, resolve_processes


def square(value: int) -> int:
    return value * value


def fail_on_three(value: int) -> int:
    if value == 3:
        raise ValueError("three")
    return value


@pytest.mark.parametrize("processes", [1, 2])
def test_parallel_map_preserves_order(processes):
    assert parallel_map(square, range(20), processes=processes, progress=False) == [
        value * value for value in range(20)
    ]


def test_parallel_map_empty_input():
    assert parallel_map(square, [], processes=2, progress=False) == []


@pytest.mark.parametrize("processes", [1, 2])
def test_parallel_map_propagates_worker_errors(processes):
    with pytest.raises(ValueError, match="three"):
        parallel_map(fail_on_three, range(5), processes=processes, progress=False)


def test_resolve_processes():
    cpu_count = os.cpu_count() or 1
    assert resolve_processes(3) == 3
    assert resolve_processes(-1) == cpu_count
    assert resolve_processes(-cpu_count - 5) == 1
