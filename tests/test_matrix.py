"""Checks against NumPy. The servers run inside the test process on free ports.

    python -m pytest
"""
import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matrix_client import join_blocks, multiply, servers_needed, split_blocks   # noqa: E402
from matrix_server import start_server                                          # noqa: E402
from matrix_utils import from_proto, read_matrix, to_proto                      # noqa: E402


@pytest.fixture(scope="module")
def addresses():
    servers = [start_server(0, host="localhost") for _ in range(3)]
    yield [f"localhost:{port}" for _, port in servers]
    for server, _ in servers:
        server.stop(None)


def test_proto_round_trip():
    matrix = np.arange(12.0).reshape(3, 4)
    assert np.array_equal(from_proto(to_proto(matrix)), matrix)


def test_split_and_join_are_inverse():
    matrix = np.arange(36.0).reshape(6, 6)
    blocks = split_blocks(matrix)
    assert blocks.shape == (3, 3, 2, 2)
    assert np.array_equal(blocks[1, 2], matrix[2:4, 4:6])
    assert np.array_equal(join_blocks(blocks), matrix)


def test_split_rejects_odd_and_non_square():
    with pytest.raises(ValueError):
        split_blocks(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        split_blocks(np.zeros((2, 4)))


def test_servers_needed():
    assert servers_needed(0.01, 27, deadline=0.5) == 1      # 0.27 s of work
    assert servers_needed(0.01, 27, deadline=0.05) == 6     # 5.4 times the deadline
    assert servers_needed(0.01, 1000, deadline=0.01) == 8   # capped at eight
    assert servers_needed(0.0, 27, deadline=0.5) == 1       # never fewer than one


@pytest.mark.parametrize("n", [2, 4, 6, 8])
def test_multiply_matches_numpy(addresses, n):
    rng = np.random.default_rng(n)
    a = rng.integers(-9, 10, size=(n, n))
    b = rng.integers(-9, 10, size=(n, n))
    product, used = asyncio.run(multiply(a, b, addresses))
    assert used == len(addresses)
    assert np.allclose(product, a @ b)


def test_multiply_coursework_matrices(addresses):
    a = read_matrix(ROOT / "matrix_1.txt")
    b = read_matrix(ROOT / "matrix_2.txt")
    product, _ = asyncio.run(multiply(a, b, addresses))
    assert np.allclose(product, a @ b)


def test_generous_deadline_uses_one_server(addresses):
    a = np.eye(4)
    product, used = asyncio.run(multiply(a, a, addresses, deadline=3600))
    assert used == 1
    assert np.allclose(product, a)
