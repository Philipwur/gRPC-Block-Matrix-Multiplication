"""Client. Multiplies two square matrices by sending 2 x 2 blocks to the servers.

    python matrix_client.py matrix_1.txt matrix_2.txt --deadline 0.5

The matrices are cut into 2 x 2 blocks. Block (i, j) of the product is the sum
over k of a[i, k] @ b[k, j], so every block product is one Multiplication call
and every sum is a chain of Addition calls. The calls are spread over the
servers in turn and run concurrently.

With a deadline, the client first times a single block multiplication and uses
only as many servers as it estimates it needs to finish in time.
"""
import argparse
import asyncio
import math
import time

import grpc
import numpy as np

import coursework_pb2 as pb2
import coursework_pb2_grpc as pb2_grpc
from matrix_utils import from_proto, read_matrix, to_proto

BLOCK = 2
MAX_SERVERS = 8
MAX_IN_FLIGHT = 50      # open calls per server


def split_blocks(matrix):
    """Cut an n x n matrix into an (n/2, n/2) grid of 2 x 2 blocks."""
    matrix = np.asarray(matrix, dtype=float)
    n = matrix.shape[0]
    if matrix.shape != (n, n) or n % BLOCK:
        raise ValueError("the matrix must be square with an even number of rows")
    grid = n // BLOCK
    return matrix.reshape(grid, BLOCK, grid, BLOCK).swapaxes(1, 2)


def join_blocks(blocks):
    """Put a grid of 2 x 2 blocks back together into one matrix."""
    grid = blocks.shape[0]
    return blocks.swapaxes(1, 2).reshape(grid * BLOCK, grid * BLOCK)


def servers_needed(footprint, multiplications, deadline):
    """Servers needed to meet the deadline when one multiplication takes `footprint` seconds."""
    return max(1, min(MAX_SERVERS, math.ceil(footprint * multiplications / deadline)))


async def call(method, left, right):
    """Send two matrices to one server and return the matrix it sends back."""
    request = pb2.Matrices_in(Matrix_1=to_proto(left), Matrix_2=to_proto(right))
    reply = await method(request)
    return from_proto(reply.Matrix_3)


async def multiply(matrix_1, matrix_2, addresses, deadline=None):
    """Return the product of the two matrices and the number of servers used."""
    a, b = split_blocks(matrix_1), split_blocks(matrix_2)
    if a.shape != b.shape:
        raise ValueError("the matrices must have the same size")
    grid = a.shape[0]

    channels = [grpc.aio.insecure_channel(address) for address in addresses]
    stubs = [pb2_grpc.MatrixOperationStub(channel) for channel in channels]
    try:
        used = len(stubs)
        if deadline is not None:
            # Connect first, so that the timing covers the call and not the handshake.
            await channels[0].channel_ready()
            start = time.perf_counter()
            await call(stubs[0].Multiplication, a[0, 0], b[0, 0])
            footprint = time.perf_counter() - start
            used = min(used, servers_needed(footprint, grid ** 3, deadline))
        stubs = stubs[:used]

        # A large matrix means thousands of calls. Without a limit on how many
        # are open at once, the servers start cancelling them.
        in_flight = asyncio.Semaphore(MAX_IN_FLIGHT * used)

        async def limited(method, left, right):
            async with in_flight:
                return await call(method, left, right)

        # All block products, k innermost, so each run of `grid` results
        # holds the terms of one block of the answer.
        triples = [(i, j, k) for i in range(grid) for j in range(grid) for k in range(grid)]
        products = await asyncio.gather(*(
            limited(stubs[n % used].Multiplication, a[i, k], b[k, j])
            for n, (i, j, k) in enumerate(triples)))

        async def add_up(n, terms):
            total = terms[0]
            for term in terms[1:]:
                total = await limited(stubs[n % used].Addition, total, term)
            return total

        sums = await asyncio.gather(*(
            add_up(n, products[n * grid:(n + 1) * grid]) for n in range(grid * grid)))
    finally:
        await asyncio.gather(*(channel.close() for channel in channels))

    return join_blocks(np.array(sums).reshape(grid, grid, BLOCK, BLOCK)), used


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("matrix_1")
    parser.add_argument("matrix_2")
    parser.add_argument("--deadline", type=float, help="seconds allowed for the multiplications")
    parser.add_argument("--servers", type=int, default=MAX_SERVERS, help="servers that are running")
    parser.add_argument("--first-port", type=int, default=8080)
    args = parser.parse_args()

    addresses = [f"localhost:{args.first_port + n}" for n in range(args.servers)]
    start = time.perf_counter()
    product, used = asyncio.run(multiply(read_matrix(args.matrix_1), read_matrix(args.matrix_2),
                                         addresses, args.deadline))
    elapsed = time.perf_counter() - start

    np.set_printoptions(suppress=True)
    print(product)
    print(f"{used} server(s), {elapsed:.3f} s")


if __name__ == "__main__":
    main()
