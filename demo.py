"""The whole thing in one command.

    python demo.py                   eight servers, two random 8 x 8 matrices
    python demo.py --stop-one        the same with one server shut down first
    python demo.py --size 16 --deadline 0.05

Starts the servers on this machine, multiplies two random matrices through
them, checks the result against NumPy and shuts the servers down again.
"""
import argparse
import asyncio
import logging
import time

import numpy as np

from matrix_client import multiply, wait_until_ready
from matrix_server import start_processes


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=8, help="rows of the matrices, an even number")
    parser.add_argument("--servers", type=int, default=8)
    parser.add_argument("--deadline", type=float, help="seconds allowed for the multiplications")
    parser.add_argument("--stop-one", action="store_true", help="shut one server down before the run")
    parser.add_argument("--first-port", type=int, default=8080)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="  %(message)s")

    processes, addresses = start_processes(args.servers, args.first_port)
    asyncio.run(wait_until_ready(addresses))
    print(f"{args.servers} servers running on ports {args.first_port} to {args.first_port + args.servers - 1}")

    if args.stop_one:
        processes[1].terminate()
        processes[1].join()
        print(f"{addresses[1]} shut down")

    rng = np.random.default_rng(0)
    a = rng.integers(-9, 10, size=(args.size, args.size))
    b = rng.integers(-9, 10, size=(args.size, args.size))
    grid = args.size // 2
    print(f"multiplying two {args.size} x {args.size} matrices: "
          f"{grid ** 3} block multiplications and {(grid - 1) * grid ** 2} block additions")

    start = time.perf_counter()
    product, used = asyncio.run(multiply(a, b, addresses, args.deadline))
    elapsed = time.perf_counter() - start

    print(f"done in {elapsed:.3f} s on {used} server(s)")
    print("result equals NumPy's:", bool(np.allclose(product, a @ b)))

    for process in processes:
        process.terminate()


if __name__ == "__main__":
    main()
