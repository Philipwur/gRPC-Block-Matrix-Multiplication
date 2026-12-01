"""Time the multiplication for a few matrix sizes and numbers of servers.

    python timings.py

Starts eight servers on this machine, multiplies random matrices and prints
the wall time in seconds, best of three, with the result checked against NumPy.
The same numbers go to results/timings.csv, which figures.py reads.
"""
import asyncio
import csv
import time
from multiprocessing import Process
from pathlib import Path

import grpc
import numpy as np

from matrix_client import multiply
from matrix_server import serve

FIRST_PORT = 8080
SIZES = (4, 8, 16, 32)
SERVERS = (1, 2, 4, 8)
OUT = Path(__file__).resolve().parent / "results" / "timings.csv"


async def wait_until_ready(addresses):
    for address in addresses:
        async with grpc.aio.insecure_channel(address) as channel:
            await channel.channel_ready()


def main():
    ports = range(FIRST_PORT, FIRST_PORT + max(SERVERS))
    addresses = [f"localhost:{port}" for port in ports]
    processes = [Process(target=serve, args=(port, "localhost"), daemon=True) for port in ports]
    for process in processes:
        process.start()
    asyncio.run(wait_until_ready(addresses))

    rng = np.random.default_rng(0)
    records = []
    print("size   calls" + "".join(f"{count:>9}" for count in SERVERS))
    for n in SIZES:
        a, b = rng.random((n, n)), rng.random((n, n))
        grid = n // 2
        calls = grid ** 3 + (grid - 1) * grid ** 2      # multiplications and additions
        times = []
        for count in SERVERS:
            best = float("inf")
            for _ in range(3):
                start = time.perf_counter()
                product, _ = asyncio.run(multiply(a, b, addresses[:count]))
                best = min(best, time.perf_counter() - start)
            assert np.allclose(product, a @ b)
            times.append(best)
            records.append((n, calls, count, f"{best:.4f}"))
        print(f"{n:>4} {calls:>7}" + "".join(f"{t:>9.3f}" for t in times))

    for process in processes:
        process.terminate()

    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["size", "calls", "servers", "seconds"])
        writer.writerows(records)


if __name__ == "__main__":
    main()
