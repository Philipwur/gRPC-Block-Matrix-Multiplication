# Block matrix multiplication over gRPC

Coursework for the Distributed Systems module of my MSc at Queen Mary University of London, 2022. A client multiplies two square matrices by cutting them into 2 × 2 blocks and sending the block operations to up to eight gRPC servers. Given a deadline, it first times one operation and then uses only as many servers as it estimates it needs.

The version I handed in did not produce the product: it sent out the block multiplications and stopped there. I finished and corrected it in December 2026. "What changed in 2026" lists the differences.

## How it works

- `coursework.proto` defines one service with two calls, `Multiplication` and `Addition`. Each takes two matrices and returns one. A matrix travels as its row count and a flat list of values.
- `matrix_server.py` starts the servers, one process each, on ports 8080 to 8087.
- `matrix_client.py` cuts both matrices into a grid of 2 × 2 blocks. Block (i, j) of the product is the sum over k of a[i, k] · b[k, j]. Every block product is one `Multiplication` call and every sum is a chain of `Addition` calls. The calls go to the servers in turn and run concurrently through gRPC's asyncio client.
- **Deadline.** With `--deadline`, the client times a single block multiplication and estimates the total as that time multiplied by the number of multiplications. It then uses that total divided by the deadline, rounded up, as the number of servers, between one and eight.

## Running it

```
pip install -r requirements.txt
python matrix_server.py
python matrix_client.py matrix_1.txt matrix_2.txt --deadline 0.5
```

The client prints the product, the number of servers it used and the time taken. The matrices are text files with one row per line, and their size must be even.

`coursework_pb2.py` and `coursework_pb2_grpc.py` are generated from the proto file. `create_pb2s.sh` regenerates them.

## Tests

```
python -m pytest
```

Ten tests. They start three servers inside the test process and compare the distributed product with NumPy for sizes 2 to 8 and for the two coursework matrices. They also cover the block cutting, the message format and the server estimate.

## Timings

`python timings.py` starts eight servers on one machine and multiplies random matrices. Wall time in seconds, best of three, on a machine with 12 threads:

| Matrix size | Calls | 1 server | 2 servers | 4 servers | 8 servers |
|---|---|---|---|---|---|
| 4 × 4 | 12 | 0.008 | 0.007 | 0.008 | 0.008 |
| 8 × 8 | 112 | 0.037 | 0.030 | 0.029 | 0.035 |
| 16 × 16 | 960 | 0.308 | 0.313 | 0.302 | 0.296 |
| 32 × 32 | 7,936 | 2.576 | 2.380 | 2.389 | 2.456 |

![Wall time against the number of calls, and speed-up against the number of servers](figures/timings.png)

*(a) The time grows in proportion to the number of calls, at 0.32 ms per call, and it is the same with one server (dots) as with eight (crosses). (b) The speed-up over one server stays close to 1 for every matrix size, far below the ideal line. The largest value measured is 1.27.*

More servers make almost no difference. A 2 × 2 multiplication takes a server next to no time, so nearly all of the 0.32 ms per call goes on packing the message, the network round trip and unpacking it, and the single client process does one end of all of that. NumPy multiplies two 32 × 32 matrices in a few microseconds.

The numbers are in `results/timings.csv`, and `python figures.py` redraws the figure from them.

So the exercise shows how the distribution works and not a speed-up. For the servers to help, each call would have to carry much more work than it costs to send, which means large blocks. The 2 × 2 blocks are how I set the coursework up in 2022, and I have left them.

## What changed in 2026

The version I handed in is in the history of this repository (commit `7eb0adc`). The changes since:

- **The product is assembled.** The old client requested the block products and printed them as a flat list. The sum over k and the step that puts the blocks back together were missing.
- **The calls run concurrently.** The old `send_request` was declared `async` but made a blocking call, so the requests went out one after another. The client now uses `grpc.aio`, with one connection per server and a limit on the number of open calls.
- **The deadline estimate works.** The old one used `timeit.timeit()`, which times an empty statement, so it always chose one server, and its answer was never used.
- **Calls are spread evenly.** They went to `servers[k]`, which ran past the eight servers for matrices larger than 16 × 16.
- **NumPy** does the cutting and joining of blocks and the packing of messages, in place of nested lists.
- **Tests and timings,** which did not exist. The compiled Python files are no longer in the repository.
