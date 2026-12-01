# Block matrix multiplication over gRPC

[![tests](https://github.com/Philipwur/Distributed-Systems-CW/actions/workflows/tests.yml/badge.svg)](https://github.com/Philipwur/Distributed-Systems-CW/actions/workflows/tests.yml)

A proof of concept of a small distributed system in Python. A client multiplies two square matrices by cutting them into 2 × 2 blocks and sending the block operations to up to eight gRPC servers at once. It chooses the number of servers from a deadline, and it carries on when a server stops answering.

It began as coursework for the Distributed Systems module of my MSc at Queen Mary University of London in 2022. The version I handed in did not produce the product. I finished and extended it in December 2026, and "What changed since 2022" lists the differences.

## What it shows

- **A service defined in Protocol Buffers.** `coursework.proto` has one service with two calls, `Multiplication` and `Addition`. Each takes two matrices and returns one.
- **Concurrent calls with asyncio.** The client uses gRPC's asyncio client with one connection per server, so thousands of calls overlap without threads. A limit on the number of open calls keeps the servers from being flooded.
- **Work spread over the servers** in turn, one process per server.
- **Scaling from a deadline.** Given a deadline, the client times one block multiplication, estimates the total, and uses only as many servers as it needs.
- **Failure handling.** Every call has a time limit. If a server is down, too slow or shut down half way through, its call is sent to the next server and the run finishes on the servers that are left.
- **Tests against a reference.** Thirteen tests compare the result with NumPy, three of them with a server down or stopped during the run. They run on GitHub on every push.

## Try it

```
pip install -r requirements.txt
python demo.py
python demo.py --stop-one --size 16
```

`demo.py` starts eight servers on this machine, multiplies two random matrices through them, checks the result against NumPy and shuts the servers down. With `--stop-one` it shuts one server down first:

```
8 servers running on ports 8080 to 8087
localhost:8081 shut down
multiplying two 16 x 16 matrices: 512 block multiplications and 448 block additions
  localhost:8081 left out: UNAVAILABLE
done in 2.499 s on 7 server(s)
result equals NumPy's: True
```

To run the parts by hand:

```
python matrix_server.py
python matrix_client.py matrix_1.txt matrix_2.txt --deadline 0.5
```

The matrices are text files with one row per line, and their size must be even.

## How it works

| File | What it does |
|---|---|
| `coursework.proto` | The service and the messages. A matrix travels as its row count and a flat list of values |
| `matrix_server.py` | A server that adds or multiplies the two matrices it is sent, and the code that starts several of them |
| `matrix_client.py` | Cuts the matrices into blocks, sends the calls, sums and joins the results |
| `matrix_utils.py` | Packing and unpacking of matrices, shared by both sides |
| `demo.py` | The whole thing in one command |
| `timings.py`, `figures.py` | The measurements and the figure on this page |

Block (i, j) of the product is the sum over k of a[i, k] · b[k, j]. Every block product is one `Multiplication` call, and every sum is a chain of `Addition` calls. For two 6 × 6 matrices that is 27 multiplications and 18 additions.

With `--deadline`, the client times a single block multiplication and multiplies that by the number of multiplications. The estimate divided by the deadline, rounded up, is the number of servers it uses, between one and eight.

`coursework_pb2.py` and `coursework_pb2_grpc.py` are generated from the proto file. `create_pb2s.sh` regenerates them.

## Tests

```
python -m pytest
```

The tests start their servers inside the test process on free ports. They cover the block cutting, the message format, the server estimate, the product for sizes 2 to 8 and for the two coursework matrices, and three failures: a server that is down from the start, a server stopped during the run, and no server left at all.

## Limits

This shows how the distribution works. It is not a fast way to multiply matrices.

![Wall time against the number of calls, and speed-up against the number of servers](figures/timings.png)

*(a) The time grows in proportion to the number of calls, at 0.32 ms per call, and it is the same with one server (dots) as with eight (crosses). (b) The speed-up over one server stays close to 1 for every matrix size, far below the ideal line.*

A 2 × 2 multiplication takes a server next to no time, so nearly all of the 0.32 ms per call is the cost of making a call at all, and the single client process pays one end of every call. For the servers to help, each call would have to carry much more work than it costs to send. The 2 × 2 blocks are how I set the coursework up in 2022, and I have left them.

The first call to a server that is down waits for the connection attempt to fail. On Windows that took about two seconds, which is most of the time in the demo output above.

The numbers behind the figure are in `results/timings.csv`. `python timings.py` measures them again and `python figures.py` redraws the figure.

## What changed since 2022

The version I handed in is in the history of this repository (commit `7eb0adc`). The changes since:

- **The product is assembled.** The old client requested the block products and printed them as a flat list. The sum over k and the step that puts the blocks back together were missing.
- **The calls run concurrently.** The old `send_request` was declared `async` but made a blocking call, so the requests went out one after another.
- **The deadline estimate works.** The old one used `timeit.timeit()`, which times an empty statement, so it always chose one server, and its answer was never used.
- **Calls are spread evenly.** They went to `servers[k]`, which ran past the eight servers for matrices larger than 16 × 16.
- **Failure handling, the demo, the tests, the timings and the figures** are new.
- **NumPy** does the cutting and joining of blocks and the packing of messages, in place of nested lists. The compiled Python files are no longer in the repository.
