"""Matrix servers. Each one adds or multiplies the two matrices it is sent.

    python matrix_server.py                  eight servers on ports 8080 to 8087
    python matrix_server.py --servers 4      four servers
"""
import argparse
import logging
import os
from concurrent import futures
from multiprocessing import Process

import grpc

import coursework_pb2 as pb2
import coursework_pb2_grpc as pb2_grpc
from matrix_utils import from_proto, to_proto


class MatrixOperation(pb2_grpc.MatrixOperationServicer):

    def Addition(self, request, context):
        result = from_proto(request.Matrix_1) + from_proto(request.Matrix_2)
        return pb2.Matrix_out(Matrix_3=to_proto(result))

    def Multiplication(self, request, context):
        result = from_proto(request.Matrix_1) @ from_proto(request.Matrix_2)
        return pb2.Matrix_out(Matrix_3=to_proto(result))


def start_server(port, host="[::]", workers=10):
    """Start one server and return it with the port it listens on.

    Port 0 lets the operating system pick a free port, which the tests use.
    """
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=workers))
    pb2_grpc.add_MatrixOperationServicer_to_server(MatrixOperation(), server)
    port = server.add_insecure_port(f"{host}:{port}")
    server.start()
    return server, port


def serve(port, host="[::]"):
    logging.basicConfig(level=logging.INFO)
    server, port = start_server(port, host)
    logging.info("server on port %s, process %s", port, os.getpid())
    server.wait_for_termination()


def start_processes(count, first_port=8080, host="localhost", daemon=True):
    """Start `count` servers on this machine and return the processes and their addresses.

    One process per server, so that the servers do not share one interpreter.
    Daemon processes end with the script that started them.
    """
    ports = range(first_port, first_port + count)
    processes = [Process(target=serve, args=(port, host), daemon=daemon) for port in ports]
    for process in processes:
        process.start()
    return processes, [f"localhost:{port}" for port in ports]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--servers", type=int, default=8, help="number of servers to start")
    parser.add_argument("--first-port", type=int, default=8080)
    args = parser.parse_args()

    start_processes(args.servers, args.first_port, host="[::]", daemon=False)
