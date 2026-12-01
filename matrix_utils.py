"""Helpers shared by the server and the client."""
import numpy as np

import coursework_pb2 as pb2


def to_proto(matrix):
    """Pack a 2D array into a Matrix message: the row count and the values, row by row."""
    matrix = np.asarray(matrix, dtype=float)
    return pb2.Matrix(rows=matrix.shape[0], values=matrix.ravel().tolist())


def from_proto(message):
    """Unpack a Matrix message into a 2D array."""
    return np.array(message.values, dtype=float).reshape(message.rows, -1)


def read_matrix(filename):
    """Read a matrix from a text file with one row per line, values separated by spaces."""
    return np.loadtxt(filename, ndmin=2)
