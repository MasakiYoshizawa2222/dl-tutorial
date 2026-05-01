import numpy as np

import numpy.typing as npt
from typing import Literal, Callable

bit = Literal[0, 1]
step: Callable[[np.float64], np.float64] = lambda x: (
    (x > 0).astype(np.int64)
    if type(x) == "<class 'numpy.ndarray'>"
    else np.array(x).astype(np.int64)
)
sigmoid: Callable[[np.float64], np.float64] = lambda x: 1 / (1 + np.exp(-x))


def perceptron(
    x: npt.ndarray[np.float64],
    w: npt.ndarray[np.float64],
    b: npt.ndarray[np.float64],
    f: Callable[[np.float64], np.float64] = lambda x: x,
) -> np.float64:
    if x.shape[1] != w.shape[0]:
        raise ValueError("not equal elements of x and w")
    return f(np.dot(w, x) + b)


def and_p(x: bit, y: bit) -> bit:
    return perceptron(np.array([[x, y]]), np.array([[1], [1]]), -1, step)


def or_p(x: bit, y: bit) -> bit:
    return perceptron(np.array([[x, y]]), np.array([[1], [1]]), -0.5, step)


def not_p(x: bit) -> bit:
    return perceptron(np.array([[x]]), np.array([[-1]]), 0.5, step)


def nand_p(x: bit, y: bit) -> bit:
    return perceptron(np.array([[x, y]]), np.array([[-1], [-1]]), 1.1, step)


def xor_p(x: bit, y: bit) -> bit:
    return and_p(nand_p(x, y), or_p(x, y))


test_data = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
