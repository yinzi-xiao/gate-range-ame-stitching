"""
Weighted graphs on qudits and small stabilizer helpers.

A row vector [x | z] of length 2n stands for the Pauli operator X^x Z^z.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import sympy as sp


def module_stabilizer(matrix: sp.Matrix, modulus: int = 3) -> sp.Matrix:
    """
    Reduce every entry of `matrix` modulo `modulus`.
    """
    return matrix.copy().applyfunc(lambda x: x % modulus)


def pauli_weight(op_vec: sp.Matrix) -> int:
    """
    Weight of a Pauli operator encoded in symplectic form.
    """
    n = op_vec.cols // 2
    return sum(
        1
        for i in range(n)
        if (op_vec[0, i] != 0 or op_vec[0, i + n] != 0)
    )


class Graph:
    """
    Weighted undirected graph describing a graph state for qudit codes.
    """

    def __init__(self, n: int, d: int) -> None:
        self.n = n
        self.dimension = d
        self.adjacency = sp.zeros(n, n)

    def add_edge(self, i: int, j: int, weight: int) -> None:
        if i == j:
            raise ValueError("Self-loops are not allowed")
        if not (1 <= i <= self.n and 1 <= j <= self.n):
            raise IndexError("Vertex index out of range")

        weight %= self.dimension
        self.adjacency[i - 1, j - 1] = (self.adjacency[i - 1, j - 1] + weight) % self.dimension
        self.adjacency[j - 1, i - 1] = (self.adjacency[j - 1, i - 1] + weight) % self.dimension

    def add_edges(self, edge_list: Iterable[Tuple[int, int, int]]) -> None:
        for i, j, weight in edge_list:
            self.add_edge(i, j, weight)

    def remove_edge(self, i: int, j: int) -> None:
        self.adjacency[i - 1, j - 1] = 0
        self.adjacency[j - 1, i - 1] = 0

    def to_stabilizers(self) -> sp.Matrix:
        I = sp.eye(self.n)
        A_mod = self.adjacency.applyfunc(lambda x: x % self.dimension)
        stabilizers = sp.Matrix.hstack(I, A_mod) % self.dimension
        return stabilizers

    def __repr__(self) -> str:
        return f"<Graph(n={self.n}, d={self.dimension})>\nAdjacency:\n{self.adjacency}"


def rotate_list(edge_list: Sequence[Tuple[int, int, int]], offset: int, n: int) -> List[Tuple[int, int, int]]:
    """
    Rotate vertex indices (useful for translationally symmetric graphs).
    """
    rotated: List[Tuple[int, int, int]] = []
    for i, j, weight in edge_list:
        new_i = ((i + offset - 1) % n) + 1
        new_j = ((j + offset - 1) % n) + 1
        rotated.append((new_i, new_j, weight))
    return rotated
