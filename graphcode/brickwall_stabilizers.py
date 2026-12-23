"""
Stabilizer generators of the stitched brickwall code, built directly from the circuit.

The code is the CWS code of the brickwall graph state with classical code span{(011)^N}.
Its stabilizer consists of the products K^a of graph-state generators with
a . (011)^N = 0. This gives a second route to the code, independent of the formula
W = V_S + C' in ``cws_muniformity``.
"""

from __future__ import annotations

from typing import List

import sympy as sp

try:
    from .graph_tools import Graph, module_stabilizer, rotate_list
except ImportError:
    from graph_tools import Graph, module_stabilizer, rotate_list


def build_common_stabilizers(stabilizers: sp.Matrix) -> sp.Matrix:
    """
    Combine graph-state generators K_i into the products K^a with a . (011)^N = 0.
    """
    rows = stabilizers.rows
    if rows % 3 != 0:
        raise ValueError("Number of stabilizer rows must be a multiple of 3.")

    block_count = rows // 3
    stab_list: List[sp.Matrix] = []

    # First group: rows 0,3,6,...
    for block in range(block_count):
        stab_list.append(stabilizers.row(3 * block))

    # Second group: row(3k+1)*2 + row(3k+2)
    for block in range(block_count):
        row = 2 * stabilizers.row(3 * block + 1) + stabilizers.row(3 * block + 2)
        stab_list.append(row)

    # Third group: row(3k+1)*2 + row(3(k+1)+1)
    for block in range(block_count):
        row_a = stabilizers.row(3 * block + 1)
        row_b = stabilizers.row(3 * ((block + 1) % block_count) + 1)
        stab_list.append(2 * row_a + row_b)

    d = 3  # qutrit codes
    return module_stabilizer(sp.Matrix(stab_list), d)


def graph_common_stabilizers(n: int, layers: int = 1) -> sp.Matrix:
    """
    Stabilizer of the brickwall code after `layers` layers, where each layer is the
    previous one shifted by one site.
    """
    if layers < 1:
        raise ValueError("layers must be >= 1")

    graph = Graph(n, 3)
    gate_sequence = []
    # First layer gate list (brickwall pattern repeated every 3 vertices).
    base_edges = [
        (1, 2, 1),
        (1, 3, 2),
    ]
    for offset in range(0, n, 3):
        for i, j, w in base_edges:
            gate_sequence.append(((i + offset - 1) % n + 1, (j + offset - 1) % n + 1, w))

    current_sequence = gate_sequence
    for _ in range(layers):
        graph.add_edges(current_sequence)
        current_sequence = rotate_list(current_sequence, 1, n)

    stabilizers = graph.to_stabilizers()
    return build_common_stabilizers(stabilizers)
