"""Numbers quoted for the four-layer brickwall code (Sec. III, App. B and App. C).

Every operator [a | a Gamma + c] of symplectic weight w has wt(a) <= w. Enumerating all a
with wt(a) <= 3 against every c in C is therefore exhaustive for weights <= 3, and a minimum
of 4 over that set is the exact minimum. This covers, in particular, the finite cases
3 <= N <= 7 of the classical part in App. B.

  1. Gamma has the weight table of Eq. (gamma) for n = 9..30.
  2. m = 3 and d = 4 for n = 9, 12, ..., 30; m = 1 and d = 2 for n = 3, 6.
  3. n = 12: the direct logical search, m + 1 and the CWS formula all give d = 4.
  4. Layer scan at n = 9 (figure in App. B): m = 2, 2, 3, 3, 2 for L = 2..6, bandwidth <= 2.
  5. App. C: a pure-X logical exists in the classical sector iff 3 | N and in the graph
     sector iff 3 does not divide N.

Run:  python verify_brickwall_example.py      (no Gurobi needed)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cws_muniformity import (  # noqa: E402
    _nullspace_mod,
    _rref_mod,
    analyze_canonical_family,
    canonical_graph_adjacency,
    canonical_pure_x_motif,
    enumerate_rowspan,
    m_uniformity,
    sparse_distance_certificate,
    symplectic_weights,
    vs_plus_cprime,
)

# i mod 3 -> weights of the edges to i-2, i-1, i+1, i+2
WEIGHT_TABLE = {0: (2, 1, 2, 1), 1: (2, 2, 1, 2), 2: (1, 1, 1, 2)}
LAYER_SCAN = {2: 2, 3: 2, 4: 3, 5: 3, 6: 2}


def c0(n):
    return np.tile(np.array([0, 1, 1], dtype=np.int64), n // 3)


def gamma_from_table(n):
    G = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for off, v in zip((-2, -1, 1, 2), WEIGHT_TABLE[i % 3]):
            G[i, (i + off) % n] = v
    return G


def bandwidth(G):
    n = len(G)
    return max((min((i - j) % n, (j - i) % n) for i, j in zip(*np.nonzero(G))), default=0)


def exact_m_and_d(G, c):
    """Full enumeration (small n): m from V_S, d from the logical operators only."""
    n = len(G)
    m = m_uniformity(G)["m"]
    span = enumerate_rowspan(vs_plus_cprime(G, c.reshape(1, -1)))
    x, z = span[:, :n], span[:, n:]
    classical = ((z - x @ G) % 3 != 0).any(axis=1)
    logical = classical | ((x @ c) % 3 != 0)
    return m, int(symplectic_weights(span, n)[logical].min())


def check_weight_table():
    ok = all(np.array_equal(canonical_graph_adjacency(n), gamma_from_table(n))
             for n in range(9, 31, 3))
    print(f"1. circuit adjacency equals the weight table for n = 9..30: {ok}")
    return ok


def check_m_and_d():
    print("2. uniformity m and distance d")
    ok = True
    for n in (3, 6):
        m, d = exact_m_and_d(canonical_graph_adjacency(n), c0(n))
        ok &= (m, d) == (1, 2)
        print(f"   n={n:2d}  m={m}  d={d}  (full enumeration)")
    for n in range(9, 31, 3):
        G = canonical_graph_adjacency(n)
        graph = sparse_distance_certificate(G, None)
        code = sparse_distance_certificate(G, c0(n).reshape(1, -1))
        # the weight-4 word e_1 + e_2 is logical, so the minimum over W is the distance
        a = np.zeros(n, dtype=np.int64)
        a[[1, 2]] = 1
        w4 = int(((a != 0) | ((a @ G) % 3 != 0)).sum()) == 4 and (a @ c0(n)) % 3 != 0
        good = graph["min_weight"] == code["min_weight"] == 4 and w4
        ok &= good
        print(f"   n={n:2d}  m={graph['min_weight'] - 1}  d={code['min_weight']}  "
              f"(all a with wt(a) <= 3, c in C)")
    return ok


def check_n12():
    r = analyze_canonical_family(12)
    vals = (r["direct_distance"], r["m"] + 1, r["sudevan_min_weight"])
    print(f"3. n = 12: direct search, m + 1, CWS formula = {vals}")
    return vals == (4, 4, 4)


def check_layer_scan():
    got, bw = {}, {}
    for L in LAYER_SCAN:
        G = canonical_graph_adjacency(9, layers=L)
        got[L], bw[L] = m_uniformity(G)["m"], bandwidth(G)
    print(f"4. layer scan at n = 9: m = {got}, bandwidth = {bw}")
    return got == LAYER_SCAN and max(bw.values()) <= 2


def check_pure_x():
    print("5. pure-X logicals")
    ok = True
    for N in range(3, 13):
        n = 3 * N
        G, c = canonical_graph_adjacency(n), c0(n)
        in_rowspace = len(_rref_mod(np.vstack([G, c]))[0]) == len(_rref_mod(G)[0])
        ker = _nullspace_mod(G)
        graph = bool(((ker @ c) % 3 != 0).any())
        ok &= in_rowspace == (N % 3 == 0) and graph == (N % 3 != 0)
        if N % 3 == 0:                       # explicit witness of weight 4N/3
            a = canonical_pure_x_motif(n)
            ok &= np.array_equal((a @ G) % 3, c) and int((a != 0).sum()) == 4 * N // 3
        print(f"   N={N:2d}  classical sector: {in_rowspace!s:5}  graph sector: {graph}")
    return ok


def main():
    results = [check_weight_table(), check_m_and_d(), check_n12(), check_layer_scan(),
               check_pure_x()]
    print(f"ALL PASS: {all(results)}")
    return all(results)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
