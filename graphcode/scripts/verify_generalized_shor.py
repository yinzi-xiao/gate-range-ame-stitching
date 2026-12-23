"""Exact check of the generalized Shor code (App. F).

Construction (general N-block form): a ring of n = (2R+1)N qudits is cut into N blocks of
2R+1 consecutive sites.  The middle site of each block is its centre; the graph joins each
centre to the other 2R sites of its block with weight 1 (block-diagonal star graphs, no
inter-block edges), and C = span{c}, c = indicator of the centres.  The predicted distance
is d = min(2R+1, N); the case in the paper is N = 2R+1, i.e. [[(2R+1)^2, 1, 2R+1]]_q.

Logical words are [a | a Gamma + s c] with s != 0 (classical sector) or s = 0 and a.c != 0
(graph sector); words with s = 0 and a.c = 0 are stabilizers.  Every word of symplectic
weight w has wt(a) <= w, so enumerating every a with wt(a) <= d-1 (and every s) is an
exact certificate that no logical of weight < d exists.  The explicit logicals K_centre
(weight 2R+1) and Z^c (weight N) then give d = min(2R+1, N) exactly.

Also checks: gate range = R; the code is degenerate (a weight-2 stabilizer X_leaf Z_centre).

Run:  python verify_generalized_shor.py
"""
from __future__ import annotations

import itertools

import numpy as np


def shor_graph(R: int, N: int, q: int):
    L = 2 * R + 1
    n = L * N
    G = np.zeros((n, n), dtype=np.int64)
    c = np.zeros(n, dtype=np.int64)
    for b in range(N):
        hub = b * L + R
        c[hub] = 1
        for j in range(b * L, (b + 1) * L):
            if j != hub:
                G[hub, j] = G[j, hub] = 1
    return G % q, c


def gate_range(G: np.ndarray) -> int:
    n = G.shape[0]
    return max((min((j - i) % n, (i - j) % n) for i, j in zip(*np.nonzero(G))), default=0)


def light_logical_weights(G, c, q, wmax, chunk=4000):
    """Minimum symplectic weight over all logicals with wt(a) <= wmax (None if there are none).

    A value <= wmax is the exact global minimum; a value > wmax certifies that no logical of
    weight <= wmax exists.  Also returns the minimum stabilizer weight seen (s = 0, a.c = 0)."""
    n = G.shape[0]
    best_log, best_stab = None, None
    vals_cache = {}
    for k in range(1, wmax + 1):
        if k not in vals_cache:
            vals_cache[k] = np.array(list(itertools.product(range(1, q), repeat=k)), dtype=np.int64)
        vals = vals_cache[k]
        combos = itertools.combinations(range(n), k)
        while True:
            block = list(itertools.islice(combos, chunk))
            if not block:
                break
            supp = np.array(block, dtype=np.int64)              # (B, k)
            B, V = supp.shape[0], vals.shape[0]
            a = np.zeros((B * V, n), dtype=np.int64)
            rows = np.repeat(np.arange(B * V), k)
            cols = np.repeat(supp, V, axis=0).reshape(-1)
            a[rows, cols] = np.tile(vals, (B, 1)).reshape(-1)
            aG = (a @ G) % q
            ac = (a @ c) % q
            xw = a != 0
            for s in range(q):
                z = (aG + s * c) % q
                w = (xw | (z != 0)).sum(axis=1)
                logical = (ac != 0) if s == 0 else np.ones(len(w), dtype=bool)
                if logical.any():
                    m = int(w[logical].min())
                    best_log = m if best_log is None else min(best_log, m)
                if s == 0 and (~logical).any():
                    m = int(w[~logical].min())
                    best_stab = m if best_stab is None else min(best_stab, m)
    # a = 0, s != 0: pure-Z logical Z^{sc}
    wz = int((c != 0).sum())
    if wz <= wmax:
        best_log = wz if best_log is None else min(best_log, wz)
    return best_log, best_stab


def explicit_logicals(G, c, q, R):
    """Weights of K_centre (graph sector) and Z^c (classical sector)."""
    n = G.shape[0]
    a = np.zeros(n, dtype=np.int64)
    a[R] = 1                                                    # centre of block 0
    z = (a @ G) % q
    assert (a @ c) % q != 0
    w_k = int(((a != 0) | (z != 0)).sum())
    w_z = int((c != 0).sum())
    return w_k, w_z


def check(R, N, q):
    G, c = shor_graph(R, N, q)
    n = G.shape[0]
    d_pred = min(2 * R + 1, N)
    light, stab = light_logical_weights(G, c, q, d_pred - 1)
    none_light = light is None or light >= d_pred
    w_k, w_z = explicit_logicals(G, c, q, R)
    ok = none_light and (min(w_k, w_z) == d_pred) and gate_range(G) == R and stab == 2
    print(f"  q={q} R={R} N={N} n={n:>2}: predicted d={d_pred}; "
          f"no logical of weight <= {d_pred-1}: {none_light}; "
          f"K_centre={w_k}, Z^c={w_z}; gate range={gate_range(G)}; "
          f"min stabilizer weight={stab} -> {'PASS' if ok else 'FAIL'}")
    return ok


def run():
    ok = True
    print("[A] case of the paper, N = 2R+1: [[(2R+1)^2, 1, 2R+1]]_q")
    for R, q in ((1, 3), (2, 3), (1, 5), (1, 7), (2, 5)):
        ok &= check(R, 2 * R + 1, q)
    print("[B] general N-block form, d = min(2R+1, N), q = 3")
    for R, N in ((1, 2), (1, 4), (1, 5), (1, 6), (2, 2), (2, 3), (2, 4), (2, 6)):
        ok &= check(R, N, 3)
    print(f"ALL PASS: {ok}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
