"""Check that circuit depth drops out for diagonal gates (Sec. IV, used by Theorem 2).

The claim being verified:

    A depth-L brickwall of CZ-type (diagonal) gates whose pairs all sit at cyclic
    distance <= r produces a graph-state adjacency Gamma whose cyclic bandwidth is
    <= r, INDEPENDENT of the depth L (and of the layer ordering), and Gamma is
    period-p whenever the gate pattern is period-p and p | n.

This is strictly stronger than the light-cone bound R = O(L r) that holds for
general (non-commuting) local Clifford circuits: the depth simply drops out,
because diagonal gates commute and a depth-L circuit is the mod-q accumulation
of its edges -- adding layers only changes edge weights, never edge length.

Run: ``python verify_depth_independence.py``  (numpy only)
"""

from __future__ import annotations

import itertools

import numpy as np


def cyclic_dist(i: int, j: int, n: int) -> int:
    d = (i - j) % n
    return min(d, n - d)


def build_diagonal_brickwall(n, base_edges, block_step, layers, q):
    """Accumulate a depth-``layers`` brickwall of diagonal CZ gates, mod ``q``.

    ``base_edges``: list of ``(i, j, w)`` (0-indexed pair, weight) inside the first
    block.  The block pattern is tiled with spacing ``block_step`` across the ring,
    then each layer is the previous gate list rotated by +1 (mirrors
    ``cws_muniformity.canonical_graph_adjacency``).  Returns the Z_q adjacency.
    """
    Gamma = np.zeros((n, n), dtype=np.int64)
    gate_seq = []
    for offset in range(0, n, block_step):
        for (i, j, w) in base_edges:
            gate_seq.append(((i + offset) % n, (j + offset) % n, w))
    current = gate_seq
    for _ in range(layers):
        for (i, j, w) in current:
            Gamma[i, j] = (Gamma[i, j] + w) % q
            Gamma[j, i] = (Gamma[j, i] + w) % q   # symmetric (undirected CZ)
        current = [((i + 1) % n, (j + 1) % n, w) for (i, j, w) in current]
    return Gamma % q


def cyclic_bandwidth(Gamma, q):
    n = Gamma.shape[0]
    R = 0
    for i in range(n):
        for j in range(n):
            if Gamma[i, j] % q != 0:
                R = max(R, cyclic_dist(i, j, n))
    return R


def is_period_p(Gamma, p, q):
    n = Gamma.shape[0]
    if n % p != 0:
        return False
    P = np.roll(np.eye(n, dtype=np.int64), p, axis=0)   # shift-by-p permutation
    return bool(np.array_equal((P @ Gamma @ P.T) % q, Gamma % q))


def base_edges_max_dist(n, base_edges, block_step):
    """Max cyclic distance realized by any tiled gate (the gate range r)."""
    r = 0
    for offset in range(0, n, block_step):
        for (i, j, _w) in base_edges:
            r = max(r, cyclic_dist((i + offset) % n, (j + offset) % n, n))
    return r


# ---------------------------------------------------------------------------
# Test patterns: (label, base_edges 0-indexed, block_step, period p, nominal r)
# ---------------------------------------------------------------------------
PATTERNS = [
    # four-layer brickwall family: per 3-block edges (1,2,1),(1,3,2) -> 0-indexed
    ("four-layer pattern r=2 (p=3)", [(0, 1, 1), (0, 2, 2)], 3, 3, 2),
    # range-3 pattern, period-3
    ("range-3 (p=3)",       [(0, 1, 1), (0, 3, 2)], 3, 3, 3),
    # range-4 pattern, period-4
    ("range-4 (p=4)",       [(0, 2, 1), (0, 4, 2)], 4, 4, 4),
    # range-5 pattern, period-2 (single edge per block at distance 5)
    ("range-5 (p=2)",       [(0, 5, 1)],            2, 2, 5),
]

LAYERS = list(range(1, 11))   # depth L = 1..10


def run():
    print("=" * 78)
    print("Diagonal brickwall: bandwidth = gate range at every depth")
    print("=" * 78)
    q = 3
    all_ok = True

    for label, base_edges, step, p, r_nominal in PATTERNS:
        n = step * 8                       # 8 blocks: large enough, p | n
        r = base_edges_max_dist(n, base_edges, step)
        bandwidths = []
        periods_ok = True
        for L in LAYERS:
            G = build_diagonal_brickwall(n, base_edges, step, L, q)
            R = cyclic_bandwidth(G, q)
            bandwidths.append(R)
            # period invariance is only meaningful when Gamma != 0 (full mod-q
            # cancellation gives the trivially period-p zero matrix)
            if G.any() and not is_period_p(G, p, q):
                periods_ok = False
        # CLAIM A: bandwidth <= r for EVERY depth (the no-go upper bound, depth-free)
        cap_ok = all(R <= r for R in bandwidths)
        # CLAIM B: the bound is tight -- the depth-free ceiling equals the gate range r
        ceiling_is_r = max(bandwidths) == r
        # CLAIM C: light-cone L*r is never approached (no depth growth) for L>=2
        lightcone = [L * r for L in LAYERS]
        no_growth = all(R < L * r for R, L in zip(bandwidths, LAYERS) if L >= 2)
        # honest annotation: depths where mod-q wrap cancellation drops R below r
        dips = [L for L, R in zip(LAYERS, bandwidths) if R < r]

        ok = cap_ok and ceiling_is_r and no_growth and periods_ok and (r == r_nominal)
        all_ok &= ok
        print(f"\n[{label}]  n={n}, gate range r={r}")
        print(f"  bandwidth(L) for L=1..10 : {bandwidths}")
        print(f"  (light-cone L*r would be : {lightcone})  <- depth-dependent, NOT observed")
        print(f"  R(L) <= r  for all L ....... {cap_ok}")
        print(f"  depth-free ceiling == r .... {ceiling_is_r}")
        print(f"  no light-cone growth ....... {no_growth}")
        print(f"  mod-q cancellation dips at L={dips}  (R<r; only ever LOWERS bandwidth)")
        print(f"  period-{p} invariant ........ {periods_ok}")
        print(f"  PASS ....................... {ok}")

    # Sanity: order-independence (commutativity) -- accumulation is order-free.
    # Build the canonical gate list, accumulate in original vs reversed order.
    print("\n" + "-" * 78)
    n = 24
    base_edges, step = [(0, 1, 1), (0, 2, 2)], 3
    gate_seq = []
    for offset in range(0, n, step):
        for (i, j, w) in base_edges:
            gate_seq.append(((i + offset) % n, (j + offset) % n, w))
    full = []
    cur = gate_seq
    for _ in range(4):
        full += cur
        cur = [((i + 1) % n, (j + 1) % n, w) for (i, j, w) in cur]
    G_fwd = np.zeros((n, n), dtype=np.int64)
    G_rev = np.zeros((n, n), dtype=np.int64)
    for (i, j, w) in full:
        G_fwd[i, j] = (G_fwd[i, j] + w) % q; G_fwd[j, i] = (G_fwd[j, i] + w) % q
    for (i, j, w) in reversed(full):
        G_rev[i, j] = (G_rev[i, j] + w) % q; G_rev[j, i] = (G_rev[j, i] + w) % q
    order_free = bool(np.array_equal(G_fwd, G_rev))
    all_ok &= order_free
    print(f"order-independence (commutativity): forward == reversed accumulation ... {order_free}")

    print("\n" + "=" * 78)
    print(f"ALL PASS: {all_ok}")
    print("=" * 78)
    return all_ok


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
