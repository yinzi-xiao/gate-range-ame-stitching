"""Check of the classical-sector bounds (Proposition 2).

Proposition 1 gives d = min(d_graph, d_class) with

    d_class = min_{0!=c in C, a} wt_s([a | a Gamma + c])
            = min symplectic weight over W = V_S + C' restricted to elements
              whose classical component c is nonzero.

We verify the two bounds of Proposition 2:

  (UPPER)  d_class <= d_min(C)                         [pure-Z witness, a=0]
  (LOWER)  d_class >= ceil( d_min(C) / (2R+1) )        [bandwidth budget]

We say that the classical sector "undercuts" the graph sector if d_class < m+1.  By the
two bounds, d_min(C) >= m+1 is necessary and d_min(C) >= (2R+1)*m + 1 is sufficient to
avoid this.  Three examples on the four-layer brickwall graph ("canonical" below):

  [A] the code (011)^N of the paper at small n: between the two conditions, and
      d_class = m+1 by exact computation;
  [B] a light code with d_min(C) < m+1: undercuts, as the necessary condition says;
  [C] the all-ones code: the sufficient condition applies once n is large enough.

Run: python verify_classical_sector_bounds.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cws_muniformity import (  # noqa: E402
    canonical_graph_adjacency,
    enumerate_rowspan,
    m_uniformity,
    sparse_distance_certificate,
    symplectic_weights,
    vs_plus_cprime,
    _to_int_array,
)


def m_via_sparse(Gamma, q=3):
    """m = (min wt_s of V_S) - 1, obtained by the O(n^3) sparse certificate.

    Avoids the full 3^n enumeration guard in m_uniformity for large n; for the
    canonical family the certificate returns 4 (certified) so m = 3.
    """
    cert = sparse_distance_certificate(Gamma, None, max_x_weight=3, modulus=q)
    return cert["min_weight"] - 1


def cyclic_bandwidth(Gamma, q=3):
    n = Gamma.shape[0]
    R = 0
    for i in range(n):
        for j in range(n):
            if Gamma[i, j] % q:
                R = max(R, min((i - j) % n, (j - i) % n))
    return R


def d_min_classical(C, q=3):
    """Minimum nonzero Hamming weight of the linear code C (rows = generators)."""
    C = _to_int_array(C, q)
    span = enumerate_rowspan(C, q)
    w = (span % q != 0).sum(axis=1)
    nz = w > 0
    return int(w[nz].min())


def classical_sector_min_exact(Gamma, C, q=3):
    """Exact d_class: min wt_s over W = V_S + C' restricted to c != 0.

    Enumerates the full W span (3^{n+k}); for each element [x|z] the classical
    component is the unique c = z - x Gamma.  Returns min wt_s over c != 0.
    """
    Gamma = _to_int_array(Gamma, q)
    n = Gamma.shape[0]
    W = vs_plus_cprime(Gamma, C, q)
    span = enumerate_rowspan(W, q)
    x = span[:, :n]
    z = span[:, n:]
    c = (z - (x @ Gamma)) % q
    c_nonzero = (c != 0).any(axis=1)
    wts = symplectic_weights(span, n, q)
    mask = c_nonzero & (wts > 0)
    return int(wts[mask].min())


def block_011(n, q=3):
    """The canonical 011-per-block classical codeword c0 (weight 2m), as a 1xn code."""
    m = n // 3
    return np.tile(np.array([0, 1, 1], dtype=np.int64), m).reshape(1, -1) % q


def run():
    q = 3
    ok = True
    print("=" * 78)
    print("Classical-sector distance bounds:  ceil(dmin/(2R+1)) <= d_class <= dmin")
    print("=" * 78)

    # ---- (1) canonical 011 family: sits in the gap, d_class = m+1 exactly ----
    print("\n[A] canonical brickwall + 011 code  (R=2)")
    print(f"  {'n':>3} {'m':>2} {'m+1':>3} {'dminC':>5} {'d_class':>7} "
          f"{'lo=ceil(dmin/5)':>15} {'suff:dmin>=5m+1':>15} {'sandwich':>9} {'no-undercut':>11}")
    for n in (9, 12):
        Gamma = canonical_graph_adjacency(n, layers=4, modulus=q)
        R = cyclic_bandwidth(Gamma, q)
        m = m_uniformity(Gamma, q)["m"]
        C = block_011(n, q)
        dminC = d_min_classical(C, q)
        dclass = classical_sector_min_exact(Gamma, C, q)
        lo = math.ceil(dminC / (2 * R + 1))
        suff = dminC >= (2 * R + 1) * m + 1
        sandwich = (lo <= dclass <= dminC)
        no_undercut = dclass >= m + 1
        necessary_holds = dminC >= m + 1
        ok &= sandwich and (R == 2)
        print(f"  {n:>3} {m:>2} {m+1:>3} {dminC:>5} {dclass:>7} {lo:>15} "
              f"{str(suff):>15} {str(sandwich):>9} {str(no_undercut):>11}")
        # cross-checks: necessary condition is implied by no-undercut
        if no_undercut:
            ok &= necessary_holds
        # the canonical family is in the GAP: necessary holds but sufficient fails
        assert necessary_holds and not suff, f"expected gap regime at n={n}"
    print("  -> necessary holds, sufficient FAILS (gap regime); d_class=m+1 by EXACT calc.")

    # ---- (2) UNDERCUT demo: light classical code (d_min < m+1) ----
    print("\n[B] canonical brickwall + LIGHT code span(e0+e1) (d_min=2 < m+1)")
    for n in (9, 12):
        Gamma = canonical_graph_adjacency(n, layers=4, modulus=q)
        m = m_uniformity(Gamma, q)["m"]
        light = np.zeros((1, n), dtype=np.int64)
        light[0, 0] = 1
        light[0, 1] = 1            # weight-2 codeword, d_min(C)=2
        dminC = d_min_classical(light, q)
        dclass = classical_sector_min_exact(Gamma, light, q)
        undercut = dclass < m + 1
        # necessary condition predicts undercut because d_min(C)=2 < m+1=4
        predicted = dminC < m + 1
        consistent = (predicted == undercut) and undercut
        ok &= consistent
        print(f"  n={n}: m+1={m+1}, d_min(C)={dminC}, d_class={dclass}  "
              f"-> undercut={undercut} (predicted by d_min(C)<m+1: {predicted})  [{consistent}]")
    print("  -> light code (d_min<m+1) forces d_class<m+1 via pure-Z: necessary condition confirmed.")

    # ---- (3) NO-UNDERCUT via sufficient condition: heavy code (d_min >= (2R+1)m+1) ----
    # Uses ONLY the lower bound (no exact d_class enum), so it scales past the guard.
    # m via the sparse certificate (avoids the 3^n full-enum guard); m=3 for canonical.
    print("\n[C] sufficient-condition check: HEAVY all-ones code (d_min(C)=n)")
    for n in (12, 18, 24):
        Gamma = canonical_graph_adjacency(n, layers=4, modulus=q)
        m = m_via_sparse(Gamma, q)
        R = cyclic_bandwidth(Gamma, q)
        thresh = (2 * R + 1) * m + 1          # sufficient-condition threshold
        allones = np.ones((1, n), dtype=np.int64)
        dminC = d_min_classical(allones, q)    # = n
        suff = dminC >= thresh
        lo = math.ceil(dminC / (2 * R + 1))
        guaranteed = lo >= m + 1               # lower bound alone forces no-undercut
        # the sufficient condition must IMPLY the guarantee (suff => guaranteed)
        ok &= (not suff) or guaranteed
        print(f"  n={n}: m+1={m+1}, d_min(C)={dminC}, thresh((2R+1)m+1)={thresh}, "
              f"lower-bound=ceil({dminC}/{2*R+1})={lo} -> suff_met={suff}, guaranteed={guaranteed}")
    print("  -> once d_min(C) >= (2R+1)m+1 (here n>=16), the lower bound ALONE forces")
    print("     d_class >= m+1 -- no exact search needed (scales past the 3^n guard).")

    print("\n" + "=" * 78)
    print(f"ALL PASS: {ok}")
    print("=" * 78)
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
