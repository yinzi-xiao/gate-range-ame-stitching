"""Check of the graph part of Theorem 1 (App. B), including its base cases n = 9, 12.

Goal: the 3-uniformity bound of the four-layer brickwall ("canonical") family

    min_{0 != a} wt_s([a | a Gamma]) >= 4   (n = 3m, m >= 3),

App. B proves it with a gap argument plus two cases, (a) and (b), at n = 9, 12.
This script confirms every claim that argument uses, and cross-checks against the exact
m_uniformity / sparse_distance_certificate in the library.

Local rule (bandwidth 2):

    (a Gamma)_j = sum_{i : cyc_dist(i,j) <= 2} a_i Gamma_{i,j}
                = a_{j-1} b_{+1}(j-1) + a_{j+1} b_{-1}(j+1)
                + a_{j-2} b_{+2}(j-2) + a_{j+2} b_{-2}(j+2)   (mod 3),

with band coefficients b_{±1}(r), b_{±2}(r) depending only on r = i mod 3.

The lemma's logic, all verified below:

  (0) Weight table: b_{±1}, b_{±2} are all nonzero and residue-3-periodic.

  (1) Gap confinement.  wt_s <= 3 forces h := wt(a) <= 3.
        h=1 -> wt_s = 5 (4-regular).
        h=2 and "h=3 with a gap >= 4" -> covered by the gap argument
            (max gap >= 4 yields two nonzero sites outside supp a).
      The only exceptions are h=3 with max gap <= 3.  Pigeonhole confines these to
      n - 3 <= 9, i.e. n in {9, 12}.  Confirmed by enumeration n=9..21.

  (2) Single-point isolation lemma (a).  If some support point r has
      right-gap >= 3 and left-gap >= 1 then (a Gamma)_{r+1} = a_r b_{+1}(r) != 0
      sits at r+1 notin S, so wt_s >= 4.  Verified to cover every exceptional h=3
      support EXCEPT the block-aligned (2,2,2) orbits {s, s+3, s+6} at n=9.

  (3) Block-aligned (2,2,2) lemma (b).  For S = {s, s+3, s+6} (s=0,1,2 at n=9),
      supp(a Gamma) subseteq S forces all three "pairwise sums" of (alpha,beta,
      gamma) to vanish -> alpha=beta=gamma=0, contradiction.  Symbolic over F_3.

Run:  python verify_brickwall_graph_part.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cws_muniformity import (  # noqa: E402
    canonical_graph_adjacency,
    band_coefficients,
    m_uniformity,
    sparse_distance_certificate,
)

MOD = 3
PASS = "PASS"
FAIL = "FAIL"


# ---------------------------------------------------------------------------
# Gap helpers on the ring Z_n
# ---------------------------------------------------------------------------

def cyclic_gaps(support, n):
    """For a support set on Z_n, return {r: (left_gap, right_gap)} (empty-run lengths)."""
    Sset = set(int(x) % n for x in support)
    gaps = {}
    for r in Sset:
        rg = 0
        j = (r + 1) % n
        while j not in Sset:
            rg += 1
            j = (j + 1) % n
        lg = 0
        j = (r - 1) % n
        while j not in Sset:
            lg += 1
            j = (j - 1) % n
        gaps[r] = (lg, rg)
    return gaps


def max_gap(support, n):
    """Largest empty run.  Each gap is some point's right-gap, so the max over
    right-gaps is the global max gap."""
    g = cyclic_gaps(support, n)
    return max(rg for (_lg, rg) in g.values())


def a_gamma(a, Gamma):
    return (a @ Gamma) % MOD


def wt_s_of(a, Gamma, n):
    z = a_gamma(a, Gamma)
    return int(((a != 0) | (z != 0)).sum())


def min_wt_s_on_support(S, Gamma, n):
    """min wt_s over all a supported EXACTLY on S (every S-coordinate nonzero)."""
    S = sorted(S)
    best = n + 1
    best_a = None
    for vals in itertools.product(range(1, MOD), repeat=len(S)):
        a = np.zeros(n, dtype=np.int64)
        for p, v in zip(S, vals):
            a[p] = v
        w = wt_s_of(a, Gamma, n)
        if w < best:
            best = w
            best_a = a.copy()
    return best, best_a


# ---------------------------------------------------------------------------
# (0) Weight table
# ---------------------------------------------------------------------------

def check_band_table():
    print("=" * 72)
    print("(0) Weight table  (b_{+1}, b_{+2}, b_{-1}, b_{-2}) by residue r=i mod 3")
    print("=" * 72)
    # Weight table of Sec. III, in the order (b_+1, b_+2, b_-1, b_-2)
    ref = {0: (2, 1, 1, 2), 1: (1, 2, 2, 2), 2: (1, 2, 1, 1)}
    ok = True
    for n in (9, 12, 15):
        bc = band_coefficients(canonical_graph_adjacency(n))
        same = bc["band_coeffs"] == ref
        struct = (bc["symmetric"] and bc["zero_diagonal"] and bc["four_regular"]
                  and bc["cyclic_bandwidth"] == 2 and bc["period3_block_circulant"]
                  and bc["all_band_nonzero"])
        ok = ok and same and struct
        print(f"  n={n:2d}: coeffs match ref={same}, "
              f"structure(sym/diag0/4reg/bw2/period3/allnonzero)={struct}")
    print(f"  weight table vs reference + band structure : {PASS if ok else FAIL}")
    print(f"  -> b_+1 = (2,1,1), b_+2 = (1,2,2)  all nonzero")
    return ok


# ---------------------------------------------------------------------------
# (1) Gap confinement: exceptions are exactly h=3, maxgap<=3, n in {9,12}
# ---------------------------------------------------------------------------

def check_gap_confinement(ns=(9, 12, 15, 18, 21)):
    print("=" * 72)
    print("(1) Gap confinement  -- which supports the gap argument does not cover")
    print("=" * 72)
    ok = True
    escape_by_n = {}
    for n in ns:
        Gamma = canonical_graph_adjacency(n)

        # (1a) min wt_s over all wt(a)<=3 equals 4 (cross-check vs sparse certificate)
        min_seen = n + 1
        for h in (1, 2, 3):
            for S in itertools.combinations(range(n), h):
                w, _ = min_wt_s_on_support(S, Gamma, n)
                min_seen = min(min_seen, w)
        cert = sparse_distance_certificate(Gamma, None, max_x_weight=3)
        agree = (min_seen == 4 == cert["min_weight"])
        ok = ok and agree

        # (1b) h=1 always 5 ; h=2 always maxgap>=4 (endpoint covers it)
        h1_all5 = all(min_wt_s_on_support([v], Gamma, n)[0] == 5 for v in range(n))
        h2_maxgap = min(max_gap(S, n) for S in itertools.combinations(range(n), 2))
        h2_ok = h2_maxgap >= 4

        # (1c) exceptional h=3 supports = maxgap<=3
        escapers = [S for S in itertools.combinations(range(n), 3) if max_gap(S, n) <= 3]
        escape_by_n[n] = escapers
        # every exception still has min wt_s >= 4 (the thing we must prove combinatorially)
        esc_ok = all(min_wt_s_on_support(S, Gamma, n)[0] >= 4 for S in escapers)
        ok = ok and h1_all5 and h2_ok and esc_ok

        print(f"  n={n:2d}: min wt_s(wt(a)<=3)={min_seen} (sparse={cert['min_weight']}) "
              f"agree={agree} | h1=all5:{h1_all5} | h2 min-maxgap={h2_maxgap}(>=4:{h2_ok}) "
              f"| #exceptions h=3={len(escapers)} all wt_s>=4:{esc_ok}")

    confined = all(len(escape_by_n[n]) == 0 for n in ns if n >= 15)
    only_9_12 = confined and (len(escape_by_n.get(9, [])) > 0) and (len(escape_by_n.get(12, [])) > 0)
    ok = ok and only_9_12
    print(f"  exceptions exist only at n in {{9,12}} (none for n>=15): "
          f"{PASS if only_9_12 else FAIL}")
    return ok, escape_by_n


# ---------------------------------------------------------------------------
# (2) Single-point isolation lemma (a)
# ---------------------------------------------------------------------------

def is_block_aligned_222(S, n):
    """S = {s, s+3, s+6} for some s (the period-3 orbits), i.e. gaps (2,2,2)."""
    S = sorted(int(x) % n for x in S)
    return n == 9 and all(g == (2, 2) for g in cyclic_gaps(S, n).values())


def lemma_a_point(S, n):
    """Return an r in S with right-gap>=3 and left-gap>=1, else None."""
    g = cyclic_gaps(S, n)
    for r in sorted(g):
        lg, rg = g[r]
        if rg >= 3 and lg >= 1:
            return r
    return None


def check_lemma_a(escape_by_n):
    print("=" * 72)
    print("(2) Single-point isolation lemma (a): r with right-gap>=3, left-gap>=1")
    print("=" * 72)
    ok = True
    uncovered = {}
    for n in sorted(escape_by_n):
        Gamma = canonical_graph_adjacency(n)
        unc = []
        for S in escape_by_n[n]:
            r = lemma_a_point(S, n)
            if r is None:
                unc.append(tuple(sorted(S)))
                continue
            # verify: contributors of position r+1 that lie in S are exactly {r},
            # and Gamma[r, r+1] != 0  -> (aGamma)_{r+1} = a_r b_{+1}(r) != 0, r+1 notin S
            j = (r + 1) % n
            contributors_in_S = [i for i in set(S)
                                 if min((i - j) % n, (j - i) % n) <= 2]
            iso = (sorted(contributors_in_S) == [r]) and (Gamma[r, j] % MOD != 0) and (j not in set(S))
            ok = ok and iso
            if not iso:
                print(f"    !! n={n} S={sorted(S)} r={r}: isolation FAILED")
        uncovered[n] = unc
        n_cov = len(escape_by_n[n]) - len(unc)
        print(f"  n={n:2d}: {n_cov}/{len(escape_by_n[n])} exceptions covered by (a); "
              f"{len(unc)} uncovered")
    # the uncovered set must be EXACTLY the block-aligned (2,2,2) orbits
    only_block = True
    for n in uncovered:
        for S in uncovered[n]:
            if not is_block_aligned_222(S, n):
                only_block = False
                print(f"    !! uncovered non-block-aligned support n={n} S={S}")
    # and at n=9 there should be exactly 3 such orbits {0,3,6},{1,4,7},{2,5,8}
    block_orbits = sorted(uncovered.get(9, []))
    expect = [(0, 3, 6), (1, 4, 7), (2, 5, 8)]
    block_ok = (block_orbits == expect) and all(len(uncovered.get(n, [])) == 0 for n in uncovered if n != 9)
    ok = ok and only_block and block_ok
    print(f"  (a) covers all exceptions but the 3 block-aligned orbits at n=9: "
          f"{PASS if (only_block and block_ok) else FAIL}")
    print(f"      uncovered@n=9 = {block_orbits}")
    return ok, uncovered


# ---------------------------------------------------------------------------
# (3) Block-aligned (2,2,2) lemma (b): pairwise-sum contradiction over F_3
# ---------------------------------------------------------------------------

def _rank_mod(M, p):
    A = [[int(x) % p for x in row] for row in M.tolist()]
    rows = len(A)
    cols = len(A[0]) if rows else 0
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if A[i][c] % p != 0:
                piv = i
                break
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = pow(A[r][c], -1, p)
        A[r] = [(x * inv) % p for x in A[r]]
        for i in range(rows):
            if i != r and A[i][c] % p != 0:
                f = A[i][c]
                A[i] = [(A[i][k] - f * A[r][k]) % p for k in range(cols)]
        r += 1
        if r == rows:
            break
    return r


def check_lemma_b():
    print("=" * 72)
    print("(3) Block-aligned (2,2,2) lemma (b): supp(aGamma) ⊆ S forces a=0  [sympy/F_3]")
    print("=" * 72)
    n = 9
    Gamma = canonical_graph_adjacency(n)
    G = sp.Matrix(Gamma.tolist())
    al, be, ga = sp.symbols("alpha beta gamma")
    ok = True
    for s in (0, 1, 2):
        S = [s, (s + 3) % n, (s + 6) % n]
        Sset = set(S)
        a = sp.zeros(1, n)
        a[0, S[0]] = al
        a[0, S[1]] = be
        a[0, S[2]] = ga
        aG = (a * G).applyfunc(lambda e: sp.expand(e))
        offs = [j for j in range(n) if j not in Sset]
        # build the F_3 coefficient matrix M : (aGamma)_off = M @ (al,be,ga)
        rows = []
        exprs = []
        for j in offs:
            e = sp.expand(aG[0, j])
            exprs.append((j, e))
            rows.append([int(e.coeff(al)) % 3, int(e.coeff(be)) % 3, int(e.coeff(ga)) % 3])
        rk = _rank_mod(sp.Matrix(rows), 3)
        full = (rk == 3)
        ok = ok and full
        # show the three independent "pairwise sums" structure
        pretty = ", ".join(f"j{j}:({r[0]},{r[1]},{r[2]})" for (j, r) in zip(offs, rows))
        print(f"  orbit s={s}  S={S}: off-support coeff rows mod3 -> rank={rk} "
              f"(full=3 => only a=0): {PASS if full else FAIL}")
        print(f"     {pretty}")
    print(f"  all three n=9 block-aligned orbits force a=0 (wt_s>=4): {PASS if ok else FAIL}")
    return ok


# ---------------------------------------------------------------------------

def main():
    r0 = check_band_table()
    r1, escape_by_n = check_gap_confinement()
    r2, _ = check_lemma_a(escape_by_n)
    r3 = check_lemma_b()
    print("=" * 72)
    allok = r0 and r1 and r2 and r3
    print(f"OVERALL: {PASS if allok else FAIL}  "
          f"(band={r0}, gap-confine={r1}, lemma-a={r2}, lemma-b={r3})")
    print("=" * 72)
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
