"""
Tests for the qutrit CWS / m-uniformity distance criterion.

They import the modules directly, with graphcode/ on sys.path.
"""

from pathlib import Path
import sys

GRAPHCODE_DIR = Path(__file__).resolve().parents[1]
if str(GRAPHCODE_DIR) not in sys.path:
    sys.path.insert(0, str(GRAPHCODE_DIR))

import cws_muniformity as cm


def test_n12_three_way_distance_is_four():
    """Three independent computations all give d = 4 at n = 12."""
    r = cm.analyze_canonical_family(12, layers=4)
    assert r["k"] == 1
    assert r["m_uniformity_min_weight"] == 4   # min wt over V_S  => m = 3 (3-uniform)
    assert r["m"] == 3
    assert r["sudevan_min_weight"] == 4        # min symplectic wt over W = V_S + C'
    assert r["direct_distance"] == 4           # min-weight logical (W \ S_Q)
    assert r["is_pure"] is True
    assert r["W_equals_normalizer"] is True
    assert r["all_three_match"] is True


def test_classical_code_is_011_block_pattern():
    """Recovered classical code is the single 011-per-block codeword (k = 1)."""
    r = cm.analyze_canonical_family(12, layers=4)
    assert r["classical_code"] == [[0, 1, 1] * 4]


def test_exact_distances_for_small_n():
    """direct = m+1 = Sudevan gives 2, 2, 4, 4 for n = 3, 6, 9, 12."""
    expected_distance = {3: 2, 6: 2, 9: 4, 12: 4}
    expected_m = {3: 1, 6: 1, 9: 3, 12: 3}
    for n, d in expected_distance.items():
        r = cm.analyze_canonical_family(n, layers=4)
        assert r["direct_distance"] == d, n
        assert r["sudevan_min_weight"] == d, n
        assert r["m_uniformity_min_weight"] == d, n
        assert r["m"] == expected_m[n], n
        assert r["all_three_match"] is True, n
        assert r["is_pure"] is True, n


def test_degenerate_code_is_flagged_impure():
    """Purity must compare stab_min to the distance d (logical_min),
    not to sudevan_min (which = min(stab_min, d) and would mis-flag degenerate codes).

    The 111 pattern at n=6 is a [[6,1,3]]_3 code with a weight-2 stabilizer element:
    distance 3 but degenerate, so is_pure must be False and the three numbers must
    NOT all match (sudevan underestimates d for impure codes).
    """
    import numpy as np

    G = cm.canonical_graph_adjacency(6, layers=4)
    a = cm._nullspace_mod(np.ones((1, 6), dtype=np.int64))       # all a with a . (1...1) = 0
    r = cm.cross_check(G, np.hstack([a, (a @ G) % 3]))
    assert r["direct_distance"] == 3
    assert r["stabilizer_min_weight"] == 2
    assert r["sudevan_min_weight"] == 2          # = min(stab_min, d) underestimates d
    assert r["is_pure"] is False
    assert r["all_three_match"] is False


def test_enumeration_memory_guard_trips_for_large_sizes():
    """Exact enumeration beyond the safe size must raise (before allocating), not OOM."""
    import numpy as np
    import pytest

    too_big = np.zeros((16, 32), dtype=int)  # 3**16 = 43M > 20M guard -> raises immediately
    with pytest.raises(ValueError, match="sparse_distance_certificate"):
        cm.enumerate_rowspan(too_big, modulus=3)


def test_central_identity_is_symbolically_valid():
    """App. A: <w,s> = -c.a_s for symmetric Gamma, and V_S isotropic.

    Symbolic (ring-generic) check that the criterion over Z_3 rests on
    no field-specific cancellation: the identity holds for a symbolic
    symmetric adjacency and fails for a non-symmetric one.
    """
    import sympy as sp

    n = 4
    G = sp.zeros(n, n)
    for i in range(n):
        for j in range(i + 1, n):
            sym = sp.Symbol(f"g{i}{j}")
            G[i, j] = sym
            G[j, i] = sym
    a = sp.Matrix(1, n, lambda i, j: sp.Symbol(f"a{j}"))
    a_s = sp.Matrix(1, n, lambda i, j: sp.Symbol(f"s{j}"))
    c = sp.Matrix(1, n, lambda i, j: sp.Symbol(f"c{j}"))

    def sympl(xa, za, xb, zb):  # matches graph_tools.symplectic_product convention
        return (xa * zb.T - za * xb.T)[0, 0]

    # w = [a | aG + c] in W ;  s = [a_s | a_s G] in V_S(code stabilizer slice)
    lhs = sp.expand(sympl(a, a * G + c, a_s, a_s * G))
    rhs = sp.expand(-(c * a_s.T)[0, 0])
    assert sp.simplify(lhs - rhs) == 0                      # <w,s> = -c.a_s
    assert sp.simplify(sympl(a, a * G, a_s, a_s * G)) == 0  # V_S isotropic

    Gn = sp.Matrix(n, n, lambda i, j: 0 if i == j else sp.Symbol(f"h{i}{j}"))
    lhs_ns = sp.expand(sympl(a, a * Gn + c, a_s, a_s * Gn))
    assert sp.simplify(lhs_ns - rhs) != 0                   # symmetry is essential


# ---------------------------------------------------------------------------
# Band structure, distance for large n, pure-X / pure-Z logicals
# ---------------------------------------------------------------------------

def test_canonical_gamma_is_3block_circulant_banded():
    """Structural premise: Gamma is symmetric, 4-regular, bandwidth-2,
    period-3 block-circulant, with all band coefficients nonzero (the
    3-uniformity proof needs this)."""
    for n in (9, 12, 15, 18, 21):
        b = cm.band_coefficients(cm.canonical_graph_adjacency(n, layers=4))
        assert b["symmetric"] and b["zero_diagonal"] and b["four_regular"], n
        assert b["cyclic_bandwidth"] == 2, n
        assert b["period3_block_circulant"] is True, n
        assert b["all_band_nonzero"] is True, n


def test_sparse_certificate_proves_3uniform_for_large_n():
    """min wt_s(V_S) = 4 (3-uniform) certified at sizes that exceed exact
    enumeration's memory guard -- the sparse X-part scan is O(n^3), not 3^n."""
    for n in (9, 12, 15, 18, 21, 24, 27, 30):
        cert = cm.sparse_distance_certificate(
            cm.canonical_graph_adjacency(n, layers=4), None, max_x_weight=3)
        assert cert["min_weight"] == 4, n
        assert cert["certified"] is True, n   # min > 3  => 3-uniform proven


def test_sparse_certificate_proves_distance_four_for_large_n():
    """Full code distance d = 4 certified for the whole family n = 3m (m >= 3),
    including n >= 18 where exact W enumeration (3^(n+1)) is infeasible."""
    from brickwall_stabilizers import graph_common_stabilizers
    for n in (9, 12, 15, 18, 21, 24, 30):
        Gamma = cm.canonical_graph_adjacency(n, layers=4)
        C = cm.recover_classical_code(graph_common_stabilizers(n, layers=4))
        cert = cm.sparse_distance_certificate(Gamma, C, max_x_weight=3)
        assert cert["min_weight"] == 4, n
        assert cert["certified"] is True, n   # no logical of weight <= 3


def test_sparse_certificate_matches_exact_cross_check_small_n():
    """Where both are feasible, the sparse certificate equals the exact distance."""
    from brickwall_stabilizers import graph_common_stabilizers
    for n in (9, 12):
        Gamma = cm.canonical_graph_adjacency(n, layers=4)
        C = cm.recover_classical_code(graph_common_stabilizers(n, layers=4))
        exact = cm.cross_check(Gamma, graph_common_stabilizers(n, layers=4))["direct_distance"]
        sparse = cm.sparse_distance_certificate(Gamma, C, max_x_weight=3)["min_weight"]
        assert sparse == exact == 4, n


def test_layers_scan_m_is_capped_at_three():
    """m never exceeds 3 at the depths scanned here; once the
    graph is 4-regular (L >= 3) it sits at 3 in the bulk (n=12,15), and more
    layers never lift it -- at n=9 it even drops back to 2 at L=6."""
    scan12 = cm.layers_scan(12, layers_list=(2, 3, 4, 5, 6))
    assert all(v["m"] <= 3 for v in scan12.values())
    assert scan12[4]["m"] == 3 and scan12[6]["m"] == 3
    scan9 = cm.layers_scan(9, layers_list=(4, 6))
    assert scan9[4]["m"] == 3 and scan9[6]["m"] == 2   # drops back -> not 4-specific


def test_sector_min_weights_xz_asymmetry():
    """App. C: pure-Z logicals always weigh 2m; pure-X logicals exist only
    sporadically (here n=9,18) when a nonzero codeword lands in row(Gamma)."""
    from brickwall_stabilizers import graph_common_stabilizers
    expect_pure_x_exists = {9: True, 12: False, 15: False, 18: True}
    for n, exists in expect_pure_x_exists.items():
        Gamma = cm.canonical_graph_adjacency(n, layers=4)
        C = cm.recover_classical_code(graph_common_stabilizers(n, layers=4))
        sec = cm.sector_min_weights(Gamma, C)
        assert sec["pure_z"] == 2 * (n // 3), n          # pure-Z = 2m always
        assert sec["pure_x_exists"] is exists, n
    # when it exists the pure-X logical is lighter than the pure-Z one
    sec9 = cm.sector_min_weights(cm.canonical_graph_adjacency(9, 4),
                                 cm.recover_classical_code(graph_common_stabilizers(9, layers=4)))
    assert sec9["pure_x"] == 4 and sec9["pure_z"] == 6


def test_pure_x_exists_iff_three_divides_m():
    """App. C: a classical-sector pure-X logical exists iff 3 | m.

    Verifies the law and its two lemmas directly via rank checks (fast at any n,
    no slow common-stabilizer build): (P1) c0 = (011)*m is in ker(Gamma) for every
    m; (P2) c0.c0 = 2m; hence c0 in rowspace(Gamma)=ker^perp forces 2m==0 mod 3,
    i.e. 3|m (necessary direction, proved); the full law is checked numerically.
    """
    import numpy as np

    def in_rowspace(M, b):
        r1 = cm._rref_mod(M % 3)[0].shape[0]
        r2 = cm._rref_mod(np.vstack([M % 3, (b % 3).reshape(1, -1)]))[0].shape[0]
        return r1 == r2

    for n in range(9, 34, 3):
        m = n // 3
        G = cm.canonical_graph_adjacency(n, 4)
        c0 = np.array([0, 1, 1] * m, dtype=np.int64)
        assert np.all((c0 @ G) % 3 == 0), n                     # (P1) c0 in ker(Gamma)
        assert int((c0 @ c0) % 3) == (2 * m) % 3, n             # (P2) c0.c0 = 2m
        assert in_rowspace(G, c0) == (m % 3 == 0), n           # law: pure-X <=> 3|m


def test_pure_x_motif_realizes_logical_when_three_divides_m():
    """App. C, sufficient direction: when 3 | m the
    explicit period-9 motif ((2,1,1),(1,0,0),(0,0,0)) tiled m/3 times solves
    a @ Gamma = c0, giving a pure-X logical [a|0] of weight 4m/3; None when 3 ∤ m.
    """
    import numpy as np

    for n in range(9, 49, 3):
        m = n // 3
        G = cm.canonical_graph_adjacency(n, 4)
        a = cm.canonical_pure_x_motif(n)
        if m % 3 == 0:
            assert a is not None, n
            c0 = np.array([0, 1, 1] * m, dtype=np.int64)
            assert np.array_equal((a @ G) % 3, c0), n          # a Gamma = c0 (pure-X logical)
            assert int((a != 0).sum()) == 4 * m // 3, n        # weight 4m/3
        else:
            assert a is None, n                                # no pure-X logical when 3 ∤ m


def test_pure_x_motif_weight_matches_sector_minimum():
    """The motif realizes the lightest pure-X logical the sector search finds (4, 8, ...).

    Restricted to n where the motif weight 4m/3 is within sector_min_weights' Hamming
    search cap (min(n,8)): n=9 -> 4, n=18 -> 8.  For n>=27 the lightest pure-X already
    has weight 4m/3 > 8, beyond that helper's sparse search (it returns pure_x=None
    while pure_x_exists=True), so the equality is not testable there -- a limitation of
    the search cap, not of the motif (which a@Gamma=c0 confirms is a genuine logical).
    """
    from brickwall_stabilizers import graph_common_stabilizers
    for n in (9, 18):   # 3 | m and motif weight 4m/3 <= 8 (sector search cap)
        m = n // 3
        a = cm.canonical_pure_x_motif(n)
        sec = cm.sector_min_weights(cm.canonical_graph_adjacency(n, 4),
                                    cm.recover_classical_code(graph_common_stabilizers(n, layers=4)))
        assert int((a != 0).sum()) == 4 * m // 3 == sec["pure_x"], n


def test_min_symplectic_weight_matches_pauli_weight_convention():
    """The vectorized symplectic weight agrees with graph_tools.pauli_weight."""
    import sympy as sp
    from graph_tools import pauli_weight  

    rows = [
        [1, 0, 2, 0, 0, 1],   # X1 Z1^2 ... Z3  -> support {1,3}
        [0, 0, 0, 0, 0, 0],   # identity -> weight 0
        [2, 1, 0, 1, 1, 0],   # support {1,2,3}? check via pauli_weight
    ]
    n = 3
    span_like = cm._to_int_array(rows, 3)
    vec_weights = cm.symplectic_weights(span_like, n, 3).tolist()
    ref = [pauli_weight(sp.Matrix([row])) for row in rows]
    assert vec_weights == ref


# ---------------------------------------------------------------------------
# App. B: graph part  (n=9,12 base cases of min wt_s(V_S) >= 4)
# ---------------------------------------------------------------------------

def test_graph_part_of_brickwall_proof():
    """App. B: the n=9,12 base cases of the
    3-uniformity bound ``min wt_s(V_S) >= 4`` follow from a combinatorial argument.
    This test runs the checks of verify_brickwall_graph_part.py:

      * gap-confinement: the only supports the gap argument does not cover are
        h=3 with max gap <= 3, which pigeonhole confines to n in {9, 12};
      * Lemma (a) single-point isolation covers every such support except the three
        block-aligned (2,2,2) orbits {0,3,6}, {1,4,7}, {2,5,8} at n=9;
      * Lemma (b) forces those orbits' pairwise sums to vanish => a = 0.
    """
    scripts_dir = GRAPHCODE_DIR / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import verify_brickwall_graph_part as v

    assert v.check_band_table()

    ok_gap, escapers = v.check_gap_confinement(ns=(9, 12, 15))
    assert ok_gap
    # such supports (h=3, max gap <= 3) exist only at n=9 and n=12
    assert {n for n, esc in escapers.items() if esc} == {9, 12}

    ok_a, uncovered = v.check_lemma_a(escapers)
    assert ok_a
    # Lemma (a) leaves uncovered exactly the three block-aligned orbits at n=9
    assert sorted(uncovered[9]) == [(0, 3, 6), (1, 4, 7), (2, 5, 8)]
    assert all(not uncovered.get(n) for n in (12, 15))

    # Lemma (b): the block-aligned orbits' off-support image has full F_3 rank 3
    assert v.check_lemma_b()


# ---------------------------------------------------------------------------
# Corollary 1: a fixed band has constant min wt_s(V_S) for large n
# ---------------------------------------------------------------------------

def test_free_distance_constancy():
    """Corollary 1: for a fixed band, min wt_s(V_S(n)) equals the free distance d_free
    on the line for all large n.

    Runs the two fast checks of verify_free_distance_constancy.py: the value of d_free
    (brickwall 4, first band of Table I 5), and that a word with an empty window of at
    least 2R sites has the same weight for every n.
    """
    scripts_dir = GRAPHCODE_DIR / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import verify_free_distance_constancy as v3

    assert v3.mother_free_distance(v3.CANONICAL) == 4
    assert v3.mother_free_distance(v3.WITNESS) == 5
    assert v3.check_case_A(v3.CANONICAL)
    assert v3.check_case_A(v3.WITNESS)
