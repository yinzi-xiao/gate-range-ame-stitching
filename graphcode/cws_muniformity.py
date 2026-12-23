"""
Qutrit CWS / m-uniformity distance criterion.

This module implements the Z_3 ("qutrit") version of the distance criterion of
Sudevan et al. (2025), Theorem 1, for codeword-stabilized (CWS) graph codes, and
ties it to the m-uniformity of the underlying graph state.

Background
----------
For a qudit graph state ``|G>`` with Z_d adjacency matrix ``Gamma`` the word
stabilizer is the row span of ``S_G = [I | Gamma]`` (generators
``S_v = X_v prod_u Z_u^{Gamma_{vu}}``).  Given a *linear* classical code
``C subset Z_d^n`` the CWS code is ``Q = span{ Z_c |G> : c in C }``, an additive
``[[n, k=dim C, ...]]`` stabilizer code.  Sudevan's Theorem 1, re-derived here
over ``Z_d`` for prime ``d`` (we use ``d = 3``), states:

    Q is a *pure* [[n, k, m+1]] code   <=>   min_{0 != w in W} wt_s(w) >= m+1,

where ``W = V_S + C'``, ``V_S`` is the symplectic row span of ``S_G``,
``C' = { [0 | c] : c in C }`` and ``wt_s`` is the symplectic (Pauli support)
weight.  Two facts make this computable:

* ``W`` equals the normalizer ``N(S_Q)`` of the code's stabilizer ``S_Q``
  (App. A of the paper), so ``min wt_s(W \\ {0})`` is the code
  distance whenever the code is pure, and ``min wt_s(W \\ S_Q)`` is the usual
  "minimum-weight logical operator" distance.
* The graph state is ``m``-uniform iff every non-trivial element of ``V_S`` has
  weight ``>= m+1`` (Sudevan Prop 1), i.e. ``m + 1 = min wt_s(V_S \\ {0})``.
  Since ``W superset V_S``, ``d <= m+1`` always, and ``d = m+1`` exactly when
  ``C'`` introduces no shorter vector -- the structural content of the check.

All heavy enumeration is done with ``numpy`` because the exact search ranges
over ``3^(n+k)`` operators (``~1.6e6`` for ``n=12, k=1``), which is impractical
with pure ``sympy``.  The symplectic-weight convention matches
``graph_tools.pauli_weight`` exactly (a coordinate counts iff its X- or Z-part
is non-zero mod d).
"""

from __future__ import annotations

import itertools
from typing import Dict, Optional, Tuple

import numpy as np
import sympy as sp

try:  # works both as ``graphcode.cws_muniformity`` and as a bare leaf module
    from .graph_tools import Graph, rotate_list
except ImportError:  # pragma: no cover - fallback for direct-on-path imports
    from graph_tools import Graph, rotate_list


# ---------------------------------------------------------------------------
# Small Z_p linear-algebra helpers (prime modulus only)
# ---------------------------------------------------------------------------

def _to_int_array(matrix, modulus: int = 3) -> np.ndarray:
    """Convert a sympy.Matrix / numpy array / nested list to int64 mod ``modulus``."""
    if isinstance(matrix, sp.Matrix):
        rows = [[int(matrix[r, c]) for c in range(matrix.cols)] for r in range(matrix.rows)]
        arr = np.array(rows, dtype=np.int64)
    else:
        arr = np.array(matrix, dtype=np.int64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr % modulus


def _rref_mod(matrix: np.ndarray, modulus: int = 3) -> Tuple[np.ndarray, list]:
    """Reduced row-echelon form over Z_p; return (rref_without_zero_rows, pivot_cols)."""
    A = matrix.copy() % modulus
    rows, cols = A.shape
    pivot_row = 0
    pivots: list = []
    for col in range(cols):
        sel = None
        for r in range(pivot_row, rows):
            if A[r, col] % modulus != 0:
                sel = r
                break
        if sel is None:
            continue
        A[[pivot_row, sel]] = A[[sel, pivot_row]]
        inv = pow(int(A[pivot_row, col]), -1, modulus)
        A[pivot_row] = (A[pivot_row] * inv) % modulus
        for r in range(rows):
            if r != pivot_row and A[r, col] % modulus != 0:
                A[r] = (A[r] - A[r, col] * A[pivot_row]) % modulus
        pivots.append(col)
        pivot_row += 1
        if pivot_row == rows:
            break
    return A[:pivot_row] % modulus, pivots


def _nullspace_mod(matrix: np.ndarray, modulus: int = 3) -> np.ndarray:
    """Basis (as rows) of the right null space ``{c : matrix @ c = 0 mod p}``."""
    R, pivots = _rref_mod(matrix, modulus)
    cols = matrix.shape[1]
    pivot_set = set(pivots)
    free_cols = [c for c in range(cols) if c not in pivot_set]
    basis = []
    for f in free_cols:
        vec = np.zeros(cols, dtype=np.int64)
        vec[f] = 1
        for ri, pc in enumerate(pivots):
            vec[pc] = (-R[ri, f]) % modulus
        basis.append(vec % modulus)
    if not basis:
        return np.zeros((0, cols), dtype=np.int64)
    return np.array(basis, dtype=np.int64)


# ---------------------------------------------------------------------------
# Symplectic enumeration
# ---------------------------------------------------------------------------

def symplectic_weights(operators: np.ndarray, n: int, modulus: int = 3) -> np.ndarray:
    """Symplectic (Pauli support) weight of each row ``[x | z]`` (matches pauli_weight)."""
    ops = operators % modulus
    x = ops[:, :n]
    z = ops[:, n:]
    return ((x != 0) | (z != 0)).sum(axis=1).astype(np.int64)


# Exact enumeration materializes a ``modulus**g x 2n`` array; guard against silent
# multi-GB blow-ups.  ~2e7 keeps n=12 (3^13) comfortable while flagging n>=15; there,
# use the sparse certificate instead of exact search.
_MAX_EXACT_ELEMENTS = 20_000_000


def enumerate_rowspan(generators, modulus: int = 3, max_elements: int = _MAX_EXACT_ELEMENTS) -> np.ndarray:
    """All ``modulus**g`` linear combinations of the ``g`` generator rows, mod ``modulus``."""
    gens = _to_int_array(generators, modulus)
    g = gens.shape[0]
    count = modulus ** g
    if count > max_elements:
        raise ValueError(
            f"Exact enumeration of {count} = {modulus}**{g} operators exceeds "
            f"max_elements={max_elements}; use "
            f"sparse_distance_certificate, or raise max_elements to override."
        )
    indices = np.arange(count, dtype=np.int64)
    coeff = np.empty((count, g), dtype=np.int32)
    for i in range(g):
        coeff[:, i] = (indices // (modulus ** i)) % modulus
    return (coeff @ gens.astype(np.int32)) % modulus


def min_symplectic_weight(generators, modulus: int = 3) -> Dict[str, object]:
    """Exact minimum non-zero symplectic weight over the Z_p row span of ``generators``.

    Returns ``{min_weight, spectrum}`` where ``spectrum`` maps weight -> count over
    all non-zero operators in the span.
    """
    gens = _to_int_array(generators, modulus)
    n = gens.shape[1] // 2
    span = enumerate_rowspan(gens, modulus)
    weights = symplectic_weights(span, n, modulus)
    nz = weights > 0
    if not nz.any():
        return {"min_weight": 0, "spectrum": {}}
    nz_weights = weights[nz]
    spectrum = {int(w): int(c) for w, c in zip(*np.unique(nz_weights, return_counts=True))}
    return {"min_weight": int(nz_weights.min()), "spectrum": spectrum}


# ---------------------------------------------------------------------------
# Graph state / classical code objects
# ---------------------------------------------------------------------------

def graph_stabilizer_matrix(gamma, modulus: int = 3) -> np.ndarray:
    """Word-stabilizer generators ``S_G = [I | Gamma]`` (rows ``S_v = X_v Z^{Gamma_v}``)."""
    Gamma = _to_int_array(gamma, modulus)
    n = Gamma.shape[0]
    return np.hstack([np.eye(n, dtype=np.int64), Gamma]) % modulus


def recover_classical_code(codespace_stabilizer, modulus: int = 3) -> np.ndarray:
    """Recover the linear classical code ``C`` from the codespace stabilizer ``S_Q``.

    Every generator of ``S_Q`` lies in the graph-stabilizer group, so its X-part is
    its coefficient vector over the graph generators.  An element ``g`` of the graph
    group stabilizes ``Z_c|G>`` for all ``c in C`` iff its X-part is orthogonal to
    ``C``; hence ``C^perp`` is exactly the row space of the X-parts of ``S_Q`` and
    ``C = (C^perp)^perp``.  Returns the ``k x n`` generator matrix of ``C``.
    """
    SQ = _to_int_array(codespace_stabilizer, modulus)
    n = SQ.shape[1] // 2
    c_perp, _ = _rref_mod(SQ[:, :n], modulus)   # basis of C^perp
    return _nullspace_mod(c_perp, modulus)      # C = (C^perp)^perp, shape k x n


def vs_plus_cprime(gamma, classical_code, modulus: int = 3) -> np.ndarray:
    """Generators of ``W = V_S + C'`` : stack ``[I | Gamma]`` over ``[0 | C]``."""
    Gamma = _to_int_array(gamma, modulus)
    n = Gamma.shape[0]
    S_G = graph_stabilizer_matrix(Gamma, modulus)
    C = _to_int_array(classical_code, modulus) if np.size(classical_code) else np.zeros((0, n), np.int64)
    if C.shape[0] == 0:
        return S_G % modulus
    C_prime = np.hstack([np.zeros((C.shape[0], n), dtype=np.int64), C]) % modulus
    return np.vstack([S_G, C_prime]) % modulus


# ---------------------------------------------------------------------------
# The three distance numbers + cross-check
# ---------------------------------------------------------------------------

def m_uniformity(gamma, modulus: int = 3) -> Dict[str, object]:
    """m-uniformity of the graph state: ``m + 1 = min wt_s(V_S \\ {0})``.

    Returns ``{m, min_weight, spectrum}``.
    """
    S_G = graph_stabilizer_matrix(gamma, modulus)
    result = min_symplectic_weight(S_G, modulus)
    result["m"] = result["min_weight"] - 1
    return result


def _symplectic_products(operators: np.ndarray, generators: np.ndarray, n: int, modulus: int) -> np.ndarray:
    """Matrix of symplectic products ``<op_i, gen_j> = x_op . z_gen - z_op . x_gen``."""
    xo, zo = operators[:, :n], operators[:, n:]
    xg, zg = generators[:, :n], generators[:, n:]
    return (xo @ zg.T - zo @ xg.T) % modulus


def cross_check(gamma, codespace_stabilizer, modulus: int = 3) -> Dict[str, object]:
    """Run the three independent distance computations on one graph code.

    Returns a dict with the m-uniformity number, the Sudevan ``V_S + C'`` minimum
    symplectic weight, the direct minimum-weight-logical distance, the stabilizer
    minimum weight (purity witness), the recovered ``k``, and consistency flags.
    """
    Gamma = _to_int_array(gamma, modulus)
    n = Gamma.shape[0]
    SQ = _to_int_array(codespace_stabilizer, modulus)
    # use an independent generating set for S_Q
    SQ_indep, _ = _rref_mod(SQ, modulus)
    k = n - SQ_indep.shape[0]

    # (B) m-uniformity over the graph stabilizer V_S
    mu = m_uniformity(Gamma, modulus)

    # (C) Sudevan W = V_S + C'
    C = recover_classical_code(SQ_indep, modulus)
    W = vs_plus_cprime(Gamma, C, modulus)
    span = enumerate_rowspan(W, modulus)
    weights = symplectic_weights(span, n, modulus)

    # classify each W element: it lies in S_Q iff symplectic-orthogonal to all of W
    # (because S_Q = N(S_Q) ∩ N(S_Q)^{⊥_s} and N(S_Q) = W).
    sympl = _symplectic_products(span, W, n, modulus)
    is_stab = (sympl == 0).all(axis=1)
    nz = weights > 0

    sudevan_min = int(weights[nz].min())
    logical_mask = nz & ~is_stab
    logical_min = int(weights[logical_mask].min()) if logical_mask.any() else None  # direct distance d
    stab_mask = nz & is_stab
    stab_min = int(weights[stab_mask].min()) if stab_mask.any() else None

    # W == N(S_Q): every W generator commutes with every S_Q generator, dims match
    comm = _symplectic_products(W, SQ_indep, n, modulus)
    w_is_normalizer = bool((comm == 0).all()) and (W.shape[0] == 2 * n - SQ_indep.shape[0])

    # Purity (non-degeneracy) is "no stabilizer element below the code distance d".
    # The distance is logical_min, NOT sudevan_min: sudevan_min = min(stab_min, logical_min),
    # so comparing against it would be near-tautological and mis-flag degenerate codes.
    pure = stab_min is None or logical_min is None or stab_min >= logical_min
    all_match = (logical_min is not None and mu["min_weight"] == sudevan_min == logical_min)

    return {
        "n": n,
        "k": int(k),
        "classical_code": C.tolist(),
        "m_uniformity_min_weight": int(mu["min_weight"]),
        "m": int(mu["m"]),
        "m_uniformity_spectrum": mu["spectrum"],
        "sudevan_min_weight": sudevan_min,
        "sudevan_spectrum": {int(w): int(c) for w, c in zip(*np.unique(weights[nz], return_counts=True))},
        "direct_distance": logical_min,
        "stabilizer_min_weight": stab_min,
        "is_pure": bool(pure),
        "W_equals_normalizer": w_is_normalizer,
        "all_three_match": bool(all_match),
    }


# ---------------------------------------------------------------------------
# Four-layer brickwall ("canonical") family wiring (n = 3*blocks, 4 rotated brickwall layers)
# ---------------------------------------------------------------------------

def canonical_graph_adjacency(n: int, layers: int = 4, modulus: int = 3) -> np.ndarray:
    """Z_3 adjacency of the canonical rotated-brickwall family.

    Mirrors ``brickwall_stabilizers.graph_common_stabilizers`` edge construction:
    per block of 3 vertices, edges ``(1,2,1)`` and ``(1,3,2)``; ``layers`` rounds,
    each a 1-step rotation of the previous edge list.
    """
    if layers < 1:
        raise ValueError("layers must be >= 1")
    graph = Graph(n, modulus)
    base_edges = [(1, 2, 1), (1, 3, 2)]
    gate_sequence = []
    for offset in range(0, n, 3):
        for i, j, weight in base_edges:
            gate_sequence.append(((i + offset - 1) % n + 1, (j + offset - 1) % n + 1, weight))
    current = gate_sequence
    for _ in range(layers):
        graph.add_edges(current)
        current = rotate_list(current, 1, n)
    return _to_int_array(graph.adjacency, modulus)


def analyze_canonical_family(n: int, layers: int = 4, modulus: int = 3) -> Dict[str, object]:
    """Build the canonical family at ``n`` and run the full three-way cross-check."""
    try:
        from .brickwall_stabilizers import graph_common_stabilizers
    except ImportError:  # pragma: no cover
        from brickwall_stabilizers import graph_common_stabilizers
    Gamma = canonical_graph_adjacency(n, layers=layers, modulus=modulus)
    SQ = graph_common_stabilizers(n, layers=layers)
    return cross_check(Gamma, SQ, modulus=modulus)


# ---------------------------------------------------------------------------
# Band structure, sparse distance certificate, pure-X / pure-Z logicals
# ---------------------------------------------------------------------------
#
# The proofs these functions support are in App. B and App. C of the paper.
# The canonical Gamma is a *3-block-circulant* (period-3, bandwidth-2, 4-regular)
# matrix; the structural facts below are what the d>=4 proof relies on.

def band_coefficients(gamma, modulus: int = 3) -> Dict[str, object]:
    """Verify the canonical Gamma is 3-block-circulant / banded and return its band.

    Checks Gamma is symmetric, has zero diagonal, is 4-regular, has cyclic
    bandwidth 2 (edges only between vertices at cyclic distance <= 2), and is
    invariant under the shift-by-3 permutation (period-3 block-circulant).  The
    returned ``coeffs`` maps residue ``i % 3`` to ``(b_{+1}, b_{+2}, b_{-1},
    b_{-2}) = (Gamma_{i,i+1}, Gamma_{i,i+2}, Gamma_{i,i-1}, Gamma_{i,i-2})``.

    The proof of 3-uniformity only needs ``b_{+2}`` and ``b_{-2}`` nonzero for
    every residue, so that ``(a Gamma)_{r+2} = a_r b_{+2}(r)`` never vanishes next to
    a gap; ``all_band_nonzero`` reports this.
    """
    Gamma = _to_int_array(gamma, modulus)
    n = Gamma.shape[0]
    symmetric = bool(np.array_equal(Gamma, Gamma.T))
    zero_diag = bool((np.diag(Gamma) == 0).all())
    regular = bool(((Gamma != 0).sum(axis=1) == 4).all())
    bandwidth = 0
    for i in range(n):
        for j in range(n):
            if Gamma[i, j]:
                bandwidth = max(bandwidth, min((i - j) % n, (j - i) % n))
    P = np.roll(np.eye(n, dtype=np.int64), 3, axis=0)  # shift-by-3 permutation
    period3 = bool(np.array_equal((P @ Gamma @ P.T) % modulus, Gamma))
    coeffs = {
        r: (int(Gamma[r, (r + 1) % n]), int(Gamma[r, (r + 2) % n]),
            int(Gamma[r, (r - 1) % n]), int(Gamma[r, (r - 2) % n]))
        for r in range(3)
    }
    all_band_nonzero = all(all(v != 0 for v in c) for c in coeffs.values())
    return {
        "n": n,
        "symmetric": symmetric,
        "zero_diagonal": zero_diag,
        "four_regular": regular,
        "cyclic_bandwidth": bandwidth,
        "period3_block_circulant": period3,
        "band_coeffs": coeffs,
        "all_band_nonzero": all_band_nonzero,
    }


def _sparse_x_parts(n: int, max_x_weight: int, modulus: int = 3):
    """Yield every X-part vector ``a`` with Hamming weight ``1..max_x_weight``."""
    for k in range(1, max_x_weight + 1):
        for positions in itertools.combinations(range(n), k):
            for vals in itertools.product(range(1, modulus), repeat=k):
                a = np.zeros(n, dtype=np.int64)
                for p, v in zip(positions, vals):
                    a[p] = v
                yield a


def sparse_distance_certificate(
    gamma,
    classical_code=None,
    max_x_weight: int = 3,
    modulus: int = 3,
) -> Dict[str, object]:
    """Lower-bound the code distance at ANY ``n`` by sparse X-part enumeration.

    Every operator ``[a | a Gamma + c]`` of symplectic weight ``w`` has X-part
    Hamming weight ``wt(a) <= w``.  So scanning *only* ``a`` with
    ``wt(a) <= max_x_weight`` (over all ``c`` in the classical code ``C``) is
    exhaustive for every operator of weight ``<= max_x_weight``.  If the minimum
    weight found over that set is ``> max_x_weight`` then ``W = V_S + C'`` has no
    operator of weight ``<= max_x_weight`` at all, i.e. ``min wt_s(W) >=
    max_x_weight + 1``.  Cost is ``O(n^{max_x_weight} * |C|)`` rather than
    ``modulus**(n+k)``, so unlike :func:`cross_check` it scales to large ``n``.

    ``classical_code=None`` certifies the pure graph stabilizer ``V_S`` (the
    m-uniformity / 3-uniform claim); passing the recovered ``C`` certifies the
    full code distance (graph + classical-code logicals together).

    Returns ``{min_weight, certifies_at_least, certified, witness_x_support}``.

    Interpreting ``min_weight`` (read this carefully -- it is the minimum over the
    *sparse set* ``{wt(a) <= max_x_weight}``, NOT necessarily the global minimum):

    * ``min_weight <= max_x_weight`` -> ``certified`` is False, but the value is the
      *exact* global minimum (every operator that light was enumerated), so the
      distance equals it.
    * ``min_weight == max_x_weight + 1`` -> ``certified`` is True AND exact: no
      operator of weight ``<= max_x_weight`` exists and one of weight
      ``max_x_weight + 1`` was found, so the distance is ``max_x_weight + 1``.
    * ``min_weight > max_x_weight + 1`` -> ``certified`` is True (lower bound
      ``>= max_x_weight + 1`` is proven), but the returned value is only the
      *sparse-set* minimum: a denser ``a`` (``wt(a) > max_x_weight``) may realize a
      strictly smaller operator, so do NOT read it as the true coset/code minimum.
      (Example: restricting to the
      ``c != 0`` cosets, the sparse value 6 at n=12 hid a true weight-4 logical.)
    """
    Gamma = _to_int_array(gamma, modulus)
    n = Gamma.shape[0]
    if classical_code is None or not np.size(classical_code):
        codewords = [np.zeros(n, dtype=np.int64)]
    else:
        C = _to_int_array(classical_code, modulus)
        # enumerate the whole linear code C (3^k elements) including 0
        codewords = [row % modulus for row in enumerate_rowspan(C, modulus)]
    best = n + 1
    best_support: Optional[list] = None
    for a in _sparse_x_parts(n, max_x_weight, modulus):
        aG = (a @ Gamma) % modulus
        for c in codewords:
            z = (aG + c) % modulus
            w = int(((a != 0) | (z != 0)).sum())
            if 0 < w < best:
                best = w
                best_support = sorted(int(i) for i in np.nonzero((a != 0) | (z != 0))[0])
    # a == 0 with c != 0 (pure-Z logicals) -- include them for completeness
    if classical_code is not None and np.size(classical_code):
        for c in codewords:
            w = int((c != 0).sum())
            if 0 < w < best:
                best = w
                best_support = sorted(int(i) for i in np.nonzero(c != 0)[0])
    return {
        "min_weight": int(best),
        "certifies_at_least": max_x_weight + 1,
        "certified": bool(best > max_x_weight),
        "witness_x_support": best_support,
    }


def sector_min_weights(gamma, classical_code, modulus: int = 3) -> Dict[str, object]:
    """X/Z decomposition of the logicals of ``W = V_S + C'``.

    Reports pure Pauli directions in the classical logical sector in the
    ``V_S + C'`` language, which separates X- and Z-parts:

    * **pure-Z**: operators ``[0 | c]``, ``c in C \\ {0}``.  These always exist
      (``C`` is nonzero by construction) and have weight ``min nonzero wt(c)``,
      which for the canonical ``011``-repetition code is ``2m = 2n/3``.
    * **pure-X**: operators ``[a | 0]`` with ``a Gamma = -c in C \\ {0}``.  These
      exist iff some nonzero codeword lies in the row space of ``Gamma``; when
      they do their weight is ``wt(a)``.

    This does not search graph-sector pure-X logicals: those satisfy
    ``a Gamma = 0`` and ``a not in C-perp``. In the canonical family, ``a=c0``
    gives such a logical whenever ``3`` does not divide ``n/3``. Therefore a
    false ``pure_x_exists`` here does not exclude all pure-X logicals.

    App. C proves when each kind exists.  ``pure_z`` is computed exactly; ``pure_x`` is searched over
    ``a`` with Hamming weight ``<= n`` only up to ``pure_x_max_search`` (returns
    ``None`` if no nonzero codeword is in the row space, else the lightest pure-X
    operator found, with ``pure_x_exact=True`` when the search was exhaustive).
    """
    Gamma = _to_int_array(gamma, modulus)
    n = Gamma.shape[0]
    C = _to_int_array(classical_code, modulus)
    nonzero_codewords = [row % modulus for row in enumerate_rowspan(C, modulus)
                         if (row % modulus != 0).any()]

    # pure-Z: lightest nonzero codeword
    pure_z = min(int((c != 0).sum()) for c in nonzero_codewords)

    # pure-X exists iff some nonzero codeword is in row space of Gamma
    R_g, _ = _rref_mod(Gamma, modulus)

    def _in_rowspace(b):
        R_aug, _ = _rref_mod(np.vstack([Gamma, b.reshape(1, -1)]), modulus)
        return R_aug.shape[0] == R_g.shape[0]
    solvable = any(_in_rowspace(c) for c in nonzero_codewords)

    pure_x: Optional[int] = None
    pure_x_exact = False
    if solvable:
        # lightest a with a Gamma a nonzero codeword; sparse search then widen
        codeset = {tuple(int(v) for v in c) for c in nonzero_codewords}
        cap = min(n, 8)
        for a in _sparse_x_parts(n, cap, modulus):
            if tuple(int(v) for v in (a @ Gamma) % modulus) in codeset:
                pure_x = int((a != 0).sum())
                break
        pure_x_exact = pure_x is not None and pure_x <= cap

    return {
        "n": n,
        "pure_x": pure_x,
        "pure_x_exists": bool(solvable),
        "pure_x_exact": bool(pure_x_exact),
        "pure_z": int(pure_z),
        "two_m": 2 * (n // 3),
    }


def canonical_pure_x_motif(n: int, modulus: int = 3) -> Optional[np.ndarray]:
    """Explicit classical-sector pure-X witness for the canonical family.

    Constructive proof that ``3 | m`` implies a pure-X logical exists (the
    sufficient direction of ``classical-sector pure-X exists <=> 3 | m``; App. C).
    Returns the X-part ``a`` of a pure-X
    logical ``[a | 0]``, i.e. a vector with ``a @ Gamma == c0`` where
    ``c0 = (0,1,1)`` repeated over the blocks, or ``None`` when ``3 ∤ m`` (no
    classical-sector pure-X logical then; a graph-sector witness still exists).

    The witness is the period-9 (period-3-in-blocks) vector whose three-block
    motif is ``((2,1,1),(1,0,0),(0,0,0))`` tiled ``m/3`` times -- well-defined on
    the ring exactly because ``3 | m``.  Its Hamming weight is ``4m/3``.
    """
    if n % 3 != 0:
        raise ValueError(f"n must be a multiple of 3, got {n}")
    m = n // 3
    if m % 3 != 0:
        return None
    motif = np.array([2, 1, 1, 1, 0, 0, 0, 0, 0], dtype=np.int64)  # 3 blocks
    return np.tile(motif, m // 3) % modulus


def layers_scan(
    n: int,
    layers_list: Tuple[int, ...] = (2, 3, 4, 5, 6),
    modulus: int = 3,
) -> Dict[int, Dict[str, int]]:
    """Exact m-uniformity of the canonical family as a function of brickwall depth.

    For each ``L`` in ``layers_list`` builds ``canonical_graph_adjacency(n, L)``
    and computes the exact ``m`` (= ``min wt_s(V_S) - 1``) plus the min/max vertex
    degree.  In the scans run so far, more layers never lift the graph state above
    3-uniform.
    """
    out: Dict[int, Dict[str, int]] = {}
    for L in layers_list:
        Gamma = canonical_graph_adjacency(n, layers=L, modulus=modulus)
        mu = m_uniformity(Gamma, modulus)
        deg = (Gamma != 0).sum(axis=1)
        out[L] = {
            "m": int(mu["m"]),
            "min_wt_VS": int(mu["min_weight"]),
            "min_degree": int(deg.min()),
            "max_degree": int(deg.max()),
        }
    return out
