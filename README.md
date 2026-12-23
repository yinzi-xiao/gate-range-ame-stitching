# Gate range controls code distance in diagonal AME stitching: code

Verification scripts and the supporting library for the paper

> **Gate range controls code distance in diagonal AME stitching**
> Yinzi Xiao, Johannes Blömer, Zahra Raissi, Stanisław Sołtan

The paper couples small codes derived from absolutely maximally entangled (AME) states
through diagonal controlled-phase gates on a ring. The resulting codes satisfy
`d <= 2R + 1`, where `R` is the gate range, at every circuit depth. The scripts here check
the numbers quoted in the paper and test its statements on explicit examples. The proofs
are in the paper.

## Install

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or newer. Three scripts also need the integer-programming solver Gurobi
(`pip install gurobipy`); they are marked below. The size-limited licence that comes with
the pip package is enough for them.

## Run

```bash
cd graphcode/scripts
python verify_brickwall_example.py
```

Each script in the table prints `PASS` on success, except the search, which prints the
bands it finds. The library tests run from the repository root with `pytest graphcode/tests`.

## Where each result is checked

| Paper item | Script | Gurobi |
|---|---|---|
| Sec. II C: AME(4,3) as a graph state, and the base code | `verify_ame43_graph_state.py` | |
| Theorem 1, App. B: `m = 3` and `d = 4` for `n = 9..30` (including the finite cases `3 <= N <= 7`), `d = 2` at `n = 3, 6`, layer scan of Fig. 4 | `verify_brickwall_example.py` | |
| App. B: the steps of the graph-part proof, including `n = 9, 12` | `verify_brickwall_graph_part.py` | |
| App. C, Proposition 3: pure-X logicals in the two sectors | `verify_brickwall_example.py` | |
| Sec. IV: the bandwidth never exceeds the gate range, at any depth | `verify_depth_independence.py` | |
| Proposition 2: bounds on the classical-sector distance | `verify_classical_sector_bounds.py` | |
| Theorem 3: eventual distance = logical free distance | `verify_logical_free_distance.py` | yes |
| Corollary 1: uniformity of a fixed band is constant for large `n` | `verify_free_distance_constancy.py` | |
| App. E, Table I: free distance of every listed band | `certify_table1.py` | yes |
| App. E, Table I: how the `q = 7` band was found | `search_period2_R4.py 7 9` | yes |
| App. F, Proposition 4: generalized Shor code | `verify_generalized_shor.py` | |

The scripts use the small library in `graphcode/`: `cws_muniformity.py` (uniformity, CWS
distance, brickwall family), `graph_tools.py` and `brickwall_stabilizers.py`.

Every script finishes within about a minute on a laptop, except the band search, which takes
about 15 minutes.

## License

MIT, see [LICENSE](LICENSE).

## Citation

Please cite the paper (arXiv identifier to be added on posting).
