# SplitOptPy

Splitting and decomposition methods for large-scale optimization in Python, designed for computational researchers comparing algorithms across linear, mixed-integer, and structured optimization problems.

## Key Features

- **Dantzig-Wolfe Decomposition (DWD):**
  - Sparse internal representation (`scipy.sparse` CSC/CSR) with no monolithic dense matrix retained after decomposition.
  - **HiGHS** (`highspy`) supported out-of-the-box with zero commercial license required, plus optional **Gurobi** (`gurobipy`) backend.
  - Pure Python API configuration via immutable `DWConfig` / `SolverConfig` dataclasses (safe for concurrent experiments with different parameters).
  - Optional **Wentges dual stabilization** (`stabilization_alpha`) with misprice fallback and valid Lagrangian dual bounds.
  - Optional **threaded parallel subproblem solves** (`parallel_subproblems=True`).
  - Fast `O(nnz)` MPS + GCG DEC parsing (`parse_mps_dec`) using HiGHS or Gurobi.

- **Lagrangian Relaxation (LR):**
  - Dualizes master coupling constraints (`<=`, `>=`, `=`) with automatic sign projection and unbounded-ray repair (for both subproblems and master-only variables).
  - Supports **Polyak**, **diminishing**, and **normalized** step-size rules, optional **Camerini-Fratta-Maffioli (CFM) deflected subgradients**, ergodic primal averaging, and threaded parallel subproblem solves.
  - Shares the exact same sparse `DWProblem` and `SolverBackend` abstractions as Dantzig-Wolfe for direct apples-to-apples algorithm comparison.

## Installation (with `uv`)

```bash
git clone https://github.com/<your-username>/SplitOptPy.git
cd SplitOptPy
uv sync
```

Optional extras:

```bash
uv sync --extra gurobi  # Optional Gurobi backend
uv sync --extra viz     # Optional matplotlib / mplcursors plotting tools
```

## Quick Start

```python
from splitoptpy import DantzigWolfe, DWConfig, SolverConfig
from splitoptpy.problems.dantzig_wolfe import problem_01

lp, dw_problem = problem_01()

config = DWConfig(
    max_iter=200,
    rmp_gap_tol=1e-4,
    stabilization_alpha=0.2,
    parallel_subproblems=True,
    master=SolverConfig(backend="highs", warmstart=True),
    subproblem=SolverConfig(backend="highs", warmstart=False),
)

with DantzigWolfe(config) as dw:
    dw.fit(dw_problem)
    result = dw.solve()

print(f"Objective: {result.objval:.6f} (gap: {result.rmp_gap:.4f}%)")
print(result.to_dataframe())
```

## Benchmark: PowNet Power-System Models (LP Relaxation)

Three real-world PowNet unit-commitment instances (**Cambodia**, **Laos**, and **Thailand**) were solved as linear programs (`relax_subproblems=True` / `relax=True`, `rmp_gap_tol=1e-4%`) using `highspy 1.16.1`.

### Instance Size & Sparse Memory Footprint

| Instance | Rows × Cols | NNZ | Blocks ($K$) | Master Rows | MOVs | `parse_mps_dec` Time | Retained Sparse Heap | Equivalent Dense `A` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cambodia** | 5,118 × 5,232 | 16,398 | 18 | 1,248 | 2,208 | `0.090 s` | `1.22 MB` (`2.41 MB` peak) | `0.21 GB` |
| **Laos** | 4,204 × 8,040 | 16,162 | 5 | 3,168 | 7,200 | `0.103 s` | `1.39 MB` (`2.81 MB` peak) | `0.27 GB` |
| **Thailand** | 44,556 × 48,000 | 165,346 | 151 | 12,600 | 22,632 | `0.724 s` | `11.29 MB` (`23.23 MB` peak) | `17.11 GB` |

### Monolithic HiGHS vs. Dantzig-Wolfe (`subproblem.warmstart=True`)

Every Dantzig-Wolfe run converged to **`0.00000%` relative objective error** and **`0.0000%` RMP gap** relative to monolithic HiGHS.

| Instance | Method | Iterations | Objective Value | Wall Time (Fit + Solve) | Master / Subp Solver Time |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Cambodia** | Monolithic HiGHS | 2,757 (simplex) | `925,690.5081` | `0.151 s` (solve) | — |
| | DW standard (seq) | 91 | `925,690.5081` | `1.511 s` | `0.970 s` / `0.374 s` |
| | DW stabilized (`alpha=0.3`, seq) | 62 | `925,690.5081` | `0.751 s` | `0.409 s` / `0.229 s` |
| | DW stabilized (`alpha=0.3`, 4 threads) | 62 | `925,690.5081` | **`0.630 s`** | `0.392 s` / `0.525 s` (sum) |
| **Laos** | Monolithic HiGHS | 2,690 (simplex) | `408,467.6773` | `0.038 s` (solve) | — |
| | DW standard (seq) | 97 | `408,467.6773` | `0.776 s` | `0.543 s` / `0.127 s` |
| | DW stabilized (`alpha=0.3`, seq) | 39 | `408,467.6773` | `0.299 s` | `0.198 s` / `0.052 s` |
| | DW stabilized (`alpha=0.3`, 4 threads) | 39 | `408,467.6773` | **`0.296 s`** | `0.203 s` / `0.109 s` (sum) |
| **Thailand** | Monolithic HiGHS | 32,356 (simplex) | `39,537,901.4455` | `15.812 s` (solve) | — |
| | DW stabilized (`alpha=0.3`, 4 threads) | 79 | `39,537,901.4455` | `121.049 s` | `117.355 s` / `5.772 s` (sum) |
| | DW stabilized (`alpha=0.5`, 4 threads) | 73 | `39,537,901.4455` | **`102.300 s`** | `98.980 s` / `4.985 s` (sum) |

### Key Observations

- **~1,500× memory reduction on Thailand:** Sparse CSC parsing and immediate monolithic-matrix release keep Thailand's decomposed problem at `11.29 MB` in Python memory (vs. `17.11 GB` for a dense float64 constraint matrix), parsing and decomposing 151 blocks in `0.724 s`.
- **Negligible Python overhead:** On Thailand (`73` DW iterations × `151` subproblems = `11,023` LP solves), `98%+` of wall-clock time is spent inside the HiGHS C++ solver (`98.98 s` master + `~1.3 s` parallel subproblems vs. `< 2 s` total Python orchestration).
- **Dual stabilization & warm-starting:** Wentges smoothing (`stabilization_alpha` in `0.3–0.5`) cuts iteration counts by `32–60%`, and LP subproblem warm-starting reduces subproblem solve time by `3.7–4.6×`.
- **Bottleneck insight for algorithm design:** On Thailand, the restricted master problem dominates runtime (`97%` of wall time) because `12,600` coupling rows and `22,632` master-only variables remain in the master, making stabilization and master column management the primary levers for speeding up decomposition on large power networks.

## Development & Tests

```bash
uv run pytest
uv run ruff check
uv run ruff format --check
```
