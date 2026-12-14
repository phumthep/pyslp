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

## Development & Tests

```bash
uv run pytest
uv run ruff check
uv run ruff format --check
```
