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
  - Dualizes only coupling master constraints (`<=`, `>=`, `=`), automatically keeping pure master-only constraints inside a dedicated MOV subproblem LP to shrink dual dimensionality and preserve network feasibility.
  - Supports **Polyak**, **diminishing**, **normalized**, and **Adam** step-size rules, optional **Camerini-Fratta-Maffioli (CFM) deflected subgradients**, exact implied dual box bounds, ergodic primal averaging, and threaded parallel subproblem solves.
  - Shares the exact same sparse `DWProblem` and `SolverBackend` abstractions as Dantzig-Wolfe for direct apples-to-apples algorithm comparison.

- **Alternating Direction Method of Multipliers (ADMM):**
  - Implements provably convergent **2-block Sharing ADMM** with sparse per-block split variables (tracked only on each block's active coupling rows).
  - Exact `O(nnz)` closed-form Euclidean $z$-projection when no master-only variables exist, or a diagonal-Hessian $(y, s)$ QP when master-only variables are present.
  - Supports over-relaxation (`over_relaxation`), periodic Boyd et al. adaptive $\rho$ balancing, threaded parallel block QP solves, and HiGHS QP (`passHessian`) + Gurobi QP/MIQP backends.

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

### Lagrangian Relaxation Benchmark (LP Relaxation)

Automatic pure-MOV separation reduces the dualized coupling dimension by **63.5%** on Cambodia (`1,248 → 456`), **95.5%** on Laos (`3,168 → 144`), and **71.0%** on Thailand (`12,600 → 3,648`), keeping all pure-network constraints primal-feasible inside the MOV subproblem LP.

| Instance | Dual Dim (Pure-MOV Rows) | Method | Iters | Best Dual LB | Gap to Monolithic Opt | Wall Time (ms / iter) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Cambodia** (`925,690.51`) | 456 (792) | LR Polyak(`0.5`)+CFM (UB) | 261 | `0.00` | `100.00%` | `0.849 s` (`3.3 ms`) |
| | | LR Adam(`0.5`, seq) | 500 | `57,383.24` | `93.80%` | `1.895 s` (`3.8 ms`) |
| | | LR Adam(`0.5`, 4 threads) | 500 | `57,383.24` | `93.80%` | `1.858 s` (`3.7 ms`) |
| **Laos** (`408,467.68`) | 144 (3,024) | LR Polyak(`0.5`)+CFM (UB) | 300 | `303,495.84` | `25.70%` | `1.493 s` (`5.0 ms`) |
| | | LR Adam(`5.0`, seq) | 500 | `399,430.16` | **`2.21%`** | `2.427 s` (`4.9 ms`) |
| | | LR Adam(`5.0`, 4 threads) | 500 | `399,430.16` | **`2.21%`** | `2.341 s` (`4.7 ms`) |
| **Thailand** (`39,537,901.45`) | 3,648 (8,952) | LR Polyak(`0.5`)+CFM (UB, 4t) | 200 | `2,793,393.94` | `92.93%` | `13.262 s` (`66.3 ms`) |
| | | LR Adam(`1.0`, seq) | 300 | `1,742,798.47` | `95.59%` | `20.703 s` (`69.0 ms`) |
| | | LR Adam(`1.0`, 4 threads) | 300 | `1,742,798.47` | `95.59%` | `19.779 s` (`65.9 ms`) |

### Coupled Binary Knapsack MILP (Where LR Beats Monolithic HiGHS)

On strongly correlated coupled 0-1 knapsack MILPs (`generate_coupled_knapsack_milp`), monolithic branch-and-bound slows down rapidly as binary blocks grow, while parallel Lagrangian Relaxation decomposes into tiny independent knapsack subproblems and produces a dual bound strictly tighter than the LP relaxation:

| Instance (`blocks × vars`, `m₀`) | Monolithic LP Relaxation | Parallel LR Dual LB (4 threads) | Monolithic HiGHS MIP | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| `12 × 8` (`96` binary, `m₀=4`) | `-1,672.03` | **`-1,651.70`** (`0.47%` gap, `1.19 s`, 25 iters) | `-1,643.96` (`4.23 s`) | **3.5× faster** |
| `14 × 10` (`140` binary, `m₀=4`) | `-2,504.89` | **`-2,483.12`** (`4.07 s`, 50 iters) | *time limit* (`> 8.0 s`) | **> 2× faster** |
| `20 × 10` (`200` binary, `m₀=4`) | `-3,640.10` | **`-3,610.13`** (`5.57 s`, 50 iters) | *time limit* (`> 8.0 s`) | **> 1.4× faster** |

### Key Observations

- **~1,500× memory reduction on Thailand:** Sparse CSC parsing and immediate monolithic-matrix release keep Thailand's decomposed problem at `11.29 MB` in Python memory (vs. `17.11 GB` for a dense float64 constraint matrix), parsing and decomposing 151 blocks in `0.724 s`.
- **Negligible Python overhead:** On Thailand (`73` DW iterations × `151` subproblems = `11,023` LP solves), `98%+` of wall-clock time is spent inside the HiGHS C++ solver (`98.98 s` master + `~1.3 s` parallel subproblems vs. `< 2 s` total Python orchestration).
- **Dual stabilization & warm-starting in DW:** Wentges smoothing (`stabilization_alpha` in `0.3–0.5`) cuts iteration counts by `32–60%`, and LP subproblem warm-starting reduces subproblem solve time by `3.7–4.6×`.
- **DW vs. LR vs. ADMM trade-off:**
  - **Iteration cost:** LR avoids master solves and is **~21× faster per iteration** than DW on Thailand (`65.9 ms/iter` vs. `~1,400 ms/iter`).
  - **Dual conditioning:** On **Laos** (`144` coupling rows, moderate line limits), `LR Adam` reaches **`2.21%` gap in `2.34 s`** with no upper bound. On **Cambodia**, high-capacity zero-cost DC-OPF lines (`±11,223.9 MW`) create sharp diagonal ridges ($\mu_A = \mu_B$) where first-order LR stalls (`93.8%` gap at 500 iters), whereas **2-block Sharing ADMM** (`rho=10`, 4 threads) overcomes the ridge and reaches **`0.317%` error** (`928,622.72` vs. `925,690.51`) in `60` iterations (`19.91 s`), and **Dantzig-Wolfe** hits `0.0000%` gap in `0.630 s`.

## Development & Tests

```bash
uv run pytest
uv run ruff check
uv run ruff format --check
```
