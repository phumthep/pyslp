# SplitOptPy

Splitting and decomposition methods for large-scale optimization in Python, designed for computational researchers comparing algorithms across linear, mixed-integer, and block-angular optimization problems.

## Key Features

- **Dantzig-Wolfe Decomposition (`DantzigWolfe`):**
  - Sparse internal representation (`scipy.sparse` CSC/CSR) with no monolithic dense matrix retained after decomposition.
  - **HiGHS** (`highspy`) supported out-of-the-box with zero commercial license required, plus optional **Gurobi** (`gurobipy`) backend.
  - Two master algorithms: **Two-Phase Simplex RMP** with serious-step **Wentges dual stabilization** (`stabilization_alpha`), and single-phase **Proximal Bundle Dual QP** (`master_method="bundle"`) with Kiwiel adaptive step-size control.
  - **Column pool management** (`col_age_limit`, `pool_pricing`) with aging, reduced-cost pruning, and zero-cost inactive-pool re-pricing.
  - **Certified MIP dual bounds** (`Solution.dual_bound`) supporting safe inexact MIP pricing, relaxed/restored integer master-only variables (MOVs), and active primal recovery (`reoptimize_with_binary_weights`, `reoptimize_with_repricing_rounding`).
  - Optional **threaded parallel subproblem solves** (`parallel_subproblems=True`) and fast `O(nnz)` MPS + GCG DEC parsing (`parse_mps_dec`).

- **Original-Space Branch-and-Price (`BranchAndPrice`):**
  - Exact MILP tree search combining Dantzig-Wolfe column generation (`simplex` or `bundle`) with original-space branching on block and MOV integer variables (`best_first`, `depth_first`, `hybrid`).
  - Memory-bounded design using delta-only tree nodes, persistent `MasterProblem` LP skeleton (`reset_betas()`) and persistent `Subproblems` (`set_var_bounds()`), FIFO-capped sparse column pool reuse (`max_pool_size`), and depth-first plunging (`max_open_nodes`).

- **Lagrangian Relaxation (`LagrangianRelaxation`, `SurrogateLagrangianRelaxation`, `CuttingPlaneLR`):**
  - Dualizes only coupling master constraints (`<=`, `>=`, `=`), keeping pure master-only constraints primal-feasible inside a dedicated MOV subproblem.
  - **First-order LR:** Polyak, diminishing, normalized, and Adam step rules with optional CFM deflected subgradients and ergodic primal averaging.
  - **Surrogate Lagrangian Relaxation (`SLBLR`):** Updates multipliers after solving a single block subproblem per iteration with convergence guarantees and zero master LP solves.
  - **Multi-Cut Trust-Region `CuttingPlaneLR`:** Disaggregated cutting-plane master with $\ell_\infty$ trust-region management, exact unbounded-ray feasibility cuts, and optional interior-point (barrier) analytic centers.
  - **Active primal pool heuristic (`heuristic_freq`):** Solves a compact restricted proposal-pool MIP (`recover_primal_from_pool`) during dual iterations to certify feasible integer upper bounds live.

- **Alternating Direction Method of Multipliers (`ADMM`):**
  - Provably convergent **2-block Sharing ADMM** with sparse per-block split variables, exact `O(nnz)` closed-form Euclidean $z$-projection (when no MOVs exist) or diagonal-Hessian $(y, s)$ QP, over-relaxation, and Boyd et al. adaptive $\rho$ balancing.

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

## Benchmarks: Best-Fit Problem Families

Each decomposition method excels on a different problem structure. The benchmarks below use built-in generators from `splitoptpy.problems.dantzig_wolfe` with the open-source **HiGHS** backend (`highspy 1.16.1`, 4 worker threads where parallelized) so every result is directly reproducible with no external data files. For large-scale real-world power-system benchmarks (Cambodia, Laos, and Thailand), see [docs/pownet_benchmarks.md](docs/pownet_benchmarks.md).

### 1. Coupled 0-1 Binary Knapsack MILPs (`DantzigWolfe` Bundle/Simplex, `CuttingPlaneLR`, and `LagrangianRelaxation`)

On strongly correlated multi-block binary knapsack MILPs (`generate_coupled_knapsack_milp`, `m₀ = 4` coupling constraints), monolithic branch-and-bound struggles as block count grows, while convex-hull decomposition yields a dual bound far tighter than the LP relaxation and recovers high-quality integer solutions rapidly via the restricted proposal-pool heuristic (`heuristic_freq=5`).

| Instance (`blocks × vars`) | Method | Iters | Certified Dual LB | Feasible Integer UB | Wall Time |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`12 × 8`** (`96` binaries, `LP = -1,672.03`) | Monolithic HiGHS MIP | — | `-1,643.96` | `-1,643.96` *(opt)* | `5.25 s` |
| | **DW Proximal Bundle** (`master_method="bundle"`) | 7 | **`-1,647.35`** *(0.000% dual gap)* | — | **`0.38 s`** (**13.8× faster**) |
| | **DW Simplex** (Wentges `alpha=0.2`) | 8 | **`-1,647.35`** *(0.000% dual gap)* | — | **`0.49 s`** (**10.7× faster**) |
| | **Multi-Cut `CuttingPlaneLR`** (`heuristic_freq=5`) | 7 | **`-1,647.35`** *(0.000% dual gap)* | **`-1,642.08`** *(0.32% gap)* | **`0.65 s`** (**8.1× faster**) |
| | **LR Polyak + CFM** (`heuristic_freq=5`) | 40 | `-1,647.53` | **`-1,643.61`** *(0.02% from opt)* | `5.64 s` |
| **`20 × 10`** (`200` binaries, `LP = -3,640.10`) | Monolithic HiGHS MIP (`10s` cap) | — | `-3,609.41` | `-3,606.66` *(time limit)* | `10.02 s` |
| | **DW Proximal Bundle** (`master_method="bundle"`) | 7 | **`-3,609.78`** *(0.0001% dual gap)* | — | **`0.74 s`** (**>13× faster**) |
| | **DW Simplex** (Wentges `alpha=0.2`) | 8 | **`-3,609.77`** *(0.0000% dual gap)* | — | **`0.92 s`** (**>10× faster**) |
| | **Multi-Cut `CuttingPlaneLR`** (`heuristic_freq=5`) | 7 | **`-3,609.78`** *(0.0002% dual gap)* | **`-3,606.83`** *(beats mono UB!)* | **`1.77 s`** (**>5.6× faster**) |
| | **LR Polyak + CFM** (`heuristic_freq=5`) | 40 | `-3,610.15` | **`-3,607.06`** *(beats mono UB!)* | `16.22 s` |

### 2. Generalized Assignment Problem MILPs (`DW Bundle`, `CuttingPlaneLR`, and `SurrogateLagrangianRelaxation`)

On Type-D Generalized Assignment Problem (GAP) benchmarks (`generate_gap_milp`: machine-capacity knapsack blocks coupled by `sum_m x_{m,j} = 1` job assignment equalities), convex-hull masters close **78%–85%** of the LP-to-MIP integrality gap in ~30 iterations, while `SLBLR` updates duals after solving only **one machine subproblem per iteration** (~`25 ms/iter`) with zero master LP/QP overhead.

| Instance (`machines × jobs`) | Method | Iters | Certified Dual LB | Feasible Integer UB | Wall Time |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **GAP `5 × 25`** (`LP = 1,144.89`) | Monolithic HiGHS MIP | — | `1,170.00` | `1,170.00` *(opt)* | `3.63 s` |
| | **DW Proximal Bundle** | 30 | **`1,164.40`** *(78% gap closed)* | — | **`2.41 s`** |
| | **Multi-Cut `CuttingPlaneLR`** | 30 | **`1,164.40`** | — | `2.88 s` |
| | **`SLBLR`** (`heuristic_freq=10`) | 80 | `1,085.98` | `1,287.00` | `3.02 s` |
| **GAP `8 × 35`** (`LP = 1,752.41`) | Monolithic HiGHS MIP | — | `1,795.00` | `1,795.00` *(opt)* | `8.90 s` |
| | **DW Proximal Bundle** | 31 | **`1,788.65`** *(85% gap closed)* | — | **`4.13 s`** (**2.2× faster**) |
| | **Multi-Cut `CuttingPlaneLR`** | 33 | **`1,788.52`** | — | `7.50 s` |
| | **`SLBLR`** (`heuristic_freq=10`) | 80 | `1,598.58` | `1,974.50` | **`1.97 s`** (`25 ms/iter`) |

### 3. Exact Global Optimality with Original-Space `BranchAndPrice`

When the root Dantzig-Wolfe relaxation has fractional integer variables, `BranchAndPrice` (`node_selection="hybrid"`, persistent Wentges `simplex` master LP skeleton, global column pool reuse) branches directly in original variable space to close the remaining integrality gap to certified global optimality matching monolithic HiGHS.

| Instance (`generate_coupled_knapsack_milp`) | LP Relaxation | Monolithic MIP Opt | B&P Nodes (Pruned) | Unique Cols | B&P UB / LB | Final Gap | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`5 × 5`** (`m₀=2`, `seed=11`) | `-463.82` | `-442.0895` | 13 (7) | 22 | **`-442.0895` / `-442.0895`** | **`0.0000%`** | `0.80 s` |
| **`6 × 6`** (`m₀=2`, `seed=42`) | `-689.83` | `-668.4973` | 29 (16) | 39 | **`-668.4973` / `-668.4973`** | **`0.0000%`** | `4.02 s` |
| **`8 × 6`** (`m₀=3`, `seed=7`) | `-904.31` | `-879.2565` | 200 (80) | 66 | **`-879.2565`** / `-879.4800` | `0.0254%` | `10.35 s` |

### 4. Sparse Block-Angular Continuous LP (`ADMM` vs. `DantzigWolfe`)

On block-angular continuous LPs with no master-only variables (`generate_random_block_lp`: `20` blocks × `20` vars, `m₀ = 10`, `n_mov = 0`, exact optimum `-5,253.1504`), **2-Block Sharing `ADMM`** uses an exact `O(nnz)` closed-form Euclidean $z$-projection with no master LP/QP solve, making it well-suited for decentralized / parallelizable splitting where low-to-moderate accuracy (`< 0.01%`) is sufficient, while **Dantzig-Wolfe** achieves machine-precision LP optimality.

| Method | Iterations | Objective Value | Relative Error | Wall Time (ms / iter) |
| :--- | :---: | :---: | :---: | :---: |
| **2-Block Sharing `ADMM`** (`over_relaxation=1.6`, adaptive $\rho$, 4 threads) | 200 | `-5,252.7333` | **`0.0079%`** | `0.83 s` (`4.2 ms/iter`) |
| **Dantzig-Wolfe (`simplex`, Wentges `alpha=0.2`, 4 threads)** | 14 | **`-5,253.1504`** | **`0.0000%`** | `0.06 s` (`4.3 ms/iter`) |

### Algorithm Selection Guide

| Problem Regime | Recommended Method |
| :--- | :--- |
| Loosely coupled MILPs with small-to-moderate coupling rows (knapsack, GAP, facility location) | `DantzigWolfe(master_method="bundle")` or `CuttingPlaneLR(heuristic_freq=5)` |
| Large-scale MILPs with thousands of continuous MOVs (e.g., network/unit-commitment models) | `DantzigWolfe(master_method="simplex", stabilization_alpha=0.2..0.5, col_age_limit=15)` + `recover_primal_by_repricing` |
| Certified exact global MILP optimum on tight-gap block-angular models | `BranchAndPrice` (`node_selection="hybrid"`, `reuse_columns=True`) |
| Many blocks where solving all subproblems per iteration is too costly | `SurrogateLagrangianRelaxation` (`SLBLR`) |
| Decentralized / parallelizable continuous LPs or ill-conditioned dual ridges without a simplex master | `ADMM` (2-Block Sharing ADMM with `over_relaxation=1.6`) |

## Documentation

- [PowNet Power-System Benchmarks](docs/pownet_benchmarks.md) — Full LP & MILP benchmarks on Cambodia, Laos, and Thailand unit-commitment instances (including memory profiling).
- [Algorithmic Improvements & Roadmap](docs/algorithmic_improvements.md) — Detailed mathematical descriptions of Milestones 1–5, stabilization methods, heuristics, and Branch-and-Price memory/runtime trade-offs.
- [Architecture Guide](docs/architecture.md) — Module layout, sparse data/memory flow, solver sign conventions, and researcher extension points.

## Development & Tests

```bash
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
```
