# `SplitOptPy` v2.0 Refactoring & Optimization Summary

This document summarizes the architectural, performance, memory, and correctness improvements made across commits `47d24d0` through `1d60d97`, along with the rename from `pypolp`/`cisl-pypolp` to **`SplitOptPy`** (`splitoptpy`).

---

## 1. Goals & Design Principles

- **Fast enough for algorithm comparison in pure Python:** Eliminate Python/Pandas/dense-matrix bottlenecks so wall-clock time is dominated by the C/C++ LP/MIP solver rather than framework overhead.
- **Accessible to computational researchers:** Keep the decomposition logic readable, modular, and strictly aligned with the Google Python Style Guide (`ruff` lint & format enforced at 80-character line length).
- **Zero-license default workflow:** Support the latest **HiGHS** solver (`highspy`) natively while keeping **Gurobi** (`gurobipy`) as an optional extra.
- **Stateless, API-driven configuration:** Remove `user_config.ini` and global state so multiple experiments with different parameters can run safely side by side.

---

## 2. Summary of Changes by Milestone

### Milestone 1 — `uv` Packaging & Typed API Configuration (`47d24d0`)

- **Package management (`pyproject.toml`, `uv.lock`):**
  - Fixed the syntax error on the `scipy` dependency line in `pyproject.toml`.
  - Migrated to `uv` with `requires-python = ">=3.11"`.
  - Added `highspy>=1.8.0` alongside `numpy>=2.0.0`, `scipy>=1.13.0`, and `pandas>=2.2.0` as core dependencies.
  - Moved `gurobipy`, `matplotlib`/`mplcursors`, and `pyomo` into `[project.optional-dependencies]`, and added `pytest` and `ruff` under `[dependency-groups] dev`.
  - Configured Ruff (`[tool.ruff]`) for Google Python Style Guide rules (80-char lines, Google docstring convention, sorted imports).
- **Stateless configuration (`src/splitoptpy/config.py`, deleted `user_config.ini`):**
  - Removed `user_config.ini` and all module-level INI getters.
  - Added immutable, validated `@dataclass(frozen=True, slots=True)` containers: `SolverConfig` and `DWConfig`, each supporting `.replace(**kwargs)` for safe per-run parameter overrides.

### Milestone 2 — Sparse Problem Containers & Memory-Efficient Parsing (`00fb63d`)

- **Sparse internal representation (`src/splitoptpy/problem_class.py`):**
  - Replaced dense 5-DataFrame storage with CSC sparse structures:
    - `LinearProgram` (aliased as `OptProblem`): stores `A` as `scipy.sparse.csc_matrix` and 1D NumPy arrays for `c`, `rhs`, `senses`, `lb`, `ub`, `vtypes`. Provides `from_arrays(...)` and `from_dataframes(...)` adapters at the API boundary.
    - `MasterData` & `BlockData`: store only the sparse master constraints/master-only variables and each subproblem's `A_block` and `A_master` sparse slices.
    - `DWProblem`: holds `(master, blocks)` without retaining the full monolithic constraint matrix in memory. Includes `to_linear_program()` for on-demand reconstruction when benchmarking against a monolithic solver.
- **`O(nnz)` block decomposition & MPS/DEC parsing (`src/splitoptpy/parser.py`):**
  - Replaced the `O(m · n)` DataFrame loop in `get_col_order` with vectorized `O(nnz)` `infer_col_blocks` using `np.minimum.at` / `np.maximum.at` on CSC indices.
  - Replaced full dense matrix permutation copies with direct `O(m + n + nnz)` sparse slicing in `DWProblem.from_linear_program`.
  - `parse_mps` now reads MPS files with **HiGHS** by default (no Gurobi license required; optional `backend="gurobi"` preserved) and immediately frees the reader's C/C++ model after extracting NumPy/SciPy buffers.
  - `parse_mps_dec` immediately deletes the intermediate monolithic `LinearProgram` and runs `gc.collect()` once decomposed into `DWProblem`.
  - Hardened `parse_dec` against Windows/Unix line endings, comments, blank lines, and duplicate constraint assignments.
- **Problem builders (`src/splitoptpy/problems/`):**
  - Refactored `dantzig_wolfe.py`, `functions.py`, and `simple.py` (fixing the broken `pypolp.data_class` import in `simple.py`).
  - Added `generate_random_block_lp(...)` to generate feasible, bounded sparse block-diagonal LPs and MILPs directly in sparse format for scaling benchmarks.

### Milestone 3 — Vectorized HiGHS & Gurobi Solver Backends (`2acfcd4`)

- **Unified backend interface (`src/splitoptpy/optim.py`):**
  - Defined `SolveStatus` (`StrEnum`), `Solution`, `Proposal`, abstract `SolverBackend` (with context-manager `close()` cleanup), and factory functions `create_solver` / `create_solver_from_parts`.
- **`HighsBackend` (latest `highspy`):**
  - Loads CSC sparse models directly via `HighsLp` / `passModel` (including 0-column master models).
  - Uses single-call batched C++ APIs: `changeColsCost`, sparse `addCol`, `changeColsIntegrality`, and `changeColsBounds`.
  - Normalizes HiGHS dual rays (`-ray`) to the canonical Farkas convention ($f^\top A \ge 0$, $f^\top b < 0$) matching Gurobi, with automatic presolve-off fallback when presolve returns an ambiguous status or omits a ray.
  - Uses per-solve wall-clock timing (`time.perf_counter()`) instead of HiGHS's cumulative `getRunTime()`, and clears solver state when `warmstart=False`.
- **`GurobiBackend` (optional extra):**
  - Lazily imports `gurobipy` so `splitoptpy` runs cleanly without Gurobi installed.
  - Uses a dedicated `gp.Env` per model instance (thread-safe for parallel subproblems) and disposes both model and environment in `close()`.
  - Caches `Var` and `Constr` handles to eliminate repeated `getVars()`/`getConstrs()` calls, updates objectives in batch via `setAttr("Obj", ...)` (no Python `LinExpr` construction), adds sparse `gp.Column` entries, and extracts duals in one batch via `getAttr("Pi", ...)`.

### Milestone 4 — Refactored Dantzig-Wolfe Engine (`1d60d97`)

- **Sparse column staging & `O(1)` tracking (`src/splitoptpy/dw/record.py`):**
  - Removed duplicate `Ajs`/`cjs` matrix copies from `DWRecord`.
  - Replaced `O(N)` linear duplicate scans and `list.index()` lookups with `O(1)` dictionary lookups (`(block_id, dw_iter)`) and `O(1)` rounded-vector hash sets.
  - Stages only nonzero entries of `q_master = A_master @ x` plus the single convexity row (for extreme points).
- **Master problem (`src/splitoptpy/dw/master.py`):**
  - Unified master construction for instances both with and without master-only variables.
  - Tracks `BetaColumn` metadata directly so primal reconstruction, binary conversion, and weight rounding require zero regex parsing or Pandas `.apply()`/`.groupby()`.
- **Subproblems (`src/splitoptpy/dw/subproblems.py`):**
  - Pre-transposes `A_master` once to CSR for fast sparse matvec objective updates (`c - A_master^T @ lambdas`).
  - Added optional multithreaded solving (`parallel_subproblems=True`, `max_workers`) using `ThreadPoolExecutor`, defaulting each subproblem to `threads=1` to avoid CPU core oversubscription.
- **Dantzig-Wolfe loop (`src/splitoptpy/dw/dw.py`):**
  - Added optional **Wentges dual stabilization** (`stabilization_alpha`) with automatic misprice fallback to exact RMP duals to guarantee valid Lagrangian dual bounds and exact convergence.
  - Returns a structured `DWResult` dataclass (with `.to_dataframe()`), supports context-manager cleanup (`with DantzigWolfe(config) as dw:`), and exposes top-level imports in `src/splitoptpy/__init__.py`.

---

## 3. Bugs Fixed During Refactoring

| Area | v1.x Issue | v2.0 Fix |
| :--- | :--- | :--- |
| Master without MOV | `_get_master_model` created `n_subproblems` constraints instead of `master_size + n_subproblems`, omitted `model.update()`, and passed DataFrames to `setAttr`. | Unified `MasterProblem.from_dw_problem` builds `master_size + n_subproblems` rows directly via `SolverBackend`. |
| Subproblem relaxation | `if to_relax and get_dw_verbose(): self.model.relax()` gated relaxation on verbosity and discarded the returned model. | `relax()` mutates integrality in-place unconditionally via backend batch APIs. |
| Dual bound & gap math | `abs(master.objval)` corrupted dual bounds for negative objectives; reduced costs paired $\lambda_{t-1}$ subproblem objectives with $\alpha_t$. | Exact signed Lagrangian dual bound $z_{\text{RMP}} + \sum_j (v_j(\lambda_t) - \alpha_{t,j})$ computed from aligned iteration-$t$ duals. |
| Final iteration waste | `subproblems.update_solve` still ran when `dw_iter == MAXITER`. | Loop breaks immediately at `max_iter` without running unused pricing. |
| Phase I infeasibility | No check when no Farkas-improving column exists; could spin until `max_iter`. | Detects infeasibility immediately when no subproblem yields negative Farkas reduced cost. |
| Parameter handling | Missing `else` branch for `recover_integer`, ignored `master_timelimit`, and `to_record = get_gp_record` (missing `()`). | Replaced with validated `DWConfig` / `SolverConfig` dataclasses. |
| `get_objvals()` | Referenced nonexistent `self.primal_values`. | Returns `list(record.primal_objvals)`. |
| `problems/simple.py` | Imported nonexistent `pypolp.data_class`. | Updated to `pypolp.problem_class.LinearProgram`. |

---

## 4. Verification & Benchmark Snapshot

- **Automated tests (`tests/`):** 38 unit and end-to-end tests passing via `uv run pytest`, covering config validation, sparse decomposition, MPS/DEC roundtrips, HiGHS dual/Farkas/primal rays, `problem_01` (no MOV), `problem_02` (with MOV), random sparse LPs/MILPs, unbounded subproblems (extreme rays), infeasible problems, dual stabilization, and parallel subproblem solves.
- **Code quality:** 0 errors under `uv run ruff check` and `uv run ruff format --check`.
- **20-block sparse LP benchmark** (`20` blocks × `50` rows × `80` cols, `20` master rows, `10` MOVs, density `0.08`, HiGHS):

| Configuration | Iterations | Objective (Monolithic: `-18443.2528`) | Wall Time |
| :--- | :---: | :---: | :---: |
| Standard DW (sequential) | 26 | `-18443.2520` | `0.461 s` |
| Stabilized DW (`alpha=0.3`) | 23 | `-18443.2528` | `0.403 s` |
| Parallel DW (`4` threads) | 26 | `-18443.2520` | `0.245 s` |

Peak Python heap (`tracemalloc`): `0.40 MB` during problem build, `1.54 MB` total across all three runs.

---

## 5. Quick Migration Guide (v1.x → v2.0)

**Before (v1.x):**

```python
from pypolp.dw.dw import DantzigWolfe
from pypolp.dw.record import DWRecord
from pypolp.problems.dantzig_wolfe import problem_02

opt_problem, dw_problem = problem_02()
record = DWRecord()
record.fit(dw_problem)

dw = DantzigWolfe()  # read defaults from user_config.ini
dw.fit(dw_problem, record)
dw.solve(record)
objval, solution_df = dw.get_solution(record)
```

**After (v2.0):**

```python
from splitoptpy import DantzigWolfe, DWConfig, SolverConfig
from splitoptpy.problems.dantzig_wolfe import problem_02

lp, dw_problem = problem_02()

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

print(result.objval, result.dual_bound, result.rmp_gap)
solution_df = result.to_dataframe()
```
