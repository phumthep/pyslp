# `SplitOptPy` Architecture Guide

This guide describes the module layout, data flow, and extension points in `SplitOptPy` (`splitoptpy`) v2.0 for computational researchers.

---

## Module Overview

```text
src/splitoptpy/
├── __init__.py          # Public API exports
├── config.py            # Immutable SolverConfig and DWConfig dataclasses
├── problem_class.py     # Sparse LinearProgram, MasterData, BlockData, DWProblem
├── parser.py            # HiGHS/Gurobi MPS reader and O(nnz) DEC decomposer
├── optim.py             # SolverBackend abstraction (HighsBackend, GurobiBackend)
├── heuristics.py        # Proposal-pool MIP & original-space re-pricing heuristics
├── functions.py         # Small helper utilities (convexity names, integrality checks)
├── dw/
│   ├── record.py        # ProposalPQ and O(1) DWRecord
│   ├── master.py        # Restricted Master Problem (MasterProblem, BetaColumn)
│   ├── bundle.py        # ProximalBundleMaster (Kiwiel dual QP master)
│   ├── subproblems.py   # Pricing subproblems with sparse updates & threading
│   ├── dw.py            # DantzigWolfe coordinator and DWResult
│   └── branch_and_price.py # Original-space BranchAndPrice tree solver & result
├── lr/
│   ├── lr.py            # LagrangianRelaxation subgradient ascent and LRResult
│   ├── slblr.py         # SurrogateLagrangianRelaxation (SLBLR) and SLBLRResult
│   └── cutting_plane.py # CuttingPlaneLR (multi-cut trust-region master) and result
├── admm/
│   └── admm.py          # 2-Block Sharing ADMM and ADMMResult
└── problems/
    ├── dantzig_wolfe.py # Textbook problems (problem_01, problem_02) & random generator
    ├── simple.py        # Small optimal / infeasible / unbounded test LPs
    └── functions.py     # Array and DataFrame builder helpers
```

---

## Data & Memory Flow

```mermaid
flowchart LR
    MPS["MPS + DEC files<br/>or NumPy/Pandas"] --> LP["LinearProgram<br/>(sparse CSC)"]
    LP -->|"O(m + n + nnz)<br/>direct sparse slice"| DW["DWProblem<br/>(MasterData + BlockData[])"]
    LP -.->|"dropped immediately<br/>in parse_mps_dec"| GC["GC Freed"]
    DW --> M["MasterProblem<br/>(SolverBackend)"]
    DW --> S["Subproblems<br/>(SolverBackend[])"]
    M -->|"duals (lambda, alpha)<br/>or Farkas ray"| S
    S -->|"sparse ProposalPQ<br/>(P, nz_rows, nz_vals)"| R["DWRecord<br/>(O(1) dict & dedup)"]
    R -->|"add_column"| M
```

Key memory properties:
1. **No dense constraint matrices:** All constraint matrices (`LinearProgram.A`, `MasterData.A_mov`, `BlockData.A_block`, `BlockData.A_master`) are stored as `scipy.sparse.csc_matrix` (and `A_master.T` cached once as CSR for pricing matvecs).
2. **No monolithic retention:** `parse_mps_dec` frees both the solver's MPS reader and the intermediate `LinearProgram` as soon as `DWProblem` is constructed.
3. **No duplicate subproblem matrices:** `DWRecord` does not copy `c_j` or `A_master_j`; projections are computed from `Subproblem.block` directly.
4. **Explicit native cleanup:** `SolverBackend`, `MasterProblem`, `Subproblems`, `DantzigWolfe`, and `BranchAndPrice` all provide `.close()` (and context manager support) to release C/C++ solver memory promptly.
5. **Memory-bounded Branch-and-Price:** Open tree nodes store only compact variable-bound deltas; one persistent `MasterProblem` LP skeleton (preserving MOV columns and simplex basis via `reset_betas()`) and one persistent `Subproblems` collection are reused across all nodes via in-place `set_var_bounds()`; per-node bundle QP solvers are closed immediately; and global column reuse is capped by `BranchAndPriceConfig.max_pool_size` (with optional depth-first plunging via `max_open_nodes`).

---

## Solver Sign Conventions

All backends implementing `SolverBackend` must follow these canonical conventions for minimization problems ($\min c^\top x$):

| Case | Return Value | Mathematical Convention |
| :--- | :--- | :--- |
| `SolveStatus.OPTIMAL` | `get_duals()` → $\pi$, `Solution.dual_bound` | Standard LP duals: $\pi_i \le 0$ for $\le$, $\pi_i \ge 0$ for $\ge$, strong duality $\pi^\top b = c^\top x^*$. For MILPs, `Solution.objval` is the incumbent upper bound while `Solution.dual_bound` is the certified global lower bound (`mip_dual_bound` / `ObjBound`). |
| `SolveStatus.INFEASIBLE` | `get_duals()` → $f$ | Canonical Farkas dual ray: $f^\top A \ge 0$ (for $x \ge 0$) and $f^\top b < 0$. A new column $q$ breaks infeasibility when $f^\top q < 0$. |
| `SolveStatus.UNBOUNDED` | `Solution.x` → $r$ (`is_ray=True`) | Unbounded primal ray: $c^\top r < 0$, $A r \le 0$ (for $\le$ rows), $r \ge 0$. |

*Note:* HiGHS returns dual rays with opposite sign ($y^\top A \le 0, y^\top b > 0$), so `HighsBackend.optimize()` negates the ray (`-ray`) to match Gurobi's `FarkasDual` convention.

---

## Extension Points for Researchers

- **Testing a new dual stabilization scheme:** Edit the pricing dual calculation in `DantzigWolfe.solve()` (`src/splitoptpy/dw/dw.py`). Keeping the misprice fallback (re-pricing with exact RMP duals when stabilized pricing adds 0 columns) guarantees exact convergence and valid dual bounds.
- **Adding a new LP/MIP solver (e.g., SCIP, CPLEX, MOSEK):** Subclass `SolverBackend` in `src/splitoptpy/optim.py`, implement the 10 abstract methods, add the backend name to `_VALID_BACKENDS` in `src/splitoptpy/config.py`, and wire it in `create_solver_from_parts`.
- **Adding another decomposition method (e.g., Lagrangian Relaxation, ADMM):** Reuse `DWProblem` (`MasterData` + `BlockData[]`), `parse_mps_dec`, and `create_solver_from_parts` directly—no need to re-parse or duplicate matrices.
