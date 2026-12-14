# Algorithmic Improvements & Decomposition Roadmap

This document tracks the algorithmic enhancements added to `splitoptpy` across Lagrangian Relaxation, Dantzig-Wolfe Decomposition, and solver backends.

---

## Roadmap Overview

| Milestone | Scope | Status |
| :--- | :--- | :---: |
| **Milestone 1** | Certified MIP dual bounds (`Solution.dual_bound`), integer MOV relaxation/restoration in DW, serious-step Wentges stabilization with stabilized dual bounds, and `improve_patience` | **Implemented** |
| **Milestone 2** | Multi-cut $\ell_\infty$ Trust-Region Cutting-Plane master for Lagrangian Relaxation (Linderoth & Wright 2003 trust-region management) | Planned |
| **Milestone 3** | Proximal Bundle Dual QP master for Dantzig-Wolfe (Kiwiel-style adaptive proximal stabilization) | Planned |
| **Milestone 4** | Column pool management (aging, reduced-cost fixing, inactive-pool pricing) and active primal repair / re-pricing rounding heuristics | Planned |
| **Milestone 5** | Original-space Branch-and-Price tree search with parent column reuse | Planned |

---

## Milestone 1: Foundations & Correctness Fixes

### 1. Certified MIP Dual Bounds (`Solution.dual_bound`)

- **Motivation:** For a minimization MILP subproblem solved with `mipgap > 0` or terminated at `timelimit`, the primal incumbent `objval` is only an *upper bound* on the subproblem minimum $z_j^*(\lambda)$. Summing primal incumbents in Lagrangian Relaxation or Dantzig-Wolfe can therefore overestimate—and invalidate—the global Lagrangian lower bound.
- **Implementation (`src/splitoptpy/optim.py`):**
  - Added `Solution.dual_bound: float | None = None` alongside `Solution.objval`.
  - `HighsBackend` tracks per-variable integrality explicitly (`_var_is_int`), returning `info.mip_dual_bound + obj_offset` (clamped $\le \text{objval}$) on MILPs and `objval` on pure LPs/QPs. On `TIME_LIMIT`, both feasible incumbents and valid MIP dual bounds are preserved when available.
  - `GurobiBackend` mirrors this behavior using `model.ObjBound` when `model.IsMIP` is true.
- **Solver Integration:**
  - `LagrangianRelaxation` (`src/splitoptpy/lr/lr.py`) sums `sol.dual_bound` for both block subproblems and the MOV subproblem when computing $L(\mu_k)$.
  - `SurrogateLagrangianRelaxation` (`src/splitoptpy/lr/slblr.py`) distinguishes between incumbent reduced objectives (`sol.objval`, required for the surrogate optimality condition Eq. 11) and certified dual bounds (`sol.dual_bound`, required when certifying $q(\mu_k)$).
  - `DantzigWolfe` (`src/splitoptpy/dw/dw.py`) uses `sol.dual_bound` when computing global Lagrangian lower bounds while still testing column entry against exact RMP duals using the actual incumbent proposal `sol.x`. This enables safe **inexact MIP pricing** (`subproblem.mipgap > 0`).

### 2. Integer Master-Only Variables (MOVs) in Dantzig-Wolfe

- **Motivation:** `MasterProblem.from_dw_problem` previously passed `relax=False` to the RMP solver. Whenever a decomposed MIP contained binary or integer master-only variables (`MasterData.vtypes_mov`), the RMP became a MILP and LP dual / Farkas ray extraction failed during column generation.
- **Implementation (`src/splitoptpy/dw/master.py`):**
  - The RMP LP is now always constructed with `relax=True`, while original `mov_vtypes` are retained on `MasterProblem`.
  - `MasterProblem.convert_betas_to_binary()` (also invoked by `fix_rounded_betas()` and `reoptimize_with_binary_weights()`) now restores original `'B'`/`'I'` integrality on MOVs alongside converting extreme-point $\beta$ weights to binary.

### 3. Upgraded Wentges Dual Stabilization & Certified Stabilized Bounds

- **Motivation:** Previously, `DantzigWolfe.solve()` skipped dual-bound evaluation on every stabilized iteration (`stabilization_alpha > 0`) and unconditionally overwrote `incumbent_lambdas` even when the trial dual degraded the Lagrangian value.
- **Implementation (`src/splitoptpy/dw/dw.py`):**
  - Projects convex-combination trial duals $\tilde{\lambda} = \alpha \hat{\lambda} + (1 - \alpha) \lambda$ to exact LP sign feasibility (`_project_master_duals`).
  - Evaluates a certified Lagrangian lower bound on **every** stabilized iteration via:
    $$L(\tilde{\lambda}) = c_0 + \tilde{\lambda}^\top b + \min_{l_{\text{mov}} \le y \le u_{\text{mov}}} (c_{\text{mov}} - A_{\text{mov}}^\top \tilde{\lambda})^\top y + \sum_{j=1}^K \text{sol}_j.\text{dual\_bound}$$
    using a pre-transposed `A_mov.T` CSR matrix (`_compute_mov_dual_term`).
  - Uses a **serious-step rule** for the stabilization center: `incumbent_lambdas` advances to $\tilde{\lambda}$ only when $L(\tilde{\lambda})$ strictly improves `best_dual_bound`, keeping the center anchored at the best dual point on null steps.
  - Skips redundant exact-dual misprice solves when the certified stabilized gap already meets `rmp_gap_tol`.

### 4. Degenerate-Plateau Guard (`DWConfig.improve_patience`)

- **Motivation:** Single-iteration relative-improvement stopping (`improve_tol`) can halt prematurely on degenerate RMP plateaus where the primal objective is flat for 1–2 iterations before dropping.
- **Implementation (`src/splitoptpy/config.py`, `src/splitoptpy/dw/dw.py`):**
  - Added `DWConfig.improve_patience: int = 1` (backward-compatible default of `1`), requiring `improve_patience` consecutive Phase II iterations with improvement $\le \text{improve\_tol}$ before terminating.
