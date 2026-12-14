# Algorithmic Improvements & Decomposition Roadmap

This document tracks the algorithmic enhancements added to `splitoptpy` across Lagrangian Relaxation, Dantzig-Wolfe Decomposition, and solver backends.

---

## Roadmap Overview

| Milestone | Scope | Status |
| :--- | :--- | :---: |
| **Milestone 1** | Certified MIP dual bounds (`Solution.dual_bound`), integer MOV relaxation/restoration in DW, serious-step Wentges stabilization with stabilized dual bounds, and `improve_patience` | **Implemented** |
| **Milestone 2** | Multi-cut $\ell_\infty$ Trust-Region Cutting-Plane master for Lagrangian Relaxation (Linderoth & Wright 2003 trust-region management) | **Implemented** |
| **Milestone 3** | Proximal Bundle Dual QP master for Dantzig-Wolfe (Kiwiel-style adaptive proximal stabilization) | **Implemented** |
| **Milestone 4** | Column pool management (aging, reduced-cost fixing, inactive-pool pricing) and active primal repair / re-pricing rounding heuristics | **Implemented** |
| **Milestone 5** | Original-space Branch-and-Price tree search with parent column reuse and memory-bounded safeguards | **Implemented** |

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

---

## Milestone 2: Multi-Cut Trust-Region Cutting-Plane Lagrangian Relaxation

### 1. Motivation

First-order Lagrangian subgradient methods (`LagrangianRelaxation`, `SurrogateLagrangianRelaxation`) rely solely on local subgradient memory (or divergence halfspaces): they can stall on sharply ill-conditioned dual ridges and cannot certify closeness to the Lagrangian dual optimum $L(\mu^*)$ without a tight primal upper bound.

A disaggregated (multi-cut) cutting-plane master with $\ell_\infty$ trust-region stabilization accumulates polyhedral curvature across iterations for each block independently and provides an explicit upper bound $\hat{m}^k \ge L(\mu^*)$ on the dual problem itself.

### 2. Solver Backend Primitives (`src/splitoptpy/optim.py`)

Added three vectorized primitives to `SolverBackend`, `HighsBackend`, and `GurobiBackend` to support cutting-plane, bundle, and branch-and-price master solvers:
- `add_row(col_indices, col_values, lb, ub, name)`: Appends sparse linear constraints directly to the native solver.
- `set_var_bounds(col_indices, lb, ub)`: Batch-updates variable lower and upper bounds in a single C/C++ call (used for $\ell_\infty$ trust-region box updates).
- `set_lp_method(method, crossover)`: Switches between `"auto"`, `"simplex"`, and `"barrier"` (interior-point without crossover for analytic-center multipliers).

### 3. Multi-Cut Trust-Region Master (`src/splitoptpy/lr/cutting_plane.py`)

Implemented `CuttingPlaneLR`, `CuttingPlaneLRResult`, and `CuttingPlaneLRConfig` (exported from `splitoptpy` and `splitoptpy.lr`):

- **Coupling vs. Pure-MOV Partitioning:** Keeps pure master-only constraints primal-enforced inside a dedicated MOV subproblem, dualizing only coupling rows $C$.
- **Disaggregated Multi-Cut Model (`multicut=True`):** Assigns one epigraph variable $\theta_u$ per block (plus one for the MOV unit when present) and solves the outer-approximation master LP:
  $$\max_{\theta, \mu} \; c_0 - b_C^\top \mu + \sum_u \theta_u \quad \text{s.t.} \quad \theta_u - (A_{u,C} x_u^k)^\top \mu \le c_u^\top x_u^k, \qquad \mu \in [\mu_{\text{lb}}, \mu_{\text{ub}}] \cap [\hat{\mu} - \Delta, \hat{\mu} + \Delta]$$
  Also supports single-cut aggregation (`multicut=False`).
- **Exact Dual Feasibility Cuts:** When a block or MOV subproblem returns an unbounded primal ray $r_u^k$ with negative reduced cost, adds the exact dual-domain cut $-(A_{u,C} r_u^k)^\top \mu \le c_u^\top r_u^k$ to permanently exclude that unbounded dual halfspace.
- **Linderoth & Wright (2003) Trust-Region Management:**
  - *Serious step:* Accepts $\hat{\mu} \leftarrow \mu^k$ when $L_{\text{cert}}(\mu^k) \ge L_{\text{best}} + m_L (\hat{m}^k - L_{\text{best}})$, doubling $\Delta$ (up to `tr_max_radius`) if $\mu^k$ hits an active trust-region face with $\ge m_R$ of predicted ascent.
  - *Null step:* Computes the disagreement ratio $\rho$ from the actual drop and linearization error $e_{\text{lin}}$ at $\hat{\mu}$, shrinking $\Delta$ down to `tr_min_radius` when $\rho \ge 3$ or after `null_step_patience` consecutive null steps with $\rho \in (1, 3)$.
  - *Boundary distinction & safety guards:* Distinguishes active trust-region faces from natural dual sign bounds ($\mu_i \ge 0$ / $\mu_i \le 0$), expands $\Delta$ if a tight box conflicts with feasibility cuts or masks global optimality, and falls back to simplex if barrier (`use_barrier=True`) encounters numerical issues.
- **Certified Stopping Criteria:** Terminates when the outer-approximation dual gap $(\hat{m}^k - L_{\text{best}}) / \max(|\hat{m}^k|, |L_{\text{best}}|, 10^{-10})$ falls below `dual_gap_tol` (adjusted by `subproblem.mipgap` on MILPs) at an unconstrained/interior optimum, or when the primal-dual gap meets `primal_gap_tol`.

### 4. Empirical Observations

- **Coupled 12×8 Binary Knapsack MILP (`4` coupling rows, `4` threads):** Converges to the exact Lagrangian dual optimum (`-1,647.3490`, `0.00000%` dual outer-approximation gap, `0.21%` from monolithic MIP optimum) in **7 iterations / 0.42 s** (vs. `25` iterations / `1.19 s` to `-1,651.70` for first-order LR, and `4.23 s` for monolithic HiGHS).
- **PowNet Laos LP (`144` coupling rows, `3,024` pure-MOV rows):** Reaches the exact optimum (`408,467.6773`, `0.00000%` error) in **137 iterations / 2.28 s** (vs. `2.21%` gap for `LR Adam` and `25.70%` gap for `LR Polyak+CFM`).
- **Large pure-MOV network subproblems (e.g., PowNet Cambodia):** When a single MOV subproblem contains thousands of network variables and constraints, outer-approximating $L_{\text{mov}}(\mu)$ via cutting planes requires many cuts; keeping MOVs directly inside the master LP/QP (as in Dantzig-Wolfe / Milestone 3's Proximal Bundle DW master) is better suited for that regime.

---

## Milestone 3: Proximal Bundle Dual QP Master for Dantzig-Wolfe

### 1. Motivation

Standard simplex-based Dantzig-Wolfe column generation requires a separate Phase I (artificial variables or Farkas rays) and can suffer from dual oscillation ("yo-yo" behavior) across extreme vertices of the dual polyhedron. Solving the **dual** of the Restricted Master Problem with a quadratic proximal term $\frac{u_k}{2} \|\pi - \hat{\pi}^k\|_2^2$ (Kiwiel, 1990) stabilizes dual iterates directly and keeps the dual problem bounded from iteration 1—eliminating Phase I altogether.

### 2. Implementation (`src/splitoptpy/dw/bundle.py`, `src/splitoptpy/dw/dw.py`, `src/splitoptpy/config.py`)

- **Configuration (`DWConfig`):** Added `master_method: Literal["simplex", "bundle"] = "simplex"` along with proximal bundle parameters (`bundle_init_weight`, `bundle_min_weight`, `bundle_max_weight`, `bundle_serious_tol`, `bundle_reduce_tol`, `bundle_min_increase`, `bundle_max_stalls`).
- **Simultaneous Primal RMP + Dual QP (`ProximalBundleMaster`):**
  - Solves the minimization QP:
    $$\min_{\alpha, \pi, z} \; -\sum_{s=0}^{K-1} \alpha_s + c_\pi^\top \pi + c_z^\top z + \frac{u_k}{2} \|\pi - \hat{\pi}^k\|_2^2$$
    subject to extreme-point cuts ($\alpha_s + (q_s^r)^\top \pi \le p_s^r$), extreme-ray cuts ($(q_s^r)^\top \pi \le p_s^r$), and exact MOV dual constraints.
  - **Exact MOV Dual Embedding:** Handles all five master-only variable bound configurations at `fit()` time—eliminating fixed MOVs directly into the objective, representing free/one-sided MOVs with zero extra variables, and representing finite-box MOVs ($-\infty < l_k < u_k < +\infty$) with a single shifted auxiliary slack $z_k \ge 0$ (`a_k^T pi - z_k <= c_k`, cost $+(u_k - l_k) z_k$).
  - **Purely Diagonal PSD Hessian:** Uses `SolverBackend.set_hessian` (HiGHS QP / Gurobi QP) with diagonal $u_k$ on $\pi$ and $0$ on $\alpha, z$, plus a wide finite box centered on $\hat{\pi}^k$ so active-set QP solvers stay well-posed on free duals.
  - **Kiwiel Adaptive Weight Management:** Performs serious/null step tests using certified MIP dual bounds (`Solution.dual_bound`), quadratic-interpolation weight reduction on strong serious steps, null-step weight increases on large linearization error, and stall-triggered weight relaxation.
  - **Single-Phase Flow with Farkas Infeasibility Verification:** Runs without a separate Phase I while keeping the primal `MasterProblem` synchronized for primal reconstruction and integer recovery. If the primal RMP remains infeasible when bundle pricing stalls or reaches the dual cap, a single Farkas pricing check either injects feasibility-improving proposals or certifies global primal infeasibility.

### 3. Practical Guidance

- **Best fit:** Multi-block MILPs and structured LPs with small-to-moderate coupling dimensions (tens to hundreds of coupling constraints), where avoiding Phase I and dampening dual oscillation reduces expensive MILP pricing calls (e.g., on the 12×8 coupled binary knapsack MILP, `master_method="bundle"` reaches `-1,647.3490` at `0.0000%` gap in **7 iterations / 0.37 s**).
- **Solver scaling note:** HiGHS uses an active-set QP solver (`quass`) whose per-iteration cost grows faster than simplex LP when thousands of box-bounded MOV dual slacks are present; for very high-dimensional continuous LP masters with thousands of MOVs, `master_method="simplex"` with Wentges smoothing (or `master=SolverConfig(backend="gurobi")` for barrier QP) is typically faster.

---

## Milestone 4: Column Pool Management & Active Primal Heuristics

### 1. Solver Backend Primitives (`src/splitoptpy/optim.py`)

Added two vectorized column-management methods to `SolverBackend`, `HighsBackend`, and `GurobiBackend`:
- `get_reduced_costs()`: Returns LP reduced costs for all active variables (`col_dual` in HiGHS, `RC` in Gurobi).
- `delete_columns(col_indices)`: Deletes selected columns in batch and keeps internal column metadata (`_var_names`, `_var_is_int`, `_vars`) contiguous.

### 2. Column Pool Management in Dantzig-Wolfe (`src/splitoptpy/dw/master.py`, `src/splitoptpy/dw/dw.py`, `src/splitoptpy/config.py`)

- **Column Aging & Reduced-Cost Pruning (`DWConfig.col_age_limit`):** `MasterProblem.reduce_columns()` tracks consecutive strictly non-basic iterations (`primal <= 1e-9` and `rc >= 1e-8`) for every active $\beta$ column, pruning aged-out columns (and optionally reduced-cost-pruned columns when a valid primal upper bound is known) into `inactive_columns` while always preserving at least one active extreme-point column per block so convexity constraints stay feasible.
- **Zero-Cost Inactive-Pool Pricing (`DWConfig.pool_pricing`):** Before calling expensive LP/MILP subproblem solvers in Phase I or Phase II, `MasterProblem.restore_columns()` prices `inactive_columns` via vectorized sparse dot products against current RMP duals and restores any negatively-priced columns directly into the active RMP. Non-entering proposals discovered during Wentges-stabilized pricing are also cached in the inactive pool for future reuse.

### 3. Active Primal Feasibility & Upper-Bounding Heuristics (`src/splitoptpy/heuristics.py`)

Implemented two general, problem-agnostic primal heuristics exported from `splitoptpy`:
- **Restricted Proposal-Pool MIP (`recover_primal_from_pool`, `ProposalPoolCollector`):** Accumulates unique block extreme points visited during dual iterations and solves a compact multiple-choice Restricted Master MIP (selecting one visited proposal per block plus original MOVs subject to master coupling constraints) to certify integer-feasible primal upper bounds with zero extra subproblem solves. Integrated into `LagrangianRelaxation`, `SurrogateLagrangianRelaxation`, and `CuttingPlaneLR` via `heuristic_freq > 0`, feeding discovered upper bounds live into Polyak step sizes and primal-dual gap termination.
- **Original-Space Rounding with Re-Pricing (`recover_primal_by_repricing`, `DantzigWolfe.reoptimize_with_repricing_rounding`):** Rounds integer variables in original variable space, fixes their bounds inside the subproblems and MOVs, and runs a fast continuous column-generation pass to price missing continuous completions—falling back to a partial-fixing restricted MIP (fixing only variables already near-integral) when full rounding is infeasible.

---

## Milestone 5: Original-Space Branch-and-Price

### 1. Motivation & Design

Heuristic integer recovery (`reoptimize_with_binary_weights` and `recover_primal_by_repricing`) can find strong feasible solutions quickly, but cannot close the global integrality gap to certified optimality when the Dantzig-Wolfe relaxation has fractional original integer variables.

`BranchAndPrice` (`src/splitoptpy/dw/branch_and_price.py`) closes that gap by combining Dantzig-Wolfe column generation at each tree node with **branching directly in original variable space**:
$$x_j \le \lfloor \bar{x}_j \rfloor \qquad \text{vs.} \qquad x_j \ge \lceil \bar{x}_j \rceil$$
for fractional integer/binary variables across both subproblem blocks and master-only variables (MOVs). Because every branching decision is simply a variable-bound tightening inside one block subproblem (via `set_var_bounds()`) or one MOV column, **the pricing problem structure never changes**—avoiding the custom master constraints and forbidden-column pricing modifications required by master-variable / Ryan-Foster branching.

### 2. Implementation (`src/splitoptpy/dw/branch_and_price.py`, `src/splitoptpy/dw/dw.py`, `src/splitoptpy/config.py`)

- **Configuration & Results:** Added `BranchAndPriceConfig` (wrapping `DWConfig`) and `BranchAndPriceResult` (exported from `splitoptpy` and `splitoptpy.dw`), supporting both `master_method="simplex"` and `master_method="bundle"` node relaxations.
- **Zero-Overhead Warm-Start Hooks on `DantzigWolfe`:** Extended `DantzigWolfe.fit()` with optional keyword arguments (`subproblems`, `seed_proposals`, `init_duals`) and added `InfeasibleProblemError(ValueError)`, `DWRecord.add_seeded_proposal()`, `Subproblem.reset_objective()`, `Subproblems.solve_initial_subset()`, and `ProximalBundleMaster.set_center()`. Standard `DantzigWolfe.fit()` / `solve()` calls incur zero hot-loop overhead.
- **Certified Pruning & Integrality Verification:**
  - Nodes are fathomed strictly using the **certified Lagrangian lower bound** (`dw.dual_bound`, never the RMP primal objective), ensuring optimal nodes are never erroneously pruned even if CG terminates early or uses inexact MIP pricing (`subproblem.mipgap > 0`).
  - Original-space integrality is checked directly on `vtypes != "C"`, and every candidate incumbent (from integral nodes or periodic `heuristic_freq` calls to `reoptimize_with_binary_weights` / `recover_primal_by_repricing`) is verified with `is_primal_feasible()` and `evaluate_objective()`.
  - Pure continuous LPs (zero integer variables) take a dedicated fast path: one root `DantzigWolfe` solve with zero tree or heuristic overhead.
- **Flexible Tree Search:** Dual-index open queue supporting `"best_first"`, `"depth_first"`, and `"hybrid"` (depth-first plunging until the first incumbent, then best-first) alongside `"most_fractional"` / `"first_fractional"` branching and `branch_mov_first=True`.

### 3. LP Impact, Memory Architecture, and Runtime Trade-Offs

#### Impact on Pure Linear Programs
- **Direct `DantzigWolfe` usage:** Zero runtime or memory overhead; `BranchAndPrice` is an isolated class and the optional `fit()` warm-start parameters are bypassed outside tree search.
- **Pure LPs passed to `BranchAndPrice`:** Detected upfront before entering the tree loop (`nodes_explored == 1`, `nodes_pruned == 0`), matching the cost of a single `DantzigWolfe.solve()` call.

#### Preventing Memory Explosion on Large Block-Angular MILPs
On large multi-block MILPs (e.g., power-system unit-commitment instances with ~150 generator blocks, >12,000 coupling rows, >22,000 continuous MOVs, and >10,000 integer variables), naive Branch-and-Price implementations can consume tens of gigabytes of RAM due to:
1. Storing **dense** master columns ($12{,}600 \times 8\text{ B} \approx 100\text{ KB}$ per column $\Rightarrow$ ~90 GB at 900,000 columns).
2. Cloning LP warm-start bases, active column sets, or full primal/dual vectors inside every open tree node.
3. Unbounded global column pools that never evict stale columns.
4. High-dimensional QP/interior-point factorizations over tens of thousands of box-bounded MOV dual slacks.

`BranchAndPrice` prevents memory blow-up through six explicit architectural safeguards, with transparent runtime characteristics:

| Safeguard | Memory Benefit | Runtime Effect |
| :--- | :--- | :--- |
| **Sparse `ProposalPQ` + $O(1)$ deduplication** | ~50× smaller columns on sparse coupling matrices (~2 KB vs. ~100 KB per column). | **Faster** (lower memory traffic and better cache locality). |
| **Delta-only `_BnPNode` + dual-cache cutoff** | Open nodes store only modified `(block_id, var_idx, lb, ub)` tuples (~200–500 B/node) and stop retaining `parent_duals` once the open queue exceeds 256 nodes. | **Faster** (no matrix or column-list copies per node). |
| **Persistent `Subproblems` (`set_var_bounds`)** | Only one set of subproblem solvers exists across the entire tree; bounds are applied and restored in-place inside `try/finally`. | **Much faster** (avoids rebuilding hundreds of MILP subproblems at every node). |
| **Fresh per-node RMP + immediate `dw.close()`** | Frees C++ master solver handles immediately after each node; keeps active RMP size bounded and guarantees clean `simplex`/`bundle` state. | **Small overhead on huge MOV masters** (negligible on small/medium masters; fraction of a second to rebuild LP skeleton on 12k × 22k MOV masters, typically outweighed by MILP pricing time). |
| **Capped `_GlobalColumnPool` (`max_pool_size=50_000`)** | Hard $O(1)$ FIFO ceiling on total pooled columns (~100–200 MB max on large UC instances). Configurable (`None` to disable). | **Zero impact** until full; once full, evicted columns may occasionally be re-priced, while per-node pool filtering stays $O(\text{cap})$ instead of scanning millions of columns. |
| **Memory-capped plunging (`max_open_nodes=2_000`)** | Automatically dives depth-first whenever open nodes exceed the soft threshold, keeping tree frontier memory flat. Configurable (`None` to disable). | **Zero impact** on small/medium trees; on wide trees, diving finds feasible incumbents (UB) earlier at the cost of slightly slower global LB progression while plunging. |

**Practical guidance for high-MOV MILPs:** When a decomposed MILP has thousands of continuous MOVs alongside integer block variables, pair `BranchAndPrice` with `DWConfig(master_method="simplex", stabilization_alpha=0.2, col_age_limit=10)` rather than `master_method="bundle"`, and set realistic `mip_gap_tol`, `timelimit`, and `max_nodes` bounds.






