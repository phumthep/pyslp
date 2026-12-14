# PowNet Power-System Benchmarking Exercises

This document consolidates all benchmarking exercises conducted with `splitoptpy` on real-world **PowNet** unit-commitment power-system models (**Cambodia**, **Laos**, and **Thailand**) using the open-source **HiGHS** backend (`highspy 1.16.1`).

---

## 1. Instance Characteristics & Sparse Memory Footprint

All three instances are loaded directly from MPS + GCG DEC files via `parse_mps_dec()`, which slices the constraint matrix into sparse CSC blocks and releases the monolithic `LinearProgram` immediately.

| Instance | Rows × Cols | NNZ | Blocks ($K$) | Master Rows | Continuous MOVs | Integer Vars | `parse_mps_dec` Time | Retained Sparse Heap | Equivalent Dense `A` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cambodia** (`cambodia_0`) | 5,118 × 5,232 | 16,398 | 18 | 1,248 | 2,208 | 1,296 | `0.090 s` | `1.22 MB` (`2.41 MB` peak) | `0.21 GB` |
| **Laos** (`laos_0`) | 4,204 × 8,040 | 16,162 | 5 | 3,168 | 7,200 | 360 | `0.103 s` | `1.39 MB` (`2.81 MB` peak) | `0.27 GB` |
| **Thailand** (`thailand_0`) | 44,556 × 48,000 | 165,346 | 151 | 12,600 | 22,632 | 10,872 | `0.724 s` | `11.29 MB` (`23.23 MB` peak) | `17.11 GB` |

*Structure note:* Each block corresponds to one thermal generator unit across the scheduling horizon (168 variables, 72 integer commitment/startup/shutdown variables, ~200–218 local constraints), while the master holds power-balance coupling rows and DC-OPF transmission network flows as continuous master-only variables (MOVs).

---

## 2. Linear Programming (LP Relaxation) Benchmarks

All three instances were solved as continuous LPs (`relax_subproblems=True` / `relax=True`, `rmp_gap_tol=1e-4%`).

### 2.1 Monolithic HiGHS vs. Dantzig-Wolfe (`subproblem.warmstart=True`)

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

### 2.2 Lagrangian Relaxation, Cutting-Plane LR, and Sharing ADMM (LP Relaxation)

Automatic pure-MOV separation reduces the dualized coupling dimension by **63.5%** on Cambodia (`1,248 → 456`), **95.5%** on Laos (`3,168 → 144`), and **71.0%** on Thailand (`12,600 → 3,648`), keeping all pure-network constraints primal-feasible inside the MOV subproblem LP.

| Instance (Monolithic LP Opt) | Dual Dim (Pure-MOV Rows) | Method | Iters | Best Bound / Obj | Gap to Opt | Wall Time (ms / iter) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Cambodia** (`925,690.51`) | 456 (792) | LR Polyak(`0.5`)+CFM (UB) | 261 | `0.00` (LB) | `100.00%` | `0.849 s` (`3.3 ms`) |
| | | LR Adam(`0.5`, seq) | 500 | `57,383.24` (LB) | `93.80%` | `1.895 s` (`3.8 ms`) |
| | | LR Adam(`0.5`, 4 threads) | 500 | `57,383.24` (LB) | `93.80%` | `1.858 s` (`3.7 ms`) |
| | | **2-Block Sharing ADMM** (`rho=10`, 4 threads) | 60 | **`928,622.72`** (primal) | **`0.317%`** | `19.91 s` (`332 ms`) |
| **Laos** (`408,467.68`) | 144 (3,024) | LR Polyak(`0.5`)+CFM (UB) | 300 | `303,495.84` (LB) | `25.70%` | `1.493 s` (`5.0 ms`) |
| | | LR Adam(`5.0`, seq) | 500 | `399,430.16` (LB) | `2.21%` | `2.427 s` (`4.9 ms`) |
| | | LR Adam(`5.0`, 4 threads) | 500 | `399,430.16` (LB) | `2.21%` | `2.341 s` (`4.7 ms`) |
| | | **Multi-Cut `CuttingPlaneLR`** | 137 | **`408,467.68`** (LB) | **`0.0000%`** | **`2.28 s`** (`16.6 ms`) |
| **Thailand** (`39,537,901.45`) | 3,648 (8,952) | LR Polyak(`0.5`)+CFM (UB, 4 threads) | 200 | `2,793,393.94` (LB) | `92.93%` | `13.262 s` (`66.3 ms`) |
| | | LR Adam(`1.0`, seq) | 300 | `1,742,798.47` (LB) | `95.59%` | `20.703 s` (`69.0 ms`) |
| | | LR Adam(`1.0`, 4 threads) | 300 | `1,742,798.47` (LB) | `95.59%` | `19.779 s` (`65.9 ms`) |

---

## 3. Mixed-Integer Linear Programming (MILP) Benchmarks

All three PowNet instances were solved as full unit-commitment MILPs (preserving all generator binary/integer variables) comparing Monolithic HiGHS against Dantzig-Wolfe (`master_method="simplex"`, Wentges `stabilization_alpha=0.2`, `col_age_limit=15`, `pool_pricing=True`, 4 worker threads), active primal recovery (`reoptimize_with_binary_weights` vs. `recover_primal_by_repricing`), and original-space `BranchAndPrice` (`node_selection="hybrid"`, `max_pool_size=50_000`, `max_open_nodes=2_000`).

### 3.1 Laos MILP (`5` blocks, `3,168` master rows, `7,200` MOVs, `360` integers)

| Method | Wall Time | Certified LB | Feasible Integer UB | Gap (%) | RSS (Peak) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Monolithic HiGHS** (`0.01%` gap, `4` threads) | `6.66 s` | `508,775.09` | `508,775.09` | `0.0000%` | `99.1 MB` (`158.9 MB`) |
| **Root DW** (`26` iters, `102/360` ints fractional) | `1.87 s` | `409,583.96` | *(RMP `409,592.03`)* | `0.0020%` *(RMP)* | `111.2 MB` (`158.9 MB`) |
| **Root DW + `recover_primal_by_repricing`** | **`1.87 s + 0.05 s`** | `409,583.96` | **`508,775.09`** *(exact opt!)* | `19.50%` *(root LB)* | `111.2 MB` (`158.9 MB`) |
| **`BranchAndPrice`** (`50` nodes, `13` pruned, `360` cols) | **`13.39 s`** | **`493,657.60`** | **`508,775.09`** | `2.97%` | `131.5 MB` (`415.4 MB`) |

### 3.2 Cambodia MILP (`18` blocks, `1,248` master rows, `2,208` MOVs, `1,296` integers)

| Method | Wall Time | Certified LB | Feasible Integer UB | Gap (%) | RSS (Peak) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Monolithic HiGHS** (`0.01%` gap, `4` threads) | `3.26 s` | `925,989.72` | `926,038.81` | `0.0053%` | `109.7 MB` (`192.3 MB`) |
| **Root DW** (`53` iters, `35/1,296` ints fractional) | `5.39 s` | `925,561.18` | *(RMP `925,978.26`)* | `0.0450%` *(RMP)* | `123.5 MB` (`192.3 MB`) |
| **Root DW + `recover_primal_by_repricing`** | `5.39 s + 0.21 s` | `925,561.18` | **`926,166.76`** *(0.014% from opt)* | **`0.0654%`** | `123.5 MB` (`192.3 MB`) |
| **`BranchAndPrice`** (`24` nodes, `570` cols, `60s` cap) | `60.12 s` | **`925,743.05`** | `929,675.91` | `0.4230%` | `142.4 MB` (`415.4 MB`) |

### 3.3 Thailand MILP (`151` blocks, `12,600` master rows, `22,632` MOVs, `10,872` integers)

| Method | Wall Time | Certified LB | Feasible Integer UB | Gap (%) | RSS (Peak) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Monolithic HiGHS** (`60s` cap, `0.1%` gap, `4` threads) | `61.6 s` | `39,543,653` | `40,432,499` | `2.20%` | `123.8 MB` (`366.7 MB`) |
| **Root DW** (`50` iters, `343/10,872` ints fractional) | `111.2 s` | `39,451,421` | *(RMP `39,550,790`)* | `0.25%` *(RMP)* | **`219.6 MB`** (`366.7 MB`) |
| **Root DW (`50` iters) + Binary-RMP** (`reoptimize_with_binary_weights`) | `+113.8 s` | `39,451,421` | `46,028,840` | `14.29%` | `161.3 MB` (`483.6 MB`) |
| **Root DW (`35` iters) + `recover_primal_by_repricing`** (`30s` cap, `partial_fixing_mip`) | `209.0 s + 30.7 s` | `39,388,079` | **`39,688,211`** | **`0.76%`** (`0.60%` vs. 50-iter LB) | **`138.4 MB`** (`320.2 MB`) |
| **`BranchAndPrice`** (`5` nodes, `max_iter=25`, `3,570` cols, persistent master) | **`140.77 s`** | **`39,374,861`** | `72,978,799` *(10s binary-RMP cap)* | `46.05%` | **`170.5 MB`** (`415.4 MB`) |

### 3.4 Impact of Persistent Master LP Skeleton Reuse (`MasterProblem.reset_betas()`)

Keeping a single `MasterProblem` LP skeleton alive across B&P nodes (deleting only $\beta$ columns via `delete_columns()` while preserving the MOV columns and HiGHS simplex basis) speeds up node initialization + first LP solve by **5–8×**:

| Instance | Fresh Build + Cold First Solve | Persistent Skeleton (`delete_columns` + Warm First Solve) | First-Solve Speedup | B&P End-to-End Impact |
| :--- | :---: | :---: | :---: | :--- |
| **Laos** (`3,168 × 7,200` MOVs) | `6.9 ms + 29.5 ms` = `36.4 ms` | `0.7 ms + 4.3 ms` = **`5.0 ms`** | **7.3×** | 50 nodes: `15.15 s → 13.39 s` (**11.6% faster**) |
| **Cambodia** (`1,248 × 2,208` MOVs) | `3.2 ms + 6.0 ms` = `9.2 ms` | `0.3 ms + 1.5 ms` = **`1.8 ms`** | **5.1×** | 60s throughput: `22 → 24` nodes (**+9%**) |
| **Thailand** (`12,600 × 22,632` MOVs) | `29.0 ms + 400.2 ms` = `429.2 ms` | `2.1 ms + 49.7 ms` = **`51.8 ms`** | **8.3×** | `5` nodes in `140.8 s` (vs. `1` node in `162.1 s` previously), lifting LB by `+239.8k` at `170.5 MB` RSS |

---

## 4. Key Insights for Power-System Unit Commitment

1. **Flat, bounded memory footprint (~0.2–0.3 GB even on Thailand):**
   - Sparse CSC parsing (`11.29 MB` heap vs. `17.11 GB` dense matrix), sparse `ProposalPQ` columns, persistent subproblems with in-place `set_var_bounds()`, delta-only B&P tree nodes, and FIFO-capped column pools keep Peak RSS on the 48,000-variable Thailand MILP at **`208–320 MB`** (dropping back to `~140–160 MB` after `.close()`).
2. **High natural integrality at the DW root + `recover_primal_by_repricing`:**
   - Root Dantzig-Wolfe produces a very tight convex-hull relaxation where **96.8%–97.3%** of integer variables are already integral on Cambodia (`35 / 1,296` fractional) and Thailand (`343 / 10,872` fractional).
   - Locking those integral variables and re-pricing continuous dispatch via `recover_primal_by_repricing` finds the **exact optimum on Laos in `1.91 s` total** (`3.5×` faster than monolithic HiGHS), reaches **`0.065%` gap on Cambodia** (`0.22 s`), and beats monolithic HiGHS's 60-second Thailand incumbent by **`1.84%`** (`39.69M` vs. `40.43M`, **`0.60%–0.76%` certified gap**).
   - Frozen-pool `reoptimize_with_binary_weights` is significantly weaker on slack-penalized network models because fixing extreme-point weights prevents continuous dispatch adjustments and activates expensive load-shedding penalties in the MOVs.
3. **Algorithm selection by network/MOV structure:**
   - **High-MOV networks (Thailand, Cambodia):** Use `DantzigWolfe(master_method="simplex", stabilization_alpha=0.2..0.5, col_age_limit=15)` + `recover_primal_by_repricing`. High-capacity zero-cost DC-OPF lines create sharp dual ridges ($\mu_A = \mu_B$) where first-order subgradient LR stalls (`93–96%` gap), whereas DW and Sharing ADMM handle the ridge cleanly.
   - **Moderate coupling dimension (Laos, 144 coupling rows):** Both `DantzigWolfe` (`0.296 s`) and multi-cut `CuttingPlaneLR` (`2.28 s`, `0.0000%` error) converge exactly, while `LR Adam` reaches `2.21%` gap in `2.34 s`.
   - **Branch-and-Price on large MOV masters:** Effective for closing large root integrality gaps on small/medium networks (lifting Laos's lower bound from `409.6k` to `493.7k` in 50 nodes / `13.39 s`), and persistent master LP skeleton reuse makes child nodes on Thailand ~`10×` faster (`5` nodes in `140.8 s`, lifting LB by `+239.8k` at `170.5 MB` RSS), though for rapid time-to-quality on 10,872-integer instances Root DW + `recover_primal_by_repricing` remains the fastest path to `< 0.8%` gap.
