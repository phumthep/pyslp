"""2-Block Sharing ADMM for large-scale block-diagonal optimization."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from splitoptpy.config import ADMMConfig
from splitoptpy.optim import (
    SolverBackend,
    SolveStatus,
    create_solver_from_parts,
)
from splitoptpy.problem_class import BlockData, DWProblem, MasterData


@dataclass(slots=True)
class ADMMResult:
    """Summary returned by ``ADMM.solve()``.

    Attributes:
        status: Final optimization status.
        converged: True if both primal and dual residual tolerances were met.
        objval: Evaluated original objective ``c^T x + obj_offset``.
        iterations: Number of ADMM iterations executed.
        primal_residual: Final Euclidean primal residual ``||r||_2``.
        dual_residual: Final Euclidean dual residual ``||s||_2``.
        rho: Final penalty parameter ``rho``.
        x: Full primal solution vector in ``var_names`` order.
        var_names: Original variable names aligned with ``x``.
        objvals: Per-iteration objective trajectory.
        primal_residuals: Per-iteration primal residual trajectory.
        dual_residuals: Per-iteration dual residual trajectory.
        subproblem_runtime: Cumulative solver time across block QPs (seconds).
        z_runtime: Cumulative time in the z/MOV projection step (seconds).
    """

    status: SolveStatus
    converged: bool
    objval: float
    iterations: int
    primal_residual: float
    dual_residual: float
    rho: float
    x: np.ndarray
    var_names: tuple[str, ...]
    objvals: list[float]
    primal_residuals: list[float]
    dual_residuals: list[float]
    subproblem_runtime: float
    z_runtime: float

    def to_dataframe(self) -> pd.DataFrame:
        """Returns the primal solution as a Pandas DataFrame."""
        df = pd.DataFrame({"value": self.x}, index=pd.Index(self.var_names))
        df.index.name = "name"
        return df


class _ADMMBlock:
    """Single block QP subproblem for 2-block Sharing ADMM."""

    def __init__(
        self,
        block: BlockData,
        solver: SolverBackend,
        active_rows: np.ndarray,
        a_active: sp.csc_matrix,
    ) -> None:
        self.block = block
        self.block_id = block.block_id
        self.solver = solver
        # Indices into the coupling-row space (0 .. m_c - 1) where this block
        # has at least one nonzero entry.
        self.active_rows = active_rows
        self.a_active = a_active
        self.a_active_t = a_active.T.tocsr()
        # Base quadratic Hessian Q_j = A_{j, active}^T A_{j, active}.
        self.base_hessian = (a_active.T @ a_active).tocsc()
        self.runtimes: list[float] = []

    def set_rho(self, rho: float) -> None:
        """Updates the block QP Hessian to ``rho * Q_j``."""
        self.solver.set_hessian(rho * self.base_hessian)

    def solve(
        self,
        rho: float,
        z_j: np.ndarray,
        u_j: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Minimizes ``c_j^T x + (rho/2) ||A_j x - z_j + u_j||^2``.

        Args:
            rho: Current ADMM penalty parameter.
            z_j: Current split resource copy on this block's active rows.
            u_j: Current scaled dual vector on this block's active rows.

        Returns:
            Tuple ``(x_j, a_active @ x_j)``.
        """
        shift = u_j - z_j
        lin_obj = self.block.c + rho * np.asarray(
            self.a_active_t @ shift, dtype=np.float64
        )
        self.solver.set_objective(lin_obj)
        sol = self.solver.optimize()
        self.runtimes.append(sol.runtime)
        if sol.status != SolveStatus.OPTIMAL or sol.x is None:
            raise RuntimeError(
                f"ADMM block {self.block_id} QP failed with status "
                f"{sol.status.value!r}."
            )
        q_active = np.asarray(self.a_active @ sol.x, dtype=np.float64)
        return sol.x, q_active

    def close(self) -> None:
        """Releases solver resources."""
        self.solver.close()


class ADMM:
    """2-Block Sharing ADMM solver for block-diagonal optimization problems.

    Reformulates a ``DWProblem`` via split resource copies ``z_j = A_{j,C} x_j``
    for each block ``j`` (tracked only on each block's active coupling rows):

        min   c_mov^T y + sum_j c_j^T x_j + c_0
        s.t.  A_{j,C} x_j = z_j                          (for all blocks j)
              A_mov,C y + sum_j z_j {<=, >=, =} b_C
              x_j in X_j,   y in Y_mov

    Alternates between:
        1. **x-step:** Independent convex block QPs (parallelizable across
           threads).
        2. **z-step:** Exact ``O(nnz)`` closed-form Euclidean projection when
           no master-only variables exist, or a single diagonal-Hessian QP in
           ``(y, s)`` when master-only variables exist.
        3. **u-step:** Scaled dual update with optional over-relaxation and
           adaptive residual balancing for ``rho``.
    """

    def __init__(self, config: ADMMConfig | None = None) -> None:
        """Initializes the ADMM solver.

        Args:
            config: Algorithm and solver configuration. Defaults to
                ``ADMMConfig()`` (HiGHS QP backend, adaptive ``rho``).
        """
        self.config: ADMMConfig = config if config is not None else ADMMConfig()

        self._dw_problem: DWProblem | None = None
        self._master: MasterData | None = None
        self._blocks: list[_ADMMBlock] = []
        self._z_solver: SolverBackend | None = None
        self._executor: ThreadPoolExecutor | None = None

        self._coupling_rows: np.ndarray = np.empty(0, dtype=np.int32)
        self._pure_mov_rows: np.ndarray = np.empty(0, dtype=np.int32)
        self._coupling_senses: np.ndarray = np.empty(0, dtype="<U1")
        self._coupling_rhs: np.ndarray = np.empty(0, dtype=np.float64)
        self._row_degrees: np.ndarray = np.empty(0, dtype=np.float64)
        self._z_base_hessian: sp.csc_matrix | None = None
        self._z_base_c: np.ndarray = np.empty(0, dtype=np.float64)

        self._block_var_offsets: list[tuple[int, int]] = []
        self._var_names: tuple[str, ...] = ()

    def _validate_integrality(self, dw_problem: DWProblem) -> None:
        """Guards against unsupported MIQP on HiGHS."""
        if (
            self.config.subproblem.backend == "highs"
            and not self.config.relax_subproblems
        ):
            has_int = any(
                np.any(b.vtypes != "C") for b in dw_problem.blocks
            ) or np.any(dw_problem.master.vtypes_mov != "C")
            if has_int:
                raise ValueError(
                    "HiGHS does not support MIQP subproblems in ADMM. "
                    "Set relax_subproblems=True for LP/QP relaxation or "
                    "use backend='gurobi'."
                )

    def fit(self, dw_problem: DWProblem) -> ADMM:
        """Builds sparse block QP solvers and the z/MOV projection model.

        Args:
            dw_problem: Sparse decomposed optimization problem.

        Returns:
            ``self`` for method chaining.
        """
        self.close()
        self._validate_integrality(dw_problem)

        self._dw_problem = dw_problem
        self._master = dw_problem.master
        self._var_names = dw_problem.var_names

        cfg = self.config
        master = dw_problem.master
        m0 = dw_problem.master_size

        # Partition master rows into coupling vs. pure-MOV constraints.
        block_row_nnz = np.zeros(m0, dtype=np.int32)
        for block in dw_problem.blocks:
            block_row_nnz += np.diff(block.A_master.tocsr().indptr).astype(
                np.int32
            )

        if master.has_mov:
            mov_row_nnz = np.diff(master.A_mov.tocsr().indptr).astype(np.int32)
            pure_mov_mask = (block_row_nnz == 0) & (mov_row_nnz > 0)
        else:
            pure_mov_mask = np.zeros(m0, dtype=bool)

        self._coupling_rows = np.flatnonzero(~pure_mov_mask).astype(np.int32)
        self._pure_mov_rows = np.flatnonzero(pure_mov_mask).astype(np.int32)
        self._coupling_senses = master.senses[self._coupling_rows]
        self._coupling_rhs = master.rhs[self._coupling_rows]
        m_c = int(self._coupling_rows.size)

        subp_cfg = cfg.subproblem
        if cfg.parallel_subproblems and subp_cfg.threads is None:
            subp_cfg = subp_cfg.replace(threads=1)

        # Build sparse block QP solvers and compute per-row block degrees.
        row_degrees = np.zeros(m_c, dtype=np.float64)
        offsets: list[tuple[int, int]] = []
        cursor = 0
        admm_blocks: list[_ADMMBlock] = []

        for block in dw_problem.blocks:
            offsets.append((cursor, cursor + block.num_vars))
            cursor += block.num_vars

            a_c_csr = block.A_master[self._coupling_rows, :].tocsr()
            nnz_per_row = np.diff(a_c_csr.indptr)
            active_rows = np.flatnonzero(nnz_per_row > 0).astype(np.int32)
            a_active = a_c_csr[active_rows, :].tocsc()
            row_degrees[active_rows] += 1.0

            solver = create_solver_from_parts(
                c=block.c,
                A=block.A_block,
                rhs=block.rhs,
                senses=block.senses,
                lb=block.lb,
                ub=block.ub,
                vtypes=block.vtypes,
                var_names=block.var_names,
                constr_names=block.constr_names,
                config=subp_cfg,
                relax=cfg.relax_subproblems,
                obj_offset=0.0,
                name=f"admm_block_{block.block_id}",
            )
            ab = _ADMMBlock(
                block=block,
                solver=solver,
                active_rows=active_rows,
                a_active=a_active,
            )
            ab.set_rho(cfg.rho)
            admm_blocks.append(ab)

        self._blocks = admm_blocks
        self._block_var_offsets = offsets
        self._row_degrees = row_degrees

        # Build the diagonal-Hessian (y, s) QP when master-only variables exist.
        if master.has_mov:
            self._build_mov_z_solver(master, m_c, cfg)

        if cfg.parallel_subproblems and len(admm_blocks) > 1:
            self._executor = ThreadPoolExecutor(
                max_workers=cfg.max_workers or len(admm_blocks)
            )

        return self

    def _build_mov_z_solver(
        self,
        master: MasterData,
        m_c: int,
        cfg: ADMMConfig,
    ) -> None:
        """Builds the (y, s) diagonal-Hessian QP for the z-update with MOVs.

        Variables: ``[y (n_mov), s (m_c)]`` where
        ``s_i = sum_{j in N(i)} z_{j,i}``.
        Constraints:
            * Coupling rows: ``A_mov,C y + I s {<=, >=, =} b_C``
            * Pure-MOV rows: ``A_mov,M y {<=, >=, =} b_M``
        Hessian: ``diag(0_mov, rho / d_i)`` (strictly diagonal).
        """
        n_mov = master.num_mov
        m_pure = int(self._pure_mov_rows.size)

        a_mov_c = master.A_mov[self._coupling_rows, :].tocsc()
        eye_c = sp.eye(m_c, format="csc", dtype=np.float64)
        top_block = sp.hstack([a_mov_c, eye_c], format="csc")

        if m_pure > 0:
            a_mov_pure = master.A_mov[self._pure_mov_rows, :].tocsc()
            zero_s = sp.csc_matrix((m_pure, m_c), dtype=np.float64)
            bot_block = sp.hstack([a_mov_pure, zero_s], format="csc")
            a_z = sp.vstack([top_block, bot_block], format="csc")
            rhs_z = np.concatenate(
                (self._coupling_rhs, master.rhs[self._pure_mov_rows])
            )
            senses_z = np.concatenate(
                (self._coupling_senses, master.senses[self._pure_mov_rows])
            )
            constr_names_z = tuple(
                master.constr_names[int(i)] for i in self._coupling_rows
            ) + tuple(master.constr_names[int(i)] for i in self._pure_mov_rows)
        else:
            a_z = top_block
            rhs_z = self._coupling_rhs
            senses_z = self._coupling_senses
            constr_names_z = tuple(
                master.constr_names[int(i)] for i in self._coupling_rows
            )

        # For rows with degree 0 (no active blocks), fix s_i == 0.
        s_lb = np.where(self._row_degrees > 0.0, -np.inf, 0.0)
        s_ub = np.where(self._row_degrees > 0.0, np.inf, 0.0)

        c_z = np.concatenate((master.c_mov, np.zeros(m_c, dtype=np.float64)))
        lb_z = np.concatenate((master.lb_mov, s_lb))
        ub_z = np.concatenate((master.ub_mov, s_ub))
        vtypes_z = np.concatenate(
            (master.vtypes_mov, np.full(m_c, "C", dtype="<U1"))
        )
        var_names_z = master.var_names_mov + tuple(
            f"_s_{i}" for i in range(m_c)
        )

        self._z_base_c = c_z.copy()
        inv_deg = np.where(
            self._row_degrees > 0.0,
            1.0 / np.maximum(self._row_degrees, 1.0),
            0.0,
        )
        diag_vals = np.concatenate((np.zeros(n_mov, dtype=np.float64), inv_deg))
        self._z_base_hessian = sp.diags(
            diag_vals, format="csc", dtype=np.float64
        )

        self._z_solver = create_solver_from_parts(
            c=c_z,
            A=a_z,
            rhs=rhs_z,
            senses=senses_z,
            lb=lb_z,
            ub=ub_z,
            vtypes=vtypes_z,
            var_names=var_names_z,
            constr_names=constr_names_z,
            config=cfg.subproblem,
            relax=cfg.relax_subproblems,
            obj_offset=0.0,
            name="admm_z_mov",
        )
        self._z_solver.set_hessian(cfg.rho * self._z_base_hessian)

    def _require_fitted(self) -> tuple[DWProblem, MasterData]:
        if self._dw_problem is None or self._master is None:
            raise RuntimeError("Call fit(dw_problem) before solve().")
        return self._dw_problem, self._master

    def _update_rho(self, rho: float) -> None:
        """Updates the penalty Hessian on all block QPs and the MOV z-QP."""
        for ab in self._blocks:
            ab.set_rho(rho)
        if self._z_solver is not None and self._z_base_hessian is not None:
            self._z_solver.set_hessian(rho * self._z_base_hessian)

    def _project_z_closed_form(
        self,
        w_list: list[np.ndarray],
        m_c: int,
    ) -> list[np.ndarray]:
        """Exact O(nnz) Euclidean projection onto sum_j z_j {<=,>=,=} b_C."""
        w_sum = np.zeros(m_c, dtype=np.float64)
        for ab, w_j in zip(self._blocks, w_list, strict=True):
            w_sum[ab.active_rows] += w_j

        diff = w_sum - self._coupling_rhs
        delta = np.zeros(m_c, dtype=np.float64)
        is_eq = self._coupling_senses == "E"
        is_le = self._coupling_senses == "L"
        is_ge = self._coupling_senses == "G"

        delta[is_eq] = diff[is_eq]
        delta[is_le] = np.maximum(0.0, diff[is_le])
        delta[is_ge] = np.minimum(0.0, diff[is_ge])

        shift = np.where(
            self._row_degrees > 0.0,
            delta / np.maximum(self._row_degrees, 1.0),
            0.0,
        )
        return [
            w_j - shift[ab.active_rows]
            for ab, w_j in zip(self._blocks, w_list, strict=True)
        ]

    def _solve_z_with_mov(
        self,
        w_list: list[np.ndarray],
        rho: float,
        m_c: int,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Solves the diagonal-Hessian (y, s) QP and recovers all z_j."""
        assert self._z_solver is not None
        assert self._master is not None
        n_mov = self._master.num_mov

        w_sum = np.zeros(m_c, dtype=np.float64)
        for ab, w_j in zip(self._blocks, w_list, strict=True):
            w_sum[ab.active_rows] += w_j

        inv_deg = np.where(
            self._row_degrees > 0.0,
            1.0 / np.maximum(self._row_degrees, 1.0),
            0.0,
        )
        c_vec = self._z_base_c.copy()
        c_vec[n_mov:] = -rho * inv_deg * w_sum

        self._z_solver.set_objective(c_vec)
        sol = self._z_solver.optimize()
        if sol.status != SolveStatus.OPTIMAL or sol.x is None:
            raise RuntimeError(
                f"ADMM z/MOV QP failed with status {sol.status.value!r}."
            )

        y_mov = sol.x[:n_mov]
        s_vec = sol.x[n_mov:]
        adj = (s_vec - w_sum) * inv_deg
        z_new = [
            w_j + adj[ab.active_rows]
            for ab, w_j in zip(self._blocks, w_list, strict=True)
        ]
        return y_mov, z_new

    def solve(self) -> ADMMResult:
        """Runs the 2-block Sharing ADMM loop until convergence or max_iter.

        Returns:
            ``ADMMResult`` containing the primal solution, residuals,
            objective trajectory, and timing statistics.
        """
        dw_problem, master = self._require_fitted()
        cfg = self.config
        m_c = int(self._coupling_rows.size)
        alpha = cfg.over_relaxation
        rho = cfg.rho

        total_block_vars = (
            self._block_var_offsets[-1][1] if self._block_var_offsets else 0
        )
        total_vars = total_block_vars + master.num_mov

        # Sparse per-block split copies z_j and scaled duals u_j.
        z_list = [
            np.zeros(ab.active_rows.size, dtype=np.float64)
            for ab in self._blocks
        ]
        u_list = [
            np.zeros(ab.active_rows.size, dtype=np.float64)
            for ab in self._blocks
        ]
        total_split_dim = sum(int(z.size) for z in z_list)
        sqrt_p = float(np.sqrt(max(total_split_dim, 1)))
        sqrt_n = float(np.sqrt(max(total_block_vars, 1)))

        x_full = np.zeros(total_vars, dtype=np.float64)
        objvals: list[float] = []
        primal_res_hist: list[float] = []
        dual_res_hist: list[float] = []
        z_runtime = 0.0

        converged = False
        primal_res = np.inf
        dual_res = np.inf
        final_iter = 0

        for k in range(1, cfg.max_iter + 1):
            final_iter = k

            # Step 1: Parallel or sequential block x-updates.
            if self._executor is not None:
                cur_rho = rho

                def _solve_block(
                    args: tuple[_ADMMBlock, np.ndarray, np.ndarray],
                    rho_val: float = cur_rho,
                ) -> tuple[np.ndarray, np.ndarray]:
                    return args[0].solve(rho_val, args[1], args[2])

                results = list(
                    self._executor.map(
                        _solve_block,
                        zip(self._blocks, z_list, u_list, strict=True),
                    )
                )
            else:
                results = [
                    ab.solve(rho, z_j, u_j)
                    for ab, z_j, u_j in zip(
                        self._blocks, z_list, u_list, strict=True
                    )
                ]

            q_list: list[np.ndarray] = []
            w_list: list[np.ndarray] = []
            obj_val = dw_problem.obj_offset

            for ab, (start, end), (x_j, q_j), z_j, u_j in zip(
                self._blocks,
                self._block_var_offsets,
                results,
                z_list,
                u_list,
                strict=True,
            ):
                x_full[start:end] = x_j
                obj_val += float(ab.block.c @ x_j)
                q_list.append(q_j)
                # Over-relaxation: q_hat = alpha * q_j + (1 - alpha) * z_j.
                q_hat = alpha * q_j + (1.0 - alpha) * z_j
                w_list.append(q_hat + u_j)

            # Step 2: z-update (closed-form or diagonal-Hessian MOV QP).
            t_z0 = time.perf_counter()
            if self._z_solver is not None:
                y_mov, z_new = self._solve_z_with_mov(w_list, rho, m_c)
                x_full[total_block_vars:] = y_mov
                obj_val += float(master.c_mov @ y_mov)
            else:
                z_new = self._project_z_closed_form(w_list, m_c)
            z_runtime += time.perf_counter() - t_z0

            # Step 3: Scaled dual u-update & primal/dual residuals.
            pri_sq = 0.0
            dual_sq = 0.0
            q_norm_sq = 0.0
            z_norm_sq = 0.0
            atu_norm_sq = 0.0

            for idx, (ab, q_j, z_old, z_j, u_j) in enumerate(
                zip(self._blocks, q_list, z_list, z_new, u_list, strict=True)
            ):
                r_j = q_j - z_j
                q_hat = alpha * q_j + (1.0 - alpha) * z_old
                u_new = u_j + (q_hat - z_j)
                u_list[idx] = u_new

                pri_sq += float(r_j @ r_j)
                q_norm_sq += float(q_j @ q_j)
                z_norm_sq += float(z_j @ z_j)

                dz_j = z_j - z_old
                s_vec = rho * np.asarray(ab.a_active_t @ dz_j, dtype=np.float64)
                dual_sq += float(s_vec @ s_vec)

                atu = rho * np.asarray(ab.a_active_t @ u_new, dtype=np.float64)
                atu_norm_sq += float(atu @ atu)

            z_list = z_new

            primal_res = float(np.sqrt(pri_sq))
            dual_res = float(np.sqrt(dual_sq))
            eps_pri = sqrt_p * cfg.abs_tol + cfg.rel_tol * float(
                np.sqrt(max(q_norm_sq, z_norm_sq))
            )
            eps_dual = sqrt_n * cfg.abs_tol + cfg.rel_tol * float(
                np.sqrt(atu_norm_sq)
            )

            objvals.append(obj_val)
            primal_res_hist.append(primal_res)
            dual_res_hist.append(dual_res)

            if cfg.verbose:
                print(
                    f"ADMM Iter {k:4d}: obj={obj_val:.6f}, "
                    f"r={primal_res:.3e} (tol={eps_pri:.3e}), "
                    f"s={dual_res:.3e} (tol={eps_dual:.3e}), rho={rho:.3g}"
                )

            if primal_res <= eps_pri and dual_res <= eps_dual:
                converged = True
                break

            # Adaptive residual balancing (Boyd et al., Section 3.4.1).
            # Check periodically during the early phase so rho stabilizes and
            # does not thrash on damped spiral oscillations.
            rho_adapt_limit = min(100, cfg.max_iter // 2)
            if cfg.adaptive_rho and k <= rho_adapt_limit and k % 10 == 0:
                if primal_res > cfg.rho_mu * dual_res:
                    rho *= cfg.rho_tau
                    for u_j in u_list:
                        u_j /= cfg.rho_tau
                    self._update_rho(rho)
                elif dual_res > cfg.rho_mu * primal_res:
                    rho /= cfg.rho_tau
                    for u_j in u_list:
                        u_j *= cfg.rho_tau
                    self._update_rho(rho)

        subp_time = float(sum(sum(ab.runtimes) for ab in self._blocks))

        return ADMMResult(
            status=SolveStatus.OPTIMAL if converged else SolveStatus.OTHER,
            converged=converged,
            objval=objvals[-1],
            iterations=final_iter,
            primal_residual=primal_res,
            dual_residual=dual_res,
            rho=rho,
            x=x_full,
            var_names=self._var_names,
            objvals=objvals,
            primal_residuals=primal_res_hist,
            dual_residuals=dual_res_hist,
            subproblem_runtime=subp_time,
            z_runtime=z_runtime,
        )

    def get_runtimes_dict(self) -> dict[int, list[float]]:
        """Returns per-iteration block QP runtimes keyed by block ID."""
        return {ab.block_id: list(ab.runtimes) for ab in self._blocks}

    def close(self) -> None:
        """Releases all block QP solvers, z/MOV solver, and thread pool."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        for ab in self._blocks:
            ab.close()
        self._blocks = []
        if self._z_solver is not None:
            self._z_solver.close()
            self._z_solver = None

    def __enter__(self) -> ADMM:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
