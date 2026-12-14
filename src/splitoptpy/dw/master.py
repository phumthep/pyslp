"""Restricted Master Problem (RMP) wrapper for Dantzig-Wolfe Decomposition."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from splitoptpy.config import SolverConfig
from splitoptpy.dw.record import ProposalPQ
from splitoptpy.functions import generate_convex_names
from splitoptpy.optim import (
    Solution,
    SolverBackend,
    SolveStatus,
    create_solver_from_parts,
)
from splitoptpy.problem_class import DWProblem


@dataclass(frozen=True, slots=True)
class BetaColumn:
    """Metadata linking an RMP column index to its subproblem proposal.

    Attributes:
        col_idx: Zero-based column index inside the RMP solver.
        block_id: Subproblem block index.
        dw_iter: Dantzig-Wolfe iteration at which the column was generated.
        is_ray: Whether the column corresponds to an extreme ray.
    """

    col_idx: int
    block_id: int
    dw_iter: int
    is_ray: bool


class MasterProblem:
    """Restricted Master Problem supporting sparse column generation.

    Handles both instances with and without master-only variables uniformly
    using any ``SolverBackend`` (HiGHS or Gurobi).
    """

    def __init__(
        self,
        solver: SolverBackend,
        master_size: int,
        n_subproblems: int,
        num_mov: int,
        mov_names: tuple[str, ...],
        mov_vtypes: np.ndarray | None = None,
        verbose: bool = False,
    ) -> None:
        """Initializes the Restricted Master Problem wrapper.

        Args:
            solver: Underlying LP/MILP solver backend.
            master_size: Number of original master coupling constraints.
            n_subproblems: Number of subproblem blocks (convexity constraints).
            num_mov: Number of master-only variables (leading columns).
            mov_names: Names of master-only variables.
            mov_vtypes: Original variable types (``'C'``, ``'B'``, ``'I'``) for
                master-only variables, saved so integer MOVs can be relaxed
                during LP column generation and restored during integer
                recovery.
            verbose: Whether to print master solve headers.
        """
        self.solver = solver
        self.master_size = int(master_size)
        self.n_subproblems = int(n_subproblems)
        self.num_mov = int(num_mov)
        self.mov_names = mov_names
        if mov_vtypes is None:
            self.mov_vtypes = np.full(self.num_mov, "C", dtype="<U1")
        else:
            self.mov_vtypes = np.asarray(mov_vtypes, dtype="<U1").copy()
        self.verbose = bool(verbose)

        self.beta_columns: list[BetaColumn] = []
        self._active_pqs: list[ProposalPQ] = []
        self._col_ages: list[int] = []
        self.inactive_columns: list[ProposalPQ] = []
        self.columns_removed_total: int = 0
        self.columns_restored_total: int = 0
        self.phase: int = 1
        self.status: SolveStatus = SolveStatus.OTHER
        self.objval: float | None = None
        self.runtimes: list[float] = []
        self.itercounts: list[int] = []

    @classmethod
    def from_dw_problem(
        cls,
        dw_problem: DWProblem,
        config: SolverConfig | None = None,
    ) -> MasterProblem:
        """Constructs the initial RMP (master constraints + convexity rows).

        Args:
            dw_problem: Decomposed problem containing ``MasterData``.
            config: Optional ``SolverConfig`` for the master solver.

        Returns:
            An initialized ``MasterProblem`` ready for column addition.
        """
        cfg = (
            config
            if config is not None
            else SolverConfig(warmstart=True, timelimit=600.0)
        )
        m_data = dw_problem.master
        n_subp = dw_problem.n_subproblems
        m_master = m_data.num_constrs

        convex_names = generate_convex_names(n_subp)
        rhs = np.concatenate((m_data.rhs, np.ones(n_subp, dtype=np.float64)))
        senses = np.concatenate(
            (m_data.senses, np.full(n_subp, "E", dtype="<U1"))
        )
        constr_names = m_data.constr_names + tuple(convex_names)

        if m_data.has_mov:
            zero_convex = sp.csc_matrix(
                (n_subp, m_data.num_mov), dtype=np.float64
            )
            a_init = sp.vstack([m_data.A_mov, zero_convex], format="csc")
        else:
            a_init = sp.csc_matrix((m_master + n_subp, 0), dtype=np.float64)

        # Always relax MOV integrality during LP column generation: LP duals
        # and Farkas dual rays are only defined for a continuous RMP. Original
        # MOV integrality is preserved on ``mov_vtypes`` and restored during
        # integer recovery (``convert_betas_to_binary``).
        solver = create_solver_from_parts(
            c=m_data.c_mov,
            A=a_init,
            rhs=rhs,
            senses=senses,
            lb=m_data.lb_mov,
            ub=m_data.ub_mov,
            vtypes=m_data.vtypes_mov,
            var_names=m_data.var_names_mov,
            constr_names=constr_names,
            config=cfg,
            relax=True,
            obj_offset=0.0,
            name="master",
        )

        return cls(
            solver=solver,
            master_size=m_master,
            n_subproblems=n_subp,
            num_mov=m_data.num_mov,
            mov_names=m_data.var_names_mov,
            mov_vtypes=m_data.vtypes_mov,
            verbose=cfg.verbose,
        )

    def add_columns(self, pending_pqs: list[ProposalPQ]) -> int:
        """Adds all staged sparse columns into the RMP and clears the queue.

        Args:
            pending_pqs: Mutable list of staged ``ProposalPQ`` columns.

        Returns:
            Number of columns added.
        """
        added = 0
        for pq in pending_pqs:
            varname = f"B({pq.block_id},{pq.dw_iter})"
            col_idx = self.solver.add_column(
                obj=pq.obj_coeff,
                row_indices=pq.row_indices,
                row_values=pq.row_values,
                lb=0.0,
                ub=np.inf,
                vtype="C",
                name=varname,
            )
            self.beta_columns.append(
                BetaColumn(
                    col_idx=col_idx,
                    block_id=pq.block_id,
                    dw_iter=pq.dw_iter,
                    is_ray=pq.is_ray,
                )
            )
            self._active_pqs.append(pq)
            self._col_ages.append(0)
            added += 1
        pending_pqs.clear()
        return added

    def add_inactive_column(self, pq: ProposalPQ) -> None:
        """Stores a non-entering column in the inactive pool for later reuse."""
        self.inactive_columns.append(pq)

    def get_reduced_costs(self) -> np.ndarray:
        """Returns LP reduced costs for all active RMP columns."""
        return self.solver.get_reduced_costs()

    def reduce_columns(
        self,
        age_limit: int,
        dual_bound: float | None = None,
        upper_bound: float | None = None,
    ) -> int:
        """Prunes stale non-basic columns from the active RMP into the pool.

        Increments the age of every active ``beta`` column that is strictly
        non-basic (zero primal weight and positive reduced cost) and resets
        the age of active/basic columns. Columns exceeding ``age_limit`` (or
        pruned via reduced-cost fixing when ``dual_bound + rc > upper_bound``)
        are deleted from the LP solver and moved to ``inactive_columns`` while
        always preserving at least one active extreme-point column per block
        so convexity constraints stay feasible.

        Args:
            age_limit: Maximum consecutive non-basic iterations before pruning.
            dual_bound: Optional certified global dual lower bound.
            upper_bound: Optional valid primal upper bound for reduced-cost
                pruning.

        Returns:
            Number of columns removed from the active RMP.
        """
        if self.phase != 2 or self.status != SolveStatus.OPTIMAL:
            return 0
        if not self.beta_columns:
            return 0

        rc = self.solver.get_reduced_costs()
        primal = self.solver.get_primal()

        # Count active extreme-point columns per block so we never empty any
        # block's convexity constraint.
        active_pts = np.zeros(self.n_subproblems, dtype=np.int32)
        for bc in self.beta_columns:
            if not bc.is_ray:
                active_pts[bc.block_id] += 1

        use_rc_fix = (
            dual_bound is not None
            and upper_bound is not None
            and np.isfinite(dual_bound)
            and np.isfinite(upper_bound)
        )

        del_solver_cols: list[int] = []
        keep_betas: list[BetaColumn] = []
        keep_pqs: list[ProposalPQ] = []
        keep_ages: list[int] = []

        for bc, pq, age in zip(
            self.beta_columns, self._active_pqs, self._col_ages, strict=True
        ):
            c_idx = bc.col_idx
            col_val = float(primal[c_idx])
            col_rc = float(rc[c_idx])

            if col_val > 1e-9 or col_rc < 1e-8:
                new_age = 0
                should_drop = False
            else:
                new_age = age + 1
                can_drop = bc.is_ray or int(active_pts[bc.block_id]) > 1
                aged_out = new_age >= age_limit
                rc_pruned = (
                    use_rc_fix
                    and dual_bound is not None
                    and upper_bound is not None
                    and (dual_bound + col_rc > upper_bound + 1e-7)
                )
                should_drop = can_drop and (aged_out or rc_pruned)

            if should_drop:
                if not bc.is_ray:
                    active_pts[bc.block_id] -= 1
                del_solver_cols.append(c_idx)
                self.inactive_columns.append(pq)
            else:
                keep_betas.append(bc)
                keep_pqs.append(pq)
                keep_ages.append(new_age)

        if not del_solver_cols:
            self._col_ages = keep_ages
            return 0

        self.solver.delete_columns(np.asarray(del_solver_cols, dtype=np.int32))
        # Re-solve immediately (0 simplex iterations since only strictly
        # non-basic zero-weight columns were deleted) so solver primal/dual
        # solution arrays stay aligned with the re-indexed beta_columns.
        self.solver.optimize()

        # Re-index surviving beta columns contiguously after the leading MOVs.
        reindexed: list[BetaColumn] = []
        for pos, bc in enumerate(keep_betas):
            reindexed.append(
                BetaColumn(
                    col_idx=self.num_mov + pos,
                    block_id=bc.block_id,
                    dw_iter=bc.dw_iter,
                    is_ray=bc.is_ray,
                )
            )
        self.beta_columns = reindexed
        self._active_pqs = keep_pqs
        self._col_ages = keep_ages
        self.columns_removed_total += len(del_solver_cols)
        return len(del_solver_cols)

    def restore_columns(
        self,
        phase: int,
        lambdas: np.ndarray,
        alphas: np.ndarray,
        rc_tol: float = 1e-6,
    ) -> int:
        """Prices the inactive column pool and restores entering columns.

        Avoids expensive LP/MILP pricing subproblem solves whenever previously
        generated inactive columns already have negative reduced cost (or
        negative Farkas reduced cost in Phase I) at the current RMP duals.

        Args:
            phase: Current Dantzig-Wolfe phase (1 = Farkas, 2 = optimality).
            lambdas: Current master-constraint duals (or Farkas duals).
            alphas: Current convexity-constraint duals (or Farkas duals).
            rc_tol: Minimum negative reduced-cost magnitude required to enter.

        Returns:
            Number of columns restored from the inactive pool.
        """
        if not self.inactive_columns:
            return 0

        duals_full = np.concatenate(
            (
                np.asarray(lambdas, dtype=np.float64).reshape(-1),
                np.asarray(alphas, dtype=np.float64).reshape(-1),
            )
        )

        to_restore: list[ProposalPQ] = []
        remaining: list[ProposalPQ] = []

        for pq in self.inactive_columns:
            dual_dot = (
                float(duals_full[pq.row_indices] @ pq.row_values)
                if pq.row_indices.size > 0
                else 0.0
            )
            if phase == 1:
                entering = dual_dot < -rc_tol
            else:
                entering = (pq.obj_coeff - dual_dot) < -rc_tol

            if entering:
                to_restore.append(pq)
            else:
                remaining.append(pq)

        if not to_restore:
            return 0

        self.inactive_columns = remaining
        restored = self.add_columns(to_restore)
        self.columns_restored_total += restored
        return restored

    def solve(self) -> Solution:
        """Solves the RMP and updates phase, status, and recorded stats.

        Returns:
            ``Solution`` from the underlying solver backend.
        """
        if self.verbose:
            print("\n----- DW Solve: Master Problem")

        solution = self.solver.optimize()
        self.status = solution.status
        self.objval = solution.objval

        if solution.status == SolveStatus.INFEASIBLE:
            self.phase = 1
        elif solution.status == SolveStatus.OPTIMAL:
            self.phase = 2
        elif solution.status == SolveStatus.TIME_LIMIT:
            pass
        else:
            raise RuntimeError(
                f"Master solver terminated with status {solution.status.value}."
            )

        if self.solver.config.record:
            self.runtimes.append(solution.runtime)
            self.itercounts.append(solution.itercount)

        return solution

    def get_duals(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns split dual vectors ``(lambdas, alphas)``.

        In Phase II, ``lambdas`` are the optimal master-constraint duals and
        ``alphas`` are the convexity-constraint duals. In Phase I, they are
        the corresponding components of the canonical Farkas dual ray.

        Returns:
            Tuple ``(lambdas, alphas)`` of 1D float64 arrays.
        """
        duals = self.solver.get_duals()
        return duals[: self.master_size], duals[self.master_size :]

    def get_primal(self) -> np.ndarray:
        """Returns the primal vector (master-only vars followed by betas)."""
        return self.solver.get_primal()

    def convert_betas_to_binary(self) -> None:
        """Converts extreme-point weights to binary and restores MOV types."""
        point_cols = np.array(
            [bc.col_idx for bc in self.beta_columns if not bc.is_ray],
            dtype=np.int32,
        )
        if point_cols.size > 0:
            self.solver.set_var_types(point_cols, ["B"] * int(point_cols.size))

        # Restore original binary/integer types on any master-only variables
        # that were relaxed during LP column generation.
        if self.num_mov > 0:
            int_mov_idx = np.flatnonzero(self.mov_vtypes != "C").astype(
                np.int32
            )
            if int_mov_idx.size > 0:
                int_mov_types = [str(self.mov_vtypes[i]) for i in int_mov_idx]
                self.solver.set_var_types(int_mov_idx, int_mov_types)

    def fix_rounded_betas(self, threshold: float = 0.5) -> None:
        """Converts betas to binary and fixes the largest beta > threshold to 1.

        Args:
            threshold: Minimum fractional weight required to fix a block's
                dominant proposal weight to 1.0.
        """
        primal = self.get_primal()
        self.convert_betas_to_binary()

        best_per_block: dict[int, tuple[float, int]] = {}
        for bc in self.beta_columns:
            if bc.is_ray:
                continue
            val = float(primal[bc.col_idx])
            prev = best_per_block.get(bc.block_id)
            if prev is None or val > prev[0]:
                best_per_block[bc.block_id] = (val, bc.col_idx)

        cols_to_fix = [
            col_idx
            for val, col_idx in best_per_block.values()
            if val > threshold
        ]
        if cols_to_fix:
            idx_arr = np.asarray(cols_to_fix, dtype=np.int32)
            vals_arr = np.ones(idx_arr.size, dtype=np.float64)
            self.solver.fix_vars(idx_arr, vals_arr)

    def reset_betas(self) -> None:
        """Deletes all beta columns while preserving the MOV LP skeleton.

        Used by Branch-and-Price to reuse a single ``MasterProblem`` solver
        across tree nodes: the master coupling rows, convexity rows, master-
        only variable (MOV) columns, and HiGHS/Gurobi MOV simplex basis stay
        intact while all node-specific ``beta`` columns are cleared. Any MOVs
        restored to integer during a binary-RMP heuristic are also relaxed
        back to continuous ``'C'`` so the next node starts as a pure LP.
        """
        n_total = self.solver.num_vars
        if n_total > self.num_mov:
            beta_idx = np.arange(self.num_mov, n_total, dtype=np.int32)
            self.solver.delete_columns(beta_idx)

        if self.num_mov > 0:
            int_mov_idx = np.flatnonzero(self.mov_vtypes != "C").astype(
                np.int32
            )
            if int_mov_idx.size > 0:
                self.solver.set_var_types(
                    int_mov_idx, ["C"] * int(int_mov_idx.size)
                )

        self.beta_columns.clear()
        self._active_pqs.clear()
        self._col_ages.clear()
        self.inactive_columns.clear()
        self.phase = 1
        self.status = SolveStatus.OTHER
        self.objval = None
        self.runtimes.clear()
        self.itercounts.clear()

    def close(self) -> None:
        """Releases native solver resources."""
        self.solver.close()
