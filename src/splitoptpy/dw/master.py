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
            added += 1
        pending_pqs.clear()
        return added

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

    def close(self) -> None:
        """Releases native solver resources."""
        self.solver.close()
