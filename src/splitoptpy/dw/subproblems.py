"""Pricing subproblem wrappers with sparse updates and optional threading."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from splitoptpy.config import SolverConfig
from splitoptpy.optim import Solution, SolverBackend, create_solver_from_parts
from splitoptpy.problem_class import BlockData, DWProblem


class Subproblem:
    """Single Dantzig-Wolfe pricing subproblem backed by a sparse solver."""

    def __init__(
        self,
        block: BlockData,
        solver: SolverBackend,
        verbose: bool = False,
    ) -> None:
        """Initializes a pricing subproblem wrapper.

        Args:
            block: Sparse ``BlockData`` for this subproblem.
            solver: Underlying ``SolverBackend`` instance.
            verbose: Whether to print subproblem solve headers.
        """
        self.block = block
        self.block_id = block.block_id
        self.solver = solver
        self.verbose = bool(verbose)
        # Pre-transpose A_master to CSR once for fast matvec (A_master.T @ lam).
        self._a_master_t = block.A_master.T.tocsr()

    @classmethod
    def from_block(
        cls,
        block: BlockData,
        config: SolverConfig | None = None,
        relax: bool = False,
    ) -> Subproblem:
        """Builds a Subproblem solver from a BlockData instance.

        Args:
            block: Sparse block specification.
            config: Optional ``SolverConfig``.
            relax: Whether to relax integer/binary variables to continuous.

        Returns:
            Initialized ``Subproblem``.
        """
        cfg = config if config is not None else SolverConfig(warmstart=False)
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
            config=cfg,
            relax=relax,
            obj_offset=0.0,
            name=f"subproblem_{block.block_id}",
        )
        return cls(block=block, solver=solver, verbose=cfg.verbose)

    def update_objective(self, phase: int, lambdas: np.ndarray) -> None:
        """Updates the subproblem objective via sparse matrix-vector multiply.

        * Phase 1 (Farkas pricing): ``min (A_master^T f_master)^T x``
        * Phase 2 (Reduced-cost pricing): ``min (c - A_master^T lambda)^T x``

        Args:
            phase: Dantzig-Wolfe phase (1 or 2).
            lambdas: 1D master dual vector of length ``master_size``.
        """
        lam = np.asarray(lambdas, dtype=np.float64).reshape(-1)
        dual_contrib = np.asarray(self._a_master_t @ lam, dtype=np.float64)
        new_c = dual_contrib if phase == 1 else self.block.c - dual_contrib
        self.solver.set_objective(new_c)

    def reset_objective(self) -> None:
        """Restores the subproblem objective to its original block cost."""
        self.solver.set_objective(self.block.c)

    def set_var_bounds(
        self,
        col_indices: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
    ) -> None:
        """Updates variable bounds in-place inside the subproblem solver."""
        self.solver.set_var_bounds(col_indices, lb, ub)

    def solve(self) -> Solution:
        """Solves the subproblem with its current objective."""
        if self.verbose:
            print(f"\n----- DW Solve: Subproblem {self.block_id}")
        return self.solver.optimize()

    def project_to_master(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Projects a proposal ``x`` into master objective and constraint space.

        Args:
            x: Subproblem solution or ray vector of length ``num_vars``.

        Returns:
            Tuple ``(P, q_master)`` where ``P = c_j^T x`` and
            ``q_master = A_master_j @ x``.
        """
        obj_coeff = float(self.block.c @ x)
        q_master = np.asarray(self.block.A_master @ x, dtype=np.float64)
        return obj_coeff, q_master

    def close(self) -> None:
        """Releases native solver memory."""
        self.solver.close()


class Subproblems:
    """Manages all independent pricing subproblems with optional threading."""

    def __init__(
        self,
        subproblems: list[Subproblem],
        parallel: bool = False,
        max_workers: int | None = None,
        record_stats: bool = True,
    ) -> None:
        """Initializes the subproblem collection.

        Args:
            subproblems: List of ``Subproblem`` instances in block order.
            parallel: Whether to solve subproblems concurrently across threads.
            max_workers: Optional cap on worker threads when ``parallel=True``.
            record_stats: Whether to track per-block runtimes and iterations.
        """
        self.items = subproblems
        self.n_subproblems = len(subproblems)
        self.parallel = bool(parallel) and self.n_subproblems > 1
        self.max_workers = max_workers
        self.record_stats = bool(record_stats)

        self.runtimes: dict[int, list[float]] = {
            s.block_id: [] for s in subproblems
        }
        self.itercounts: dict[int, list[int]] = {
            s.block_id: [] for s in subproblems
        }
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=max_workers or self.n_subproblems)
            if self.parallel
            else None
        )

    @classmethod
    def from_dw_problem(
        cls,
        dw_problem: DWProblem,
        config: SolverConfig | None = None,
        relax: bool = False,
        parallel: bool = False,
        max_workers: int | None = None,
    ) -> Subproblems:
        """Creates all pricing subproblems from a decomposed DWProblem.

        When ``parallel=True`` and ``config.threads`` is unset, each subproblem
        defaults to ``threads=1`` to avoid CPU core oversubscription.

        Args:
            dw_problem: Decomposed problem containing sparse blocks.
            config: Optional ``SolverConfig`` shared by subproblems.
            relax: Whether to relax subproblem integrality constraints.
            parallel: Whether to solve subproblems concurrently across threads.
            max_workers: Optional cap on worker threads.

        Returns:
            Initialized ``Subproblems`` collection.
        """
        base_cfg = (
            config if config is not None else SolverConfig(warmstart=False)
        )
        if parallel and base_cfg.threads is None:
            base_cfg = base_cfg.replace(threads=1)

        items = [
            Subproblem.from_block(block, config=base_cfg, relax=relax)
            for block in dw_problem.blocks
        ]
        return cls(
            subproblems=items,
            parallel=parallel,
            max_workers=max_workers,
            record_stats=base_cfg.record,
        )

    def _record(self, block_id: int, solution: Solution) -> None:
        if self.record_stats:
            self.runtimes[block_id].append(solution.runtime)
            self.itercounts[block_id].append(solution.itercount)

    def solve_initial(self) -> list[Solution]:
        """Solves all subproblems once using their original cost vectors."""
        if self._executor is not None:
            solutions = list(
                self._executor.map(lambda s: s.solve(), self.items)
            )
        else:
            solutions = [subp.solve() for subp in self.items]

        for subp, sol in zip(self.items, solutions, strict=True):
            self._record(subp.block_id, sol)
        return solutions

    def solve_initial_subset(self, block_ids: Sequence[int]) -> list[Solution]:
        """Resets objective to ``block.c`` and solves selected subproblems.

        Used when reusing persistent subproblem solvers across Branch-and-Price
        nodes where only blocks lacking valid seeded columns need an initial
        proposal.
        """
        selected = [self.items[bid] for bid in block_ids]
        if not selected:
            return []

        def _solve_init(subp: Subproblem) -> Solution:
            subp.reset_objective()
            return subp.solve()

        if self._executor is not None and len(selected) > 1:
            solutions = list(self._executor.map(_solve_init, selected))
        else:
            solutions = [_solve_init(subp) for subp in selected]

        for subp, sol in zip(selected, solutions, strict=True):
            self._record(subp.block_id, sol)
        return solutions

    def update_and_solve(
        self,
        phase: int,
        lambdas: np.ndarray,
    ) -> list[Solution]:
        """Updates objectives using master duals and solves all subproblems.

        Args:
            phase: Dantzig-Wolfe phase (1 = Farkas, 2 = reduced cost).
            lambdas: 1D master dual vector.

        Returns:
            List of ``Solution`` objects aligned with ``self.items``.
        """

        def _solve_one(subp: Subproblem) -> Solution:
            subp.update_objective(phase, lambdas)
            return subp.solve()

        if self._executor is not None:
            solutions = list(self._executor.map(_solve_one, self.items))
        else:
            solutions = [_solve_one(subp) for subp in self.items]

        for subp, sol in zip(self.items, solutions, strict=True):
            self._record(subp.block_id, sol)
        return solutions

    def update_and_solve_subset(
        self,
        block_ids: list[int] | tuple[int, ...],
        phase: int,
        lambdas: np.ndarray,
    ) -> list[Solution]:
        """Updates objectives and solves a selected subset of subproblems.

        Args:
            block_ids: Sequence of zero-based block indices to solve.
            phase: Dantzig-Wolfe phase (1 = Farkas, 2 = reduced cost).
            lambdas: 1D master dual vector.

        Returns:
            List of ``Solution`` objects aligned with ``block_ids``.
        """
        selected = [self.items[bid] for bid in block_ids]
        if not selected:
            return []

        def _solve_one(subp: Subproblem) -> Solution:
            subp.update_objective(phase, lambdas)
            return subp.solve()

        if self._executor is not None and len(selected) > 1:
            solutions = list(self._executor.map(_solve_one, selected))
        else:
            solutions = [_solve_one(subp) for subp in selected]

        for subp, sol in zip(selected, solutions, strict=True):
            self._record(subp.block_id, sol)
        return solutions

    def close(self) -> None:
        """Shuts down any worker pool and releases all subproblem solvers."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        for subp in self.items:
            subp.close()
