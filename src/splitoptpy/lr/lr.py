"""Lagrangian Relaxation with subgradient ascent for block-diagonal problems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp

from splitoptpy.config import LRConfig
from splitoptpy.dw.subproblems import Subproblems
from splitoptpy.heuristics import ProposalPoolCollector
from splitoptpy.optim import (
    SolverBackend,
    SolveStatus,
    create_solver_from_parts,
)
from splitoptpy.problem_class import DWProblem, MasterData


@dataclass(slots=True)
class LRResult:
    """Summary returned by ``LagrangianRelaxation.solve()``.

    Attributes:
        status: Final optimization status.
        dual_bound: Best Lagrangian lower bound achieved across iterations.
        upper_bound: Best known primal upper bound (user-provided or discovered
            from a feasible iterate), or ``None`` if unavailable.
        gap: Relative gap (%) between ``upper_bound`` and ``dual_bound``, or
            ``None`` if ``upper_bound`` is unavailable.
        iterations: Number of dual iterations executed.
        multipliers: Dual multiplier vector ``mu`` of length ``master_size``
            achieving ``dual_bound``.
        x_best_dual: Subproblem + MOV primal solution at ``multipliers``.
        x_ergodic: Running ergodic average of bounded primal iterates (converges
            to a primal-optimal feasible solution on LPs).
        x_feasible: Best primal-feasible solution discovered during iterations,
            or ``None`` if no iterate satisfied all master constraints.
        var_names: Original variable names aligned with ``x_*`` vectors.
        dual_bounds: Per-iteration Lagrangian dual values ``L(mu_k)``.
        best_dual_bounds: Per-iteration monotone best lower bound trajectory.
        subgradient_norms: Per-iteration Euclidean subgradient norms.
        subproblem_runtime: Cumulative solver time across subproblems (seconds).
    """

    status: SolveStatus
    dual_bound: float
    upper_bound: float | None
    gap: float | None
    iterations: int
    multipliers: np.ndarray
    x_best_dual: np.ndarray
    x_ergodic: np.ndarray
    x_feasible: np.ndarray | None
    var_names: tuple[str, ...]
    dual_bounds: list[float]
    best_dual_bounds: list[float]
    subgradient_norms: list[float]
    subproblem_runtime: float

    def to_dataframe(
        self,
        which: Literal["ergodic", "best_dual", "feasible"] = "ergodic",
    ) -> pd.DataFrame:
        """Returns a selected primal vector as a Pandas DataFrame.

        Args:
            which: One of ``"ergodic"``, ``"best_dual"``, or ``"feasible"``.

        Returns:
            DataFrame indexed by variable name with a ``value`` column.

        Raises:
            ValueError: If ``which`` is invalid or ``"feasible"`` was requested
                when no feasible iterate was found.
        """
        if which == "ergodic":
            vec = self.x_ergodic
        elif which == "best_dual":
            vec = self.x_best_dual
        elif which == "feasible":
            if self.x_feasible is None:
                raise ValueError(
                    "No primal-feasible iterate was discovered during LR."
                )
            vec = self.x_feasible
        else:
            raise ValueError(
                f"Unsupported selection {which!r}. "
                "Expected 'ergodic', 'best_dual', or 'feasible'."
            )
        df = pd.DataFrame({"value": vec}, index=pd.Index(self.var_names))
        df.index.name = "name"
        return df


def _compute_dual_bounds(
    senses: np.ndarray,
    master: MasterData | None = None,
    coupling_rows: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes exact box bounds ``(mu_lb, mu_ub)`` for dual multipliers.

    Combines sense sign restrictions (``'L'`` -> ``mu >= 0``, ``'G'`` ->
    ``mu <= 0``, ``'E'`` -> free) with implied dual bounds from any
    single-nonzero unbounded master-only variables on coupling rows.

    Args:
        senses: Canonical senses for the dualized coupling constraints.
        master: Optional ``MasterData`` to inspect unbounded MOV columns.
        coupling_rows: Global master row indices corresponding to ``senses``.

    Returns:
        Tuple ``(mu_lb, mu_ub)`` of float64 arrays.
    """
    m = len(senses)
    mu_lb = np.full(m, -np.inf, dtype=np.float64)
    mu_ub = np.full(m, np.inf, dtype=np.float64)

    mu_lb[senses == "L"] = 0.0
    mu_ub[senses == "G"] = 0.0

    if master is None or not master.has_mov or coupling_rows is None:
        return mu_lb, mu_ub

    # Map global master rows to local coupling row positions (-1 if pure-MOV).
    row_to_local = np.full(master.num_constrs, -1, dtype=np.int32)
    row_to_local[coupling_rows] = np.arange(m, dtype=np.int32)

    a_mov = master.A_mov
    indptr = a_mov.indptr
    indices = a_mov.indices
    data = a_mov.data

    for j in range(master.num_mov):
        start, end = int(indptr[j]), int(indptr[j + 1])
        if end - start != 1:
            continue
        local_r = int(row_to_local[indices[start]])
        if local_r < 0:
            continue
        coeff = float(data[start])
        if abs(coeff) <= 1e-12:
            continue
        cj = float(master.c_mov[j])

        # ub_j = +inf requires c_j + coeff * mu_r >= 0.
        if not np.isfinite(master.ub_mov[j]):
            bound = -cj / coeff
            if coeff > 0.0:
                mu_lb[local_r] = max(mu_lb[local_r], bound)
            else:
                mu_ub[local_r] = min(mu_ub[local_r], bound)

        # lb_j = -inf requires c_j + coeff * mu_r <= 0.
        if not np.isfinite(master.lb_mov[j]):
            bound = -cj / coeff
            if coeff > 0.0:
                mu_ub[local_r] = min(mu_ub[local_r], bound)
            else:
                mu_lb[local_r] = max(mu_lb[local_r], bound)

    return mu_lb, mu_ub


def _project_multipliers(
    mu: np.ndarray,
    mu_lb: np.ndarray,
    mu_ub: np.ndarray,
) -> np.ndarray:
    """Projects multipliers onto the dual-feasible box ``[mu_lb, mu_ub]``."""
    return np.clip(mu, mu_lb, mu_ub)


def _is_master_feasible(
    violation: np.ndarray,
    senses: np.ndarray,
    tol: float = 1e-6,
) -> bool:
    """Checks whether ``violation = A x - b`` satisfies all master senses."""
    is_le = senses == "L"
    is_ge = senses == "G"
    is_eq = senses == "E"
    ok_le = bool(np.all(violation[is_le] <= tol)) if np.any(is_le) else True
    ok_ge = bool(np.all(violation[is_ge] >= -tol)) if np.any(is_ge) else True
    ok_eq = (
        bool(np.all(np.abs(violation[is_eq]) <= tol)) if np.any(is_eq) else True
    )
    return ok_le and ok_ge and ok_eq


class LagrangianRelaxation:
    """Lagrangian Relaxation solver using projected subgradient ascent.

    Dualizes only the master constraints that actually couple subproblem blocks
    (keeping any pure master-only constraints inside an explicit MOV subproblem
    LP). For coupling multipliers ``mu``:

        L(mu) = -mu^T b_C + c_0
                + min_{y in Y_mov} (c_mov + A_mov,C^T mu)^T y
                + sum_j min_{x_j in X_j} (c_j + A_j,C^T mu)^T x_j

    and maximizes the concave dual function ``L(mu)`` via projected subgradient
    ascent.
    """

    def __init__(self, config: LRConfig | None = None) -> None:
        """Initializes the Lagrangian Relaxation solver.

        Args:
            config: Algorithm and solver configuration. Defaults to
                ``LRConfig()`` (HiGHS backend, Polyak step rule).
        """
        self.config: LRConfig = config if config is not None else LRConfig()
        self.subproblems: Subproblems | None = None

        self._dw_problem: DWProblem | None = None
        self._master: MasterData | None = None
        self._mov_solver: SolverBackend | None = None
        self._mov_runtime: float = 0.0

        self._coupling_rows: np.ndarray = np.empty(0, dtype=np.int32)
        self._pure_mov_rows: np.ndarray = np.empty(0, dtype=np.int32)
        self._coupling_senses: np.ndarray = np.empty(0, dtype="<U1")
        self._coupling_rhs: np.ndarray = np.empty(0, dtype=np.float64)
        self._mu_lb: np.ndarray = np.empty(0, dtype=np.float64)
        self._mu_ub: np.ndarray = np.empty(0, dtype=np.float64)

        self._a_mov_c: sp.csc_matrix | None = None
        self._a_mov_c_t: sp.csr_matrix | None = None
        self._block_var_offsets: list[tuple[int, int]] = []
        self._var_names: tuple[str, ...] = ()
        self._init_mu_coupling: np.ndarray | None = None

    def fit(
        self,
        dw_problem: DWProblem,
        init_multipliers: np.ndarray | None = None,
    ) -> LagrangianRelaxation:
        """Builds subproblem solvers for Lagrangian Relaxation.

        Automatically separates master constraints into coupling rows (touched
        by at least one subproblem block) and pure-MOV rows (touched only by
        master-only variables). Pure-MOV rows remain primal-enforced inside a
        dedicated MOV subproblem solver, reducing the dual dimension and
        tightening the Lagrangian relaxation.

        Args:
            dw_problem: Sparse decomposed optimization problem.
            init_multipliers: Optional initial multiplier vector of length
                ``dw_problem.master_size``. Defaults to zeros.

        Returns:
            ``self`` for method chaining.
        """
        self.close()
        self._dw_problem = dw_problem
        self._master = dw_problem.master
        self._var_names = dw_problem.var_names
        self._mov_runtime = 0.0

        m0 = dw_problem.master_size
        master = dw_problem.master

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
        self._mu_lb, self._mu_ub = _compute_dual_bounds(
            self._coupling_senses, master, self._coupling_rows
        )

        if master.has_mov:
            self._a_mov_c = master.A_mov[self._coupling_rows, :].tocsc()
            self._a_mov_c_t = self._a_mov_c.T.tocsr()
            if self._pure_mov_rows.size > 0:
                a_mov_pure = master.A_mov[self._pure_mov_rows, :].tocsc()
                pure_names = tuple(
                    master.constr_names[int(i)] for i in self._pure_mov_rows
                )
                self._mov_solver = create_solver_from_parts(
                    c=master.c_mov,
                    A=a_mov_pure,
                    rhs=master.rhs[self._pure_mov_rows],
                    senses=master.senses[self._pure_mov_rows],
                    lb=master.lb_mov,
                    ub=master.ub_mov,
                    vtypes=master.vtypes_mov,
                    var_names=master.var_names_mov,
                    constr_names=pure_names,
                    config=self.config.subproblem,
                    relax=self.config.relax_subproblems,
                    obj_offset=0.0,
                    name="lr_mov_subproblem",
                )
        else:
            self._a_mov_c = None
            self._a_mov_c_t = None

        offsets: list[tuple[int, int]] = []
        cursor = 0
        for block in dw_problem.blocks:
            offsets.append((cursor, cursor + block.num_vars))
            cursor += block.num_vars
        self._block_var_offsets = offsets

        if init_multipliers is None:
            init_c = np.zeros(self._coupling_rows.size, dtype=np.float64)
        else:
            arr = np.asarray(init_multipliers, dtype=np.float64).reshape(-1)
            if arr.shape != (m0,):
                raise ValueError(
                    f"init_multipliers length {len(arr)} != master_size {m0}."
                )
            init_c = arr[self._coupling_rows]
        self._init_mu_coupling = _project_multipliers(
            init_c, self._mu_lb, self._mu_ub
        )

        self.subproblems = Subproblems.from_dw_problem(
            dw_problem,
            config=self.config.subproblem,
            relax=self.config.relax_subproblems,
            parallel=self.config.parallel_subproblems,
            max_workers=self.config.max_workers,
        )
        return self

    def _require_fitted(self) -> tuple[DWProblem, MasterData, Subproblems]:
        if (
            self._dw_problem is None
            or self._master is None
            or self.subproblems is None
        ):
            raise RuntimeError("Call fit(dw_problem) before solve().")
        return self._dw_problem, self._master, self.subproblems

    def _solve_mov_subproblem(
        self, mu_c: np.ndarray
    ) -> (
        tuple[np.ndarray, float, float, np.ndarray]
        | tuple[None, None, float, np.ndarray]
    ):
        """Solves the master-only subproblem over coupling multipliers ``mu_c``.

        Uses ``self._mov_solver`` when pure-MOV constraints are present, or
        solves in closed form when MOVs are only box-constrained.

        Returns:
            When bounded: ``(y, dual_red_obj, orig_obj, a_mov_c @ y)`` where
            ``dual_red_obj`` is a certified lower bound on the reduced MOV
            subproblem minimum (using ``sol.dual_bound`` when solving an
            integer MOV subproblem with ``mipgap > 0``).
            When unbounded: ``(None, None, ray_rc, ray_coupling_col)`` where
            ``ray_rc < 0``.
        """
        assert self._master is not None
        master = self._master
        n_mov = master.num_mov
        m_c = int(self._coupling_rows.size)
        if n_mov == 0:
            return (
                np.empty(0, dtype=np.float64),
                0.0,
                0.0,
                np.zeros(m_c, dtype=np.float64),
            )

        assert self._a_mov_c is not None
        assert self._a_mov_c_t is not None
        eff_c = master.c_mov + np.asarray(
            self._a_mov_c_t @ mu_c, dtype=np.float64
        )

        if self._mov_solver is not None:
            self._mov_solver.set_objective(eff_c)
            sol = self._mov_solver.optimize()
            self._mov_runtime += sol.runtime
            if sol.status == SolveStatus.INFEASIBLE:
                raise ValueError(
                    "Pure master-only constraints are infeasible; original "
                    "problem is infeasible."
                )
            assert sol.x is not None
            q_mov_c = np.asarray(self._a_mov_c @ sol.x, dtype=np.float64)
            if sol.is_ray:
                ray_rc = float(eff_c @ sol.x)
                return None, None, ray_rc, q_mov_c
            assert sol.objval is not None
            # Use the solver's certified MIP dual bound (<= incumbent objval)
            # so L(mu) remains a valid global lower bound even when mipgap > 0.
            dual_red_obj = (
                sol.dual_bound if sol.dual_bound is not None else sol.objval
            )
            orig_obj = float(master.c_mov @ sol.x)
            return sol.x, dual_red_obj, orig_obj, q_mov_c

        # Closed-form box-constrained solve (no pure-MOV constraints).
        y = np.empty(n_mov, dtype=np.float64)
        for j in range(n_mov):
            cj = float(eff_c[j])
            lo = float(master.lb_mov[j])
            hi = float(master.ub_mov[j])
            if cj < -1e-12:
                if not np.isfinite(hi):
                    ray = np.zeros(n_mov, dtype=np.float64)
                    ray[j] = 1.0
                    ray_col = np.asarray(self._a_mov_c @ ray, dtype=np.float64)
                    return None, None, cj, ray_col
                y[j] = hi
            elif cj > 1e-12:
                if not np.isfinite(lo):
                    ray = np.zeros(n_mov, dtype=np.float64)
                    ray[j] = -1.0
                    ray_col = np.asarray(self._a_mov_c @ ray, dtype=np.float64)
                    return None, None, -cj, ray_col
                y[j] = lo
            else:
                # Min-norm tie-breaking avoids extreme spurious subgradients.
                if lo <= 0.0 <= hi:
                    y[j] = 0.0
                elif np.isfinite(lo):
                    y[j] = lo
                elif np.isfinite(hi):
                    y[j] = hi
                else:
                    y[j] = 0.0

        reduced_obj = float(eff_c @ y)
        orig_obj = float(master.c_mov @ y)
        q_mov_c = np.asarray(self._a_mov_c @ y, dtype=np.float64)
        return y, reduced_obj, orig_obj, q_mov_c

    def _compute_step_size(
        self,
        iteration: int,
        dual_val: float,
        best_dual: float,
        best_ub: float | None,
        polyak_scale: float,
        dir_norm_sq: float,
    ) -> float:
        """Computes the dual ascent step size for the configured step rule."""
        cfg = self.config
        if cfg.step_rule == "polyak":
            if best_ub is not None and np.isfinite(best_ub):
                target = best_ub
            else:
                margin = max(0.05 * abs(best_dual), 1.0) * min(
                    1.0, polyak_scale
                )
                target = best_dual + margin
            gap_est = max(target - dual_val, 1e-9)
            return polyak_scale * gap_est / dir_norm_sq

        denom = cfg.step_decay_offset + cfg.step_decay_rate * iteration
        if cfg.step_rule == "diminishing":
            return cfg.step_scale / denom

        return cfg.step_scale / (denom * float(np.sqrt(dir_norm_sq)))

    def solve(self) -> LRResult:
        """Runs projected subgradient ascent to maximize the Lagrangian dual.

        Returns:
            ``LRResult`` containing the best dual bound, multipliers, primal
            solutions, and convergence trajectories.

        Raises:
            ValueError: If any subproblem is infeasible or if an unbounded
                Lagrangian direction cannot be repaired by adjusting ``mu``.
        """
        dw_problem, master, subproblems = self._require_fitted()
        cfg = self.config
        assert self._init_mu_coupling is not None

        mu_c = self._init_mu_coupling.copy()
        m_full = master.num_constrs
        m_c = int(self._coupling_rows.size)
        c_rows = self._coupling_rows
        c_senses = self._coupling_senses
        c_rhs = self._coupling_rhs

        total_block_vars = (
            self._block_var_offsets[-1][1] if self._block_var_offsets else 0
        )
        total_vars = total_block_vars + master.num_mov

        best_dual = -np.inf
        best_mu_c = mu_c.copy()
        best_dual_x = np.zeros(total_vars, dtype=np.float64)

        best_ub: float | None = (
            float(cfg.upper_bound) if cfg.upper_bound is not None else None
        )
        best_feasible_x: np.ndarray | None = None

        ergodic_sum = np.zeros(total_vars, dtype=np.float64)
        ergodic_count = 0
        proposal_pool = (
            ProposalPoolCollector(dw_problem.n_subproblems)
            if cfg.heuristic_freq > 0
            else None
        )

        dual_history: list[float] = []
        best_dual_history: list[float] = []
        grad_norm_history: list[float] = []

        polyak_scale = cfg.step_scale
        no_improve_count = 0
        prev_dir: np.ndarray | None = None
        adam_m = np.zeros(m_c, dtype=np.float64)
        adam_v = np.zeros(m_c, dtype=np.float64)
        final_iter = 0
        final_status = SolveStatus.OPTIMAL

        # Reusable buffer for full-size negative multipliers passed to blocks.
        neg_mu_full = np.zeros(m_full, dtype=np.float64)

        for lr_iter in range(1, cfg.max_iter + 1):
            final_iter = lr_iter

            # Step 1: Solve master-only subproblem.
            y_mov, mov_red_obj, mov_orig_or_rc, q_mov_c = (
                self._solve_mov_subproblem(mu_c)
            )
            if y_mov is None:
                ray_norm_sq = float(q_mov_c @ q_mov_c)
                if ray_norm_sq <= 1e-18:
                    raise ValueError(
                        "Original problem is unbounded (unbounded master-only "
                        "direction with zero coupling column)."
                    )
                step = (-mov_orig_or_rc + 1e-4) / ray_norm_sq
                mu_c = _project_multipliers(
                    mu_c + step * q_mov_c, self._mu_lb, self._mu_ub
                )
                prev_dir = None
                continue

            # Step 2: Solve all block subproblems with c_j + A_j,C^T mu_c.
            neg_mu_full.fill(0.0)
            neg_mu_full[c_rows] = -mu_c
            solutions = subproblems.update_and_solve(2, neg_mu_full)

            repaired_ray = False
            ray_direction = np.zeros(m_c, dtype=np.float64)
            ray_violation = 0.0

            x_iter = np.zeros(total_vars, dtype=np.float64)
            q_total_c = q_mov_c.copy()
            dual_val = (
                -float(mu_c @ c_rhs)
                + dw_problem.obj_offset
                + float(mov_red_obj)
            )
            primal_orig_obj = dw_problem.obj_offset + float(mov_orig_or_rc)

            for subp, sol in zip(subproblems.items, solutions, strict=True):
                if sol.status == SolveStatus.INFEASIBLE:
                    raise ValueError(
                        f"Subproblem {subp.block_id} is infeasible; original "
                        "problem is infeasible."
                    )
                if sol.status == SolveStatus.TIME_LIMIT:
                    final_status = SolveStatus.TIME_LIMIT
                    break
                assert sol.x is not None

                obj_orig_j, q_j_full = subp.project_to_master(sol.x)
                q_j_c = q_j_full[c_rows]
                if sol.is_ray:
                    ray_rc = obj_orig_j + float(mu_c @ q_j_c)
                    if ray_rc < -1e-12:
                        ray_direction += q_j_c
                        ray_violation += -ray_rc
                        repaired_ray = True
                    continue

                assert sol.objval is not None
                # Use the certified MIP dual bound (rather than primal
                # incumbent objval) so L(mu) stays a provably valid lower bound
                # even when subproblems are MILPs solved with mipgap > 0.
                block_dual = (
                    sol.dual_bound if sol.dual_bound is not None else sol.objval
                )
                start, end = self._block_var_offsets[subp.block_id]
                x_iter[start:end] = sol.x
                q_total_c += q_j_c
                dual_val += block_dual
                primal_orig_obj += obj_orig_j

            if final_status == SolveStatus.TIME_LIMIT:
                break

            if repaired_ray:
                ray_norm_sq = float(ray_direction @ ray_direction)
                if ray_norm_sq <= 1e-18:
                    raise ValueError(
                        "Subproblem is unbounded with zero coupling column; "
                        "original problem is unbounded."
                    )
                step = (ray_violation + 1e-4) / ray_norm_sq
                mu_c = _project_multipliers(
                    mu_c + step * ray_direction, self._mu_lb, self._mu_ub
                )
                prev_dir = None
                continue

            if master.num_mov > 0:
                x_iter[total_block_vars:] = y_mov

            # Subgradient g = A_C x - b_C on dualized coupling rows.
            subgrad = q_total_c - c_rhs
            grad_norm = float(np.linalg.norm(subgrad))

            ergodic_sum += x_iter
            ergodic_count += 1

            # Pure-MOV rows are already feasible inside _mov_solver, so
            # feasibility on coupling rows implies full primal feasibility.
            if _is_master_feasible(subgrad, c_senses) and (
                best_ub is None or primal_orig_obj < best_ub
            ):
                best_ub = primal_orig_obj
                best_feasible_x = x_iter.copy()

            # Periodically run the restricted proposal-pool MIP heuristic to
            # discover certified primal upper bounds live during LR ascent.
            if proposal_pool is not None:
                proposal_pool.record_full(x_iter, self._block_var_offsets)
                if lr_iter % cfg.heuristic_freq == 0:
                    h_res = proposal_pool.run_heuristic(
                        dw_problem=dw_problem,
                        solver_config=cfg.subproblem,
                        relax=cfg.relax_subproblems,
                    )
                    if (
                        h_res.feasible
                        and h_res.objval is not None
                        and h_res.x is not None
                        and (best_ub is None or h_res.objval < best_ub)
                    ):
                        best_ub = h_res.objval
                        best_feasible_x = h_res.x.copy()

            if dual_val > best_dual + 1e-10:
                best_dual = dual_val
                best_mu_c = mu_c.copy()
                best_dual_x = x_iter.copy()
                no_improve_count = 0
            else:
                no_improve_count += 1
                if (
                    cfg.step_rule == "polyak"
                    and no_improve_count >= cfg.halve_patience
                ):
                    polyak_scale *= 0.5
                    no_improve_count = 0

            dual_history.append(dual_val)
            best_dual_history.append(best_dual)
            grad_norm_history.append(grad_norm)

            if cfg.verbose:
                ub_str = f"{best_ub:.6f}" if best_ub is not None else "n/a"
                print(
                    f"LR Iter {lr_iter:4d}: L(mu)={dual_val:.6f}, "
                    f"BestLB={best_dual:.6f}, UB={ub_str}, "
                    f"||g||={grad_norm:.4e}"
                )

            if grad_norm <= cfg.grad_tol:
                break

            if best_ub is not None and np.isfinite(best_ub):
                denom = max(abs(best_ub), abs(best_dual), 1e-10)
                rel_gap = max(0.0, best_ub - best_dual) / denom * 100.0
                if rel_gap <= cfg.gap_tol:
                    break

            if cfg.step_rule == "polyak" and polyak_scale < cfg.min_step_scale:
                break

            if cfg.step_rule == "adam":
                beta1, beta2, eps = 0.9, 0.999, 1e-8
                adam_m = beta1 * adam_m + (1.0 - beta1) * subgrad
                adam_v = beta2 * adam_v + (1.0 - beta2) * (subgrad * subgrad)
                m_hat = adam_m / (1.0 - beta1**lr_iter)
                v_hat = adam_v / (1.0 - beta2**lr_iter)
                denom = cfg.step_decay_offset + cfg.step_decay_rate * lr_iter
                step = cfg.step_scale / denom
                mu_c = _project_multipliers(
                    mu_c + step * m_hat / (np.sqrt(v_hat) + eps),
                    self._mu_lb,
                    self._mu_ub,
                )
                prev_dir = None
                continue

            # Standard or CFM deflected subgradient ascent direction.
            if cfg.deflection and prev_dir is not None:
                prev_norm_sq = float(prev_dir @ prev_dir)
                dot_val = float(subgrad @ prev_dir)
                if prev_norm_sq > 1e-18 and dot_val < 0.0:
                    beta = -1.5 * dot_val / prev_norm_sq
                    direction = subgrad + beta * prev_dir
                else:
                    direction = subgrad
            else:
                direction = subgrad

            dir_norm_sq = float(direction @ direction)
            if dir_norm_sq <= 1e-18:
                break

            step = self._compute_step_size(
                iteration=lr_iter,
                dual_val=dual_val,
                best_dual=best_dual,
                best_ub=best_ub,
                polyak_scale=polyak_scale,
                dir_norm_sq=dir_norm_sq,
            )
            mu_c = _project_multipliers(
                mu_c + step * direction, self._mu_lb, self._mu_ub
            )
            prev_dir = direction

        if ergodic_count == 0:
            raise ValueError(
                "Lagrangian Relaxation could not find a bounded dual point "
                f"within {cfg.max_iter} iterations."
            )

        x_ergodic = ergodic_sum / float(ergodic_count)

        ergodic_violation = self._compute_master_violation(x_ergodic)
        if _is_master_feasible(ergodic_violation, master.senses):
            ergodic_obj = self._compute_original_obj(x_ergodic)
            if best_ub is None or ergodic_obj < best_ub:
                best_ub = ergodic_obj
                best_feasible_x = x_ergodic.copy()

        # Final proposal-pool heuristic pass if enabled and not just executed.
        if (
            proposal_pool is not None
            and final_iter > 0
            and final_iter % cfg.heuristic_freq != 0
        ):
            h_res = proposal_pool.run_heuristic(
                dw_problem=dw_problem,
                solver_config=cfg.subproblem,
                relax=cfg.relax_subproblems,
            )
            if (
                h_res.feasible
                and h_res.objval is not None
                and h_res.x is not None
                and (best_ub is None or h_res.objval < best_ub)
            ):
                best_ub = h_res.objval
                best_feasible_x = h_res.x.copy()

        gap: float | None = None
        if best_ub is not None and np.isfinite(best_ub):
            denom = max(abs(best_ub), abs(best_dual), 1e-10)
            gap = max(0.0, best_ub - best_dual) / denom * 100.0

        best_mu_full = np.zeros(m_full, dtype=np.float64)
        best_mu_full[c_rows] = best_mu_c

        subp_time = (
            float(sum(sum(v) for v in subproblems.runtimes.values()))
            + self._mov_runtime
        )

        return LRResult(
            status=final_status,
            dual_bound=best_dual,
            upper_bound=best_ub,
            gap=gap,
            iterations=final_iter,
            multipliers=best_mu_full,
            x_best_dual=best_dual_x,
            x_ergodic=x_ergodic,
            x_feasible=best_feasible_x,
            var_names=self._var_names,
            dual_bounds=dual_history,
            best_dual_bounds=best_dual_history,
            subgradient_norms=grad_norm_history,
            subproblem_runtime=subp_time,
        )

    def _compute_master_violation(self, x_full: np.ndarray) -> np.ndarray:
        """Computes ``A_master x - rhs`` for a full primal vector."""
        dw_problem, master, _ = self._require_fitted()
        lhs = np.zeros(master.num_constrs, dtype=np.float64)
        for block, (start, end) in zip(
            dw_problem.blocks, self._block_var_offsets, strict=True
        ):
            lhs += np.asarray(
                block.A_master @ x_full[start:end], dtype=np.float64
            )
        if master.num_mov > 0:
            total_block_vars = (
                self._block_var_offsets[-1][1] if self._block_var_offsets else 0
            )
            lhs += np.asarray(
                master.A_mov @ x_full[total_block_vars:], dtype=np.float64
            )
        return lhs - master.rhs

    def _compute_original_obj(self, x_full: np.ndarray) -> float:
        """Evaluates the original objective ``c^T x + obj_offset``."""
        dw_problem, master, _ = self._require_fitted()
        obj = dw_problem.obj_offset
        for block, (start, end) in zip(
            dw_problem.blocks, self._block_var_offsets, strict=True
        ):
            obj += float(block.c @ x_full[start:end])
        if master.num_mov > 0:
            total_block_vars = (
                self._block_var_offsets[-1][1] if self._block_var_offsets else 0
            )
            obj += float(master.c_mov @ x_full[total_block_vars:])
        return obj

    def get_runtimes_dict(self) -> dict[int, list[float]]:
        """Returns per-iteration solver runtimes keyed by block ID."""
        _, _, subproblems = self._require_fitted()
        return {k: list(v) for k, v in subproblems.runtimes.items()}

    def get_itercounts_dict(self) -> dict[int, list[int]]:
        """Returns per-iteration simplex counts keyed by block ID."""
        _, _, subproblems = self._require_fitted()
        return {k: list(v) for k, v in subproblems.itercounts.items()}

    def close(self) -> None:
        """Releases all subproblem and MOV solver resources."""
        if self._mov_solver is not None:
            self._mov_solver.close()
            self._mov_solver = None
        if self.subproblems is not None:
            self.subproblems.close()
            self.subproblems = None

    def __enter__(self) -> LagrangianRelaxation:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
