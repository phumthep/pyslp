"""Multi-cut Trust-Region Cutting-Plane Lagrangian Relaxation solver.

Maximizes the concave piecewise-linear Lagrangian dual function ``L(mu)`` using
a disaggregated (multi-cut) outer-approximation master LP stabilized by an
adaptive L-infinity trust region (Linderoth & Wright, 2003):

    max_{theta, mu}  c_0 - b_C^T mu + sum_{u} theta_u
    s.t.             theta_u - (A_{u,C} x_u^k)^T mu <= c_u^T x_u^k   (opt cuts)
                     -(A_{u,C} r_u^k)^T mu          <= c_u^T r_u^k   (feas cuts)
                     mu in [mu_lb, mu_ub] cap [mu_hat - Delta, mu_hat + Delta]

Unlike first-order subgradient methods, the cutting-plane master accumulates
polyhedral curvature across iterations (per block when ``multicut=True``) and
provides a valid upper bound ``master_bound >= L(mu*)`` on the Lagrangian dual
optimum, yielding a rigorous dual stopping criterion even when no primal upper
bound is available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp

from splitoptpy.config import CuttingPlaneLRConfig
from splitoptpy.dw.subproblems import Subproblems
from splitoptpy.heuristics import ProposalPoolCollector
from splitoptpy.lr.lr import (
    _compute_dual_bounds,
    _is_master_feasible,
    _project_multipliers,
)
from splitoptpy.optim import (
    SolverBackend,
    SolveStatus,
    create_solver_from_parts,
)
from splitoptpy.problem_class import DWProblem, MasterData


@dataclass(slots=True)
class CuttingPlaneLRResult:
    """Summary returned by ``CuttingPlaneLR.solve()``.

    Attributes:
        status: Final optimization status.
        dual_bound: Best certified Lagrangian lower bound achieved across
            iterations.
        master_bound: Cutting-plane master upper bound on the Lagrangian dual
            at termination (global certificate when trust region is inactive).
        dual_gap: Final relative outer-approximation gap (%) between
            ``master_bound`` and ``dual_bound``, or ``None`` if unavailable.
        upper_bound: Best known primal upper bound (user-provided or discovered
            from a feasible iterate), or ``None`` if unavailable.
        primal_gap: Final relative gap (%) between ``upper_bound`` and
            ``dual_bound``, or ``None`` if ``upper_bound`` is unavailable.
        iterations: Number of cutting-plane master iterations executed.
        serious_steps: Count of accepted serious steps moving the stability
            center.
        null_steps: Count of rejected null steps refining the cutting-plane
            model.
        cuts_added: Total number of optimality and feasibility cuts added to
            the master LP.
        multipliers: Dual multiplier vector ``mu`` of length ``master_size``
            achieving ``dual_bound``.
        x_best_dual: Primal subproblem + MOV solution at ``multipliers``.
        x_ergodic: Running ergodic average of bounded primal iterates.
        x_feasible: Best primal-feasible solution discovered, or ``None``.
        var_names: Original variable names aligned with ``x_*`` vectors.
        dual_bounds: Per-iteration certified Lagrangian dual values
            ``L(mu_k)``.
        best_dual_bounds: Per-iteration monotone best lower bound trajectory.
        master_bounds: Per-iteration cutting-plane master upper bounds.
        trust_region_radii: Per-iteration trust-region radius trajectory.
        master_runtime: Cumulative solver time spent in the master LP (s).
        subproblem_runtime: Cumulative solver time spent across block and MOV
            subproblems (s).
    """

    status: SolveStatus
    dual_bound: float
    master_bound: float
    dual_gap: float | None
    upper_bound: float | None
    primal_gap: float | None
    iterations: int
    serious_steps: int
    null_steps: int
    cuts_added: int
    multipliers: np.ndarray
    x_best_dual: np.ndarray
    x_ergodic: np.ndarray
    x_feasible: np.ndarray | None
    var_names: tuple[str, ...]
    dual_bounds: list[float]
    best_dual_bounds: list[float]
    master_bounds: list[float]
    trust_region_radii: list[float]
    master_runtime: float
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
                    "No primal-feasible iterate was discovered during "
                    "CuttingPlaneLR."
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


class CuttingPlaneLR:
    """Lagrangian Relaxation with a Multi-Cut Trust-Region Cutting-Plane master.

    Automatically separates master constraints into coupling rows (dualized via
    ``mu``) and pure master-only rows (enforced primally inside a dedicated MOV
    subproblem). Supports both disaggregated multi-cut models (one epigraph
    variable per block + MOV unit) and single-cut aggregation, adaptive
    L-infinity trust-region stabilization (Linderoth & Wright, 2003), exact
    dual feasibility cuts for unbounded subproblem rays, and optional
    interior-point (barrier) master solves.
    """

    def __init__(self, config: CuttingPlaneLRConfig | None = None) -> None:
        """Initializes the Cutting-Plane Lagrangian Relaxation solver.

        Args:
            config: Algorithm and solver configuration. Defaults to
                ``CuttingPlaneLRConfig()`` (HiGHS backend, multi-cut,
                L-infinity trust region enabled).
        """
        self.config: CuttingPlaneLRConfig = (
            config if config is not None else CuttingPlaneLRConfig()
        )
        self.subproblems: Subproblems | None = None

        self._dw_problem: DWProblem | None = None
        self._master: MasterData | None = None
        self._master_lp: SolverBackend | None = None
        self._mov_solver: SolverBackend | None = None
        self._mov_runtime: float = 0.0
        self._master_runtime: float = 0.0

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
        self._n_theta: int = 0
        self._has_mip_subproblems: bool = False

    def fit(
        self,
        dw_problem: DWProblem,
        init_multipliers: np.ndarray | None = None,
    ) -> CuttingPlaneLR:
        """Builds the cutting-plane master LP and subproblem solvers.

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
        self._master_runtime = 0.0

        m0 = dw_problem.master_size
        master = dw_problem.master

        # Partition master rows into coupling vs. pure-MOV constraints so pure
        # master-only rows remain primal-enforced inside _mov_solver.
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

        # Track whether any subproblem actually solves a MILP so the dual
        # stopping test accounts for subproblem.mipgap.
        has_int_blocks = any(
            bool(np.any(block.vtypes != "C")) for block in dw_problem.blocks
        )
        has_int_mov = master.has_mov and bool(np.any(master.vtypes_mov != "C"))
        self._has_mip_subproblems = (not self.config.relax_subproblems) and (
            has_int_blocks or has_int_mov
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
                    name="cp_lr_mov_subproblem",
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

        # Build the cutting-plane master LP (only needed if coupling rows > 0).
        # Variables: [theta_0, ..., theta_{n_theta-1}, mu_0, ..., mu_{m_c-1}].
        # Objective (minimization form of max c_0 - b_C^T mu + sum_u theta_u):
        #   min  -sum_u theta_u + b_C^T mu
        m_c = int(self._coupling_rows.size)
        n_units = dw_problem.n_subproblems + (1 if master.has_mov else 0)
        self._n_theta = n_units if self.config.multicut else 1
        if m_c > 0:
            n_cols = self._n_theta + m_c
            c_master = np.empty(n_cols, dtype=np.float64)
            c_master[: self._n_theta] = -1.0
            c_master[self._n_theta :] = self._coupling_rhs

            lb_master = np.empty(n_cols, dtype=np.float64)
            ub_master = np.empty(n_cols, dtype=np.float64)
            lb_master[: self._n_theta] = -np.inf
            ub_master[: self._n_theta] = np.inf
            lb_master[self._n_theta :] = self._mu_lb
            ub_master[self._n_theta :] = self._mu_ub

            var_names = tuple(
                [f"theta_{u}" for u in range(self._n_theta)]
                + [f"mu_{i}" for i in range(m_c)]
            )
            self._master_lp = create_solver_from_parts(
                c=c_master,
                A=sp.csc_matrix((0, n_cols), dtype=np.float64),
                rhs=np.empty(0, dtype=np.float64),
                senses=np.empty(0, dtype="<U1"),
                lb=lb_master,
                ub=ub_master,
                vtypes=np.full(n_cols, "C", dtype="<U1"),
                var_names=var_names,
                constr_names=(),
                config=self.config.master,
                relax=True,
                obj_offset=0.0,
                name="cp_lr_master",
            )
            if self.config.use_barrier:
                self._master_lp.set_lp_method("barrier", crossover=False)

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
        tuple[np.ndarray, float, float, float, np.ndarray]
        | tuple[None, None, None, float, np.ndarray]
    ):
        """Solves the master-only subproblem at coupling multipliers ``mu_c``.

        Returns:
            When bounded: ``(y, primal_red_obj, dual_red_obj, orig_obj,
            q_mov_c)``.
            When unbounded: ``(None, None, None, ray_orig_obj, ray_q_c)`` where
            ``ray_orig_obj + mu_c @ ray_q_c < 0``.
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
            orig_obj = float(master.c_mov @ sol.x)
            if sol.is_ray:
                return None, None, None, orig_obj, q_mov_c
            assert sol.objval is not None
            dual_red_obj = (
                sol.dual_bound if sol.dual_bound is not None else sol.objval
            )
            return sol.x, sol.objval, dual_red_obj, orig_obj, q_mov_c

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
                    return None, None, None, float(master.c_mov[j]), ray_col
                y[j] = hi
            elif cj > 1e-12:
                if not np.isfinite(lo):
                    ray = np.zeros(n_mov, dtype=np.float64)
                    ray[j] = -1.0
                    ray_col = np.asarray(self._a_mov_c @ ray, dtype=np.float64)
                    return None, None, None, float(-master.c_mov[j]), ray_col
                y[j] = lo
            else:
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
        return y, reduced_obj, reduced_obj, orig_obj, q_mov_c

    def _add_feasibility_cut(
        self, ray_orig_obj: float, ray_q_c: np.ndarray
    ) -> None:
        """Adds an exact dual feasibility cut ``-(q^T mu) <= c^T r`` to master.

        For a primal ray ``r`` of a subproblem, the Lagrangian dual is finite
        only on the half-space ``c^T r + (A_C r)^T mu >= 0``, equivalently
        ``-(A_C r)^T mu <= c^T r``.
        """
        assert self._master_lp is not None
        nz = np.flatnonzero(np.abs(ray_q_c) > 1e-12).astype(np.int32)
        if nz.size == 0:
            raise ValueError(
                "Subproblem is unbounded with zero coupling column; "
                "original problem is unbounded."
            )
        col_indices = self._n_theta + nz
        col_values = -ray_q_c[nz]
        self._master_lp.add_row(
            col_indices=col_indices,
            col_values=col_values,
            lb=-np.inf,
            ub=float(ray_orig_obj),
        )

    def _add_optimality_cuts(
        self,
        unit_orig_objs: list[float],
        unit_qs: list[np.ndarray],
        unit_primal_reds: list[float],
        theta_vals: np.ndarray | None,
        force: bool = False,
    ) -> int:
        """Adds violated optimality cuts ``theta_u - q_u^T mu <= p_u``.

        Args:
            unit_orig_objs: Original costs ``p_u = c_u^T x_u`` per unit.
            unit_qs: Coupling projections ``q_u = A_{u,C} x_u`` per unit.
            unit_primal_reds: Reduced objectives ``p_u + q_u^T mu`` per unit.
            theta_vals: Current master ``theta`` values (or ``None`` on iter 0).
            force: If True, add cuts unconditionally (used on initialization).

        Returns:
            Number of cut rows added to the master LP.
        """
        assert self._master_lp is not None
        cut_tol = self.config.cut_tol
        added = 0

        if self.config.multicut:
            for u, (p_u, q_u, red_u) in enumerate(
                zip(unit_orig_objs, unit_qs, unit_primal_reds, strict=True)
            ):
                if not force and theta_vals is not None:
                    # Cut violation at (theta_u, mu_k) is theta_u - red_u.
                    violation = float(theta_vals[u]) - float(red_u)
                    if violation <= cut_tol:
                        continue
                nz = np.flatnonzero(np.abs(q_u) > 1e-12).astype(np.int32)
                col_indices = np.empty(nz.size + 1, dtype=np.int32)
                col_values = np.empty(nz.size + 1, dtype=np.float64)
                col_indices[0] = u
                col_values[0] = 1.0
                if nz.size > 0:
                    col_indices[1:] = self._n_theta + nz
                    col_values[1:] = -q_u[nz]
                self._master_lp.add_row(
                    col_indices=col_indices,
                    col_values=col_values,
                    lb=-np.inf,
                    ub=float(p_u),
                )
                added += 1
            return added

        # Single-cut mode: aggregate all units into a single epigraph variable.
        p_sum = float(sum(unit_orig_objs))
        red_sum = float(sum(unit_primal_reds))
        if not force and theta_vals is not None:
            violation = float(theta_vals[0]) - red_sum
            if violation <= cut_tol:
                return 0
        q_sum = np.zeros(self._coupling_rows.size, dtype=np.float64)
        for q_u in unit_qs:
            q_sum += q_u
        nz = np.flatnonzero(np.abs(q_sum) > 1e-12).astype(np.int32)
        col_indices = np.empty(nz.size + 1, dtype=np.int32)
        col_values = np.empty(nz.size + 1, dtype=np.float64)
        col_indices[0] = 0
        col_values[0] = 1.0
        if nz.size > 0:
            col_indices[1:] = self._n_theta + nz
            col_values[1:] = -q_sum[nz]
        self._master_lp.add_row(
            col_indices=col_indices,
            col_values=col_values,
            lb=-np.inf,
            ub=p_sum,
        )
        return 1

    def _set_trust_region_bounds(
        self, center: np.ndarray, radius: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Applies L-infinity trust-region bounds intersected with dual box.

        Args:
            center: Stability center ``mu_hat`` of length ``m_c``.
            radius: Trust-region radius ``Delta > 0`` (or ``np.inf`` to disable
                the trust-region box and restore natural dual bounds).

        Returns:
            Tuple ``(eff_lb, eff_ub)`` of applied lower and upper bounds on
            ``mu``.
        """
        assert self._master_lp is not None
        m_c = int(self._coupling_rows.size)
        if np.isfinite(radius):
            eff_lb = np.maximum(self._mu_lb, center - radius)
            eff_ub = np.minimum(self._mu_ub, center + radius)
        else:
            eff_lb = self._mu_lb.copy()
            eff_ub = self._mu_ub.copy()
        mu_cols = np.arange(self._n_theta, self._n_theta + m_c, dtype=np.int32)
        self._master_lp.set_var_bounds(mu_cols, eff_lb, eff_ub)
        return eff_lb, eff_ub

    def _is_on_tr_boundary(
        self,
        mu_c: np.ndarray,
        center: np.ndarray,
        radius: float,
        tol: float = 1e-6,
    ) -> bool:
        """Checks whether ``mu_c`` hits an active trust-region box face.

        Distinguishes active trust-region bounds from natural dual sign bounds
        (e.g., ``mu_i >= 0`` for ``<=`` rows): a coordinate counts as touching
        the trust-region boundary only when the trust-region face is strictly
        tighter than the natural dual bound on that side.
        """
        if not np.isfinite(radius) or mu_c.size == 0:
            return False
        tr_lo = center - radius
        tr_hi = center + radius
        active_lo = (tr_lo > self._mu_lb + 1e-9) & (mu_c - tr_lo <= tol)
        active_hi = (tr_hi < self._mu_ub - 1e-9) & (tr_hi - mu_c <= tol)
        return bool(np.any(active_lo | active_hi))

    def _solve_master_with_guards(
        self,
        center: np.ndarray,
        radius: float,
    ) -> tuple[SolveStatus, np.ndarray | None, float, float]:
        """Solves the cutting-plane master LP with TR/barrier recovery guards.

        If newly added feasibility cuts render the current trust-region box
        infeasible, the trust-region radius is doubled (up to removing the box)
        before declaring global dual infeasibility. If an interior-point solve
        fails numerically, temporarily retries with simplex.

        Returns:
            Tuple ``(status, sol_vec, master_bound, updated_radius)``.
        """
        assert self._master_lp is not None
        assert self._dw_problem is not None
        cfg = self.config
        cur_radius = radius
        used_fallback_simplex = False
        temp_unbounded_box = False

        # Allow up to 16 radius doublings + 1 unconstrained attempt.
        for _ in range(18):
            try:
                sol = self._master_lp.optimize()
            except RuntimeError:
                if cfg.use_barrier and not used_fallback_simplex:
                    self._master_lp.set_lp_method("simplex", crossover=True)
                    used_fallback_simplex = True
                    continue
                raise

            self._master_runtime += sol.runtime

            if sol.status == SolveStatus.OPTIMAL:
                assert sol.x is not None
                assert sol.objval is not None
                if used_fallback_simplex and cfg.use_barrier:
                    self._master_lp.set_lp_method("barrier", crossover=False)
                # Master minimizes -sum(theta) + b_C^T mu, so the concave dual
                # outer approximation is c_0 - min_obj.
                master_bound = self._dw_problem.obj_offset - sol.objval
                return SolveStatus.OPTIMAL, sol.x, master_bound, cur_radius

            if sol.status == SolveStatus.TIME_LIMIT:
                if used_fallback_simplex and cfg.use_barrier:
                    self._master_lp.set_lp_method("barrier", crossover=False)
                return SolveStatus.TIME_LIMIT, None, np.inf, cur_radius

            if sol.status == SolveStatus.INFEASIBLE:
                # A tight trust region may conflict with newly added dual
                # feasibility cuts; expand the box before giving up.
                if np.isfinite(cur_radius):
                    if cur_radius < cfg.tr_max_radius:
                        cur_radius = min(cur_radius * 2.0, cfg.tr_max_radius)
                    else:
                        cur_radius = np.inf
                    self._set_trust_region_bounds(center, cur_radius)
                    continue
                raise ValueError(
                    "Cutting-plane dual master is infeasible; original "
                    "problem is unbounded."
                )

            if sol.status == SolveStatus.UNBOUNDED:
                # Pure Kelley (trust_region=False) can be unbounded on early
                # iterations before enough cuts enclose the dual domain.
                if not temp_unbounded_box:
                    temp_unbounded_box = True
                    self._set_trust_region_bounds(center, 1e6)
                    continue
                raise ValueError(
                    "Cutting-plane master remained unbounded even inside a "
                    "bounded dual box."
                )

        raise RuntimeError(
            "Cutting-plane master LP failed to converge after recovery."
        )

    def _evaluate_subproblems(
        self,
        mu_c: np.ndarray,
        neg_mu_full: np.ndarray,
    ) -> tuple[
        SolveStatus,
        float,
        float,
        float,
        list[float],
        list[np.ndarray],
        list[float],
        np.ndarray | None,
        list[tuple[float, np.ndarray]],
    ]:
        """Evaluates all block subproblems and the MOV subproblem at ``mu_c``.

        Returns:
            Tuple ``(status, dual_cert, dual_primal, orig_obj, unit_orig_objs,
            unit_qs, unit_primal_reds, x_iter, rays)``.
            When any unit is unbounded, ``status == SolveStatus.UNBOUNDED`` and
            ``rays`` contains ``(ray_orig_obj, ray_q_c)`` pairs for all
            unbounded units so feasibility cuts can be added in batch.
        """
        dw_problem, master, subproblems = self._require_fitted()
        c_rows = self._coupling_rows
        c_rhs = self._coupling_rhs
        m_c = int(c_rows.size)

        rays: list[tuple[float, np.ndarray]] = []

        # Step 1: Master-only subproblem (if MOVs exist).
        y_mov, mov_prim_red, mov_dual_red, mov_orig, q_mov_c = (
            self._solve_mov_subproblem(mu_c)
        )
        if y_mov is None:
            rays.append((mov_orig, q_mov_c))

        # Step 2: Block subproblems with cost c_j + A_{j,C}^T mu_c.
        neg_mu_full.fill(0.0)
        neg_mu_full[c_rows] = -mu_c
        solutions = subproblems.update_and_solve(2, neg_mu_full)

        total_block_vars = (
            self._block_var_offsets[-1][1] if self._block_var_offsets else 0
        )
        total_vars = total_block_vars + master.num_mov
        x_iter = np.zeros(total_vars, dtype=np.float64)

        unit_orig_objs: list[float] = []
        unit_qs: list[np.ndarray] = []
        unit_primal_reds: list[float] = []

        dual_cert = -float(mu_c @ c_rhs) + dw_problem.obj_offset
        dual_primal = -float(mu_c @ c_rhs) + dw_problem.obj_offset
        orig_obj = dw_problem.obj_offset

        if y_mov is not None and master.has_mov:
            assert mov_prim_red is not None
            assert mov_dual_red is not None
            dual_cert += float(mov_dual_red)
            dual_primal += float(mov_prim_red)
            orig_obj += float(mov_orig)
            x_iter[total_block_vars:] = y_mov

        for subp, sol in zip(subproblems.items, solutions, strict=True):
            if sol.status == SolveStatus.INFEASIBLE:
                raise ValueError(
                    f"Subproblem {subp.block_id} is infeasible; original "
                    "problem is infeasible."
                )
            if sol.status == SolveStatus.TIME_LIMIT:
                return (
                    SolveStatus.TIME_LIMIT,
                    -np.inf,
                    -np.inf,
                    0.0,
                    [],
                    [],
                    [],
                    None,
                    [],
                )
            assert sol.x is not None
            obj_orig_j, q_j_full = subp.project_to_master(sol.x)
            q_j_c = q_j_full[c_rows]
            if sol.is_ray:
                ray_rc = obj_orig_j + float(mu_c @ q_j_c)
                if ray_rc < -1e-12:
                    rays.append((obj_orig_j, q_j_c))
                continue

            assert sol.objval is not None
            # Certify the Lagrangian lower bound using the MIP dual bound while
            # building valid outer-approximation cuts from the primal incumbent.
            block_dual = (
                sol.dual_bound if sol.dual_bound is not None else sol.objval
            )
            start, end = self._block_var_offsets[subp.block_id]
            x_iter[start:end] = sol.x

            unit_orig_objs.append(obj_orig_j)
            unit_qs.append(q_j_c)
            unit_primal_reds.append(float(sol.objval))

            dual_cert += float(block_dual)
            dual_primal += float(sol.objval)
            orig_obj += obj_orig_j

        if rays:
            return (
                SolveStatus.UNBOUNDED,
                -np.inf,
                -np.inf,
                0.0,
                [],
                [],
                [],
                None,
                rays,
            )

        if master.has_mov:
            assert mov_prim_red is not None
            unit_orig_objs.append(float(mov_orig))
            unit_qs.append(
                q_mov_c if m_c > 0 else np.empty(0, dtype=np.float64)
            )
            unit_primal_reds.append(float(mov_prim_red))

        return (
            SolveStatus.OPTIMAL,
            dual_cert,
            dual_primal,
            orig_obj,
            unit_orig_objs,
            unit_qs,
            unit_primal_reds,
            x_iter,
            [],
        )

    def solve(self) -> CuttingPlaneLRResult:
        """Runs the Multi-Cut Trust-Region Cutting-Plane dual optimization loop.

        Returns:
            ``CuttingPlaneLRResult`` with certified dual bounds, cutting-plane
            master upper bound, multipliers, primal iterates, and diagnostics.

        Raises:
            ValueError: If any subproblem is infeasible or if an unbounded
                Lagrangian ray cannot be cut off (original problem unbounded).
        """
        dw_problem, master, subproblems = self._require_fitted()
        cfg = self.config
        assert self._init_mu_coupling is not None

        m_full = master.num_constrs
        m_c = int(self._coupling_rows.size)
        c_rows = self._coupling_rows
        c_senses = self._coupling_senses
        c_rhs = self._coupling_rhs

        mu_c = self._init_mu_coupling.copy()
        neg_mu_full = np.zeros(m_full, dtype=np.float64)

        best_ub: float | None = (
            float(cfg.upper_bound) if cfg.upper_bound is not None else None
        )
        best_feasible_x: np.ndarray | None = None

        # Effective dual tolerance accounts for MIP subproblem mipgap when
        # subproblems are solved inexactly.
        eff_dual_tol = cfg.dual_gap_tol + (
            cfg.subproblem.mipgap * 100.0 if self._has_mip_subproblems else 0.0
        )

        # Phase 0: Find an initial bounded dual point and add initial cuts so
        # every epigraph variable theta_u is bounded above on iteration 1.
        cuts_added = 0
        init_repairs = 0
        max_init_repairs = max(50, cfg.max_iter)
        while True:
            (
                ev_status,
                init_dual_cert,
                _,
                init_orig_obj,
                init_origs,
                init_qs,
                init_reds,
                x_init,
                rays,
            ) = self._evaluate_subproblems(mu_c, neg_mu_full)
            if ev_status == SolveStatus.OPTIMAL:
                break
            if ev_status == SolveStatus.TIME_LIMIT:
                raise ValueError(
                    "Subproblem time limit reached during CuttingPlaneLR "
                    "initialization."
                )
            # Add feasibility cuts to the master LP and project mu_c out of the
            # unbounded ray cone to locate a bounded starting center.
            ray_dir = np.zeros(m_c, dtype=np.float64)
            ray_viol = 0.0
            for r_orig, r_q in rays:
                if self._master_lp is not None:
                    self._add_feasibility_cut(r_orig, r_q)
                    cuts_added += 1
                ray_dir += r_q
                ray_viol += max(-(r_orig + float(mu_c @ r_q)), 0.0)
            ray_norm_sq = float(ray_dir @ ray_dir)
            if ray_norm_sq <= 1e-18:
                raise ValueError(
                    "Original problem is unbounded (unbounded ray with zero "
                    "coupling column)."
                )
            step = (ray_viol + 1e-4) / ray_norm_sq
            mu_c = _project_multipliers(
                mu_c + step * ray_dir, self._mu_lb, self._mu_ub
            )
            init_repairs += 1
            if init_repairs > max_init_repairs:
                raise ValueError(
                    "CuttingPlaneLR could not find a bounded initial dual "
                    "point."
                )

        assert x_init is not None
        q_init_total = np.zeros(m_c, dtype=np.float64)
        for q_u in init_qs:
            q_init_total += q_u
        init_subgrad = q_init_total - c_rhs
        if _is_master_feasible(init_subgrad, c_senses) and (
            best_ub is None or init_orig_obj < best_ub
        ):
            best_ub = init_orig_obj
            best_feasible_x = x_init.copy()

        best_dual = init_dual_cert
        best_mu_c = mu_c.copy()
        best_dual_x = x_init.copy()
        center_mu = mu_c.copy()

        ergodic_sum = x_init.copy()
        ergodic_count = 1
        proposal_pool = (
            ProposalPoolCollector(dw_problem.n_subproblems)
            if cfg.heuristic_freq > 0
            else None
        )
        if proposal_pool is not None:
            proposal_pool.record_full(x_init, self._block_var_offsets)

        dual_history: list[float] = [init_dual_cert]
        best_dual_history: list[float] = [best_dual]
        master_bound_history: list[float] = []
        radius_history: list[float] = []

        serious_steps = 0
        null_steps = 0
        null_count = 0
        stall_count = 0
        final_iter = 0
        final_status = SolveStatus.OPTIMAL
        last_master_bound = init_dual_cert if m_c == 0 else np.inf

        # If there are no coupling constraints, the initial evaluation is exact.
        if m_c > 0:
            assert self._master_lp is not None
            cuts_added += self._add_optimality_cuts(
                init_origs, init_qs, init_reds, theta_vals=None, force=True
            )
            radius = cfg.tr_init_radius if cfg.trust_region else np.inf
            if cfg.trust_region:
                self._set_trust_region_bounds(center_mu, radius)

            for cp_iter in range(1, cfg.max_iter + 1):
                final_iter = cp_iter

                # Step 1: Solve the cutting-plane master LP for (theta^k, mu^k).
                m_status, m_sol, master_bound, radius = (
                    self._solve_master_with_guards(center_mu, radius)
                )
                if m_status == SolveStatus.TIME_LIMIT:
                    final_status = SolveStatus.TIME_LIMIT
                    break
                assert m_sol is not None

                theta_k = m_sol[: self._n_theta]
                mu_k = _project_multipliers(
                    m_sol[self._n_theta :], self._mu_lb, self._mu_ub
                )
                last_master_bound = master_bound
                master_bound_history.append(master_bound)
                radius_history.append(radius)

                on_tr_boundary = self._is_on_tr_boundary(
                    mu_k, center_mu, radius
                )

                # Step 2: Check master outer-approximation stopping test before
                # running another round of subproblem solves.
                pred_ascent = max(0.0, master_bound - best_dual)
                gap_denom = max(abs(master_bound), abs(best_dual), 1e-10)
                approx_gap = pred_ascent / gap_denom * 100.0
                if approx_gap <= eff_dual_tol:
                    if (
                        not cfg.trust_region
                        or not on_tr_boundary
                        or not np.isfinite(radius)
                        or radius >= cfg.tr_max_radius
                    ):
                        if cfg.verbose:
                            print(
                                f"CP-LR Iter {cp_iter:4d}: Converged "
                                f"(MasterUB={master_bound:.6f}, "
                                f"BestLB={best_dual:.6f}, "
                                f"DualGap={approx_gap:.4f}%)"
                            )
                        break
                    # Solution sits on a tight TR boundary with small local
                    # ascent: double the TR radius to verify global optimality.
                    radius = min(radius * 2.0, cfg.tr_max_radius)
                    self._set_trust_region_bounds(center_mu, radius)
                    continue

                # Step 3: Evaluate all subproblems at trial multipliers mu_k.
                (
                    ev_status,
                    dual_cert,
                    dual_primal,
                    orig_obj,
                    unit_origs,
                    unit_qs,
                    unit_reds,
                    x_iter,
                    rays,
                ) = self._evaluate_subproblems(mu_k, neg_mu_full)

                if ev_status == SolveStatus.TIME_LIMIT:
                    final_status = SolveStatus.TIME_LIMIT
                    break

                if ev_status == SolveStatus.UNBOUNDED:
                    for r_orig, r_q in rays:
                        self._add_feasibility_cut(r_orig, r_q)
                        cuts_added += 1
                    continue

                assert x_iter is not None
                ergodic_sum += x_iter
                ergodic_count += 1

                q_total_c = np.zeros(m_c, dtype=np.float64)
                for q_u in unit_qs:
                    q_total_c += q_u
                subgrad = q_total_c - c_rhs

                if _is_master_feasible(subgrad, c_senses) and (
                    best_ub is None or orig_obj < best_ub
                ):
                    best_ub = orig_obj
                    best_feasible_x = x_iter.copy()

                if proposal_pool is not None:
                    proposal_pool.record_full(x_iter, self._block_var_offsets)
                    if cp_iter % cfg.heuristic_freq == 0:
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

                # Linearization error at the current stability center mu_hat:
                #   e_lin = [L_prim(mu_k) + g(mu_k)^T (mu_hat - mu_k)] - best_lb
                lin_err = max(
                    0.0,
                    dual_primal
                    + float(subgrad @ (center_mu - mu_k))
                    - best_dual,
                )

                # Step 4: Add all violated optimality cuts (both serious and
                # null steps tighten the model at zero extra subproblem cost).
                iter_cuts = self._add_optimality_cuts(
                    unit_origs, unit_qs, unit_reds, theta_vals=theta_k
                )
                cuts_added += iter_cuts

                # Step 5: Linderoth-Wright (2003) serious vs. null step test.
                prev_best_dual = best_dual
                is_serious = (
                    pred_ascent > 0.0
                    and dual_cert
                    >= prev_best_dual + cfg.serious_step_tol * pred_ascent
                ) or (dual_cert > prev_best_dual + 1e-10 and pred_ascent == 0.0)

                if is_serious:
                    serious_steps += 1
                    best_dual = dual_cert
                    best_mu_c = mu_k.copy()
                    best_dual_x = x_iter.copy()
                    center_mu = mu_k.copy()
                    null_count = 0
                    stall_count = 0

                    if cfg.trust_region and np.isfinite(radius):
                        if (
                            on_tr_boundary
                            and dual_cert
                            >= prev_best_dual
                            + cfg.expand_step_tol * pred_ascent
                        ):
                            radius = min(2.0 * radius, cfg.tr_max_radius)
                        self._set_trust_region_bounds(center_mu, radius)
                else:
                    null_steps += 1
                    if dual_cert > best_dual + 1e-10:
                        best_dual = dual_cert
                        best_mu_c = mu_k.copy()
                        best_dual_x = x_iter.copy()

                    if (
                        cfg.trust_region
                        and np.isfinite(radius)
                        and pred_ascent > 1e-12
                    ):
                        rho = (
                            min(1.0, radius)
                            * max(prev_best_dual - dual_cert, lin_err)
                            / pred_ascent
                        )
                        if rho > 0.0:
                            null_count += 1
                        if rho >= 3.0 or (
                            null_count >= cfg.null_step_patience
                            and 1.0 < rho < 3.0
                        ):
                            radius = max(
                                cfg.tr_min_radius, radius / min(rho, 4.0)
                            )
                            self._set_trust_region_bounds(center_mu, radius)
                            null_count = 0
                            stall_count = 0
                        elif iter_cuts == 0:
                            stall_count += 1
                    elif iter_cuts == 0:
                        stall_count += 1

                dual_history.append(dual_cert)
                best_dual_history.append(best_dual)

                # Recompute post-step gaps for logging and termination.
                post_approx_gap = (
                    max(0.0, master_bound - best_dual)
                    / max(abs(master_bound), abs(best_dual), 1e-10)
                    * 100.0
                )

                if cfg.verbose:
                    step_tag = "SERIOUS" if is_serious else "null   "
                    ub_str = f"{best_ub:.6f}" if best_ub is not None else "n/a"
                    rad_str = f"{radius:.3g}" if np.isfinite(radius) else "inf"
                    print(
                        f"CP-LR Iter {cp_iter:4d} [{step_tag}]: "
                        f"L(mu)={dual_cert:.6f}, BestLB={best_dual:.6f}, "
                        f"MasterUB={master_bound:.6f}, "
                        f"DualGap={post_approx_gap:.4f}%, UB={ub_str}, "
                        f"Delta={rad_str}, +{iter_cuts} cuts"
                    )

                # Terminate on primal-dual gap if a valid upper bound is known.
                if best_ub is not None and np.isfinite(best_ub):
                    p_denom = max(abs(best_ub), abs(best_dual), 1e-10)
                    p_gap = max(0.0, best_ub - best_dual) / p_denom * 100.0
                    if p_gap <= cfg.primal_gap_tol:
                        break

                if post_approx_gap <= eff_dual_tol and (
                    not cfg.trust_region
                    or not on_tr_boundary
                    or not np.isfinite(radius)
                    or radius >= cfg.tr_max_radius
                ):
                    break

                if stall_count >= cfg.max_stalls:
                    break

        x_ergodic = ergodic_sum / float(ergodic_count)
        ergodic_violation = self._compute_master_violation(x_ergodic)
        if _is_master_feasible(ergodic_violation, master.senses):
            ergodic_obj = self._compute_original_obj(x_ergodic)
            if best_ub is None or ergodic_obj < best_ub:
                best_ub = ergodic_obj
                best_feasible_x = x_ergodic.copy()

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

        dual_gap: float | None = None
        if np.isfinite(last_master_bound):
            d_denom = max(abs(last_master_bound), abs(best_dual), 1e-10)
            dual_gap = max(0.0, last_master_bound - best_dual) / d_denom * 100.0

        primal_gap: float | None = None
        if best_ub is not None and np.isfinite(best_ub):
            p_denom = max(abs(best_ub), abs(best_dual), 1e-10)
            primal_gap = max(0.0, best_ub - best_dual) / p_denom * 100.0

        best_mu_full = np.zeros(m_full, dtype=np.float64)
        best_mu_full[c_rows] = best_mu_c

        subp_time = (
            float(sum(sum(v) for v in subproblems.runtimes.values()))
            + self._mov_runtime
        )

        return CuttingPlaneLRResult(
            status=final_status,
            dual_bound=best_dual,
            master_bound=last_master_bound,
            dual_gap=dual_gap,
            upper_bound=best_ub,
            primal_gap=primal_gap,
            iterations=final_iter,
            serious_steps=serious_steps,
            null_steps=null_steps,
            cuts_added=cuts_added,
            multipliers=best_mu_full,
            x_best_dual=best_dual_x,
            x_ergodic=x_ergodic,
            x_feasible=best_feasible_x,
            var_names=self._var_names,
            dual_bounds=dual_history,
            best_dual_bounds=best_dual_history,
            master_bounds=master_bound_history,
            trust_region_radii=radius_history,
            master_runtime=self._master_runtime,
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
        """Releases master LP, subproblem, and MOV solver resources."""
        if self._master_lp is not None:
            self._master_lp.close()
            self._master_lp = None
        if self._mov_solver is not None:
            self._mov_solver.close()
            self._mov_solver = None
        if self.subproblems is not None:
            self.subproblems.close()
            self.subproblems = None

    def __enter__(self) -> CuttingPlaneLR:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
