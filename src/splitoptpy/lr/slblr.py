"""Surrogate Level-Based Lagrangian Relaxation (SLBLR) solver.

Implements the decision-based Polyak level-estimation method of
Bragin & Tucker (2022), *Surrogate "Level-Based" Lagrangian Relaxation for
mixed-integer linear programming* (Scientific Reports 12:22417), generalized
with:

- Incremental single-block cyclic updates or parallel mini-batch updates,
- Exact LP multiplier-divergence detection (Eq. 15, ``nu = 0``) with witness
  caching via HiGHS,
- Apollonius-ball contraction detection (Eq. 22, ``nu > 0``) via an exact
  primal-dual FISTA solver over the simplex (handling dual box constraints
  without requiring a commercial QCP/SOCP solver),
- Certified periodic exact Lagrangian dual evaluations ``q(mu_k)`` and
  safeguards against negative stepsizes or unbounded subproblem rays.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Literal

import highspy as hp
import numpy as np
import pandas as pd
import scipy.sparse as sp

from splitoptpy.config import SLBLRConfig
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
class SLBLRResult:
    """Summary returned by ``SurrogateLagrangianRelaxation.solve()``.

    Attributes:
        status: Final optimization status.
        dual_bound: Best certified exact Lagrangian lower bound ``q(mu)``
            achieved across exact dual evaluations.
        upper_bound: Best known primal upper bound (user-provided or discovered
            from a feasible iterate), or ``None`` if unavailable.
        gap: Relative gap (%) between ``upper_bound`` and ``dual_bound``, or
            ``None`` if ``upper_bound`` is unavailable.
        iterations: Number of multiplier-updating iterations executed.
        multipliers: Dual multiplier vector ``mu`` of length ``master_size``
            achieving ``dual_bound``.
        x_best_dual: Primal solution achieving ``dual_bound`` at
            ``multipliers``.
        x_ergodic: Running ergodic average of surrogate primal iterates.
        x_feasible: Best primal-feasible solution discovered, or ``None``.
        var_names: Original variable names aligned with ``x_*`` vectors.
        dual_bounds: Certified exact dual values ``q(mu_k)`` at evaluation
            checkpoints.
        best_dual_bounds: Monotone best certified lower bound trajectory at
            evaluation checkpoints.
        subgradient_norms: Per-iteration surrogate subgradient Euclidean norms.
        surrogate_values: Per-iteration surrogate Lagrangian values
            ``L(x_tilde^k, mu_k)``.
        level_values: Per-iteration level estimates ``q_bar_j``.
        stepsizes: Per-iteration stepsizes ``s^k``.
        level_updates: Total number of level updates triggered by divergence
            detection.
        subproblem_runtime: Cumulative solver time across block and MOV
            subproblems (seconds).
        aux_runtime: Cumulative wall-clock time spent in the auxiliary
            divergence-detection problem (seconds).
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
    surrogate_values: list[float]
    level_values: list[float]
    stepsizes: list[float]
    level_updates: int
    subproblem_runtime: float
    aux_runtime: float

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
                    "No primal-feasible iterate was discovered during SLBLR."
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


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Projects a 1D vector onto the probability simplex ``{w >= 0, sum=1}``."""
    n = v.size
    if n == 1:
        return np.ones(1, dtype=np.float64)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.flatnonzero(cond)[-1])
    theta = cssv[rho] / float(rho + 1)
    return np.maximum(v - theta, 0.0)


class _LPDivergenceDetector:
    """Exact LP feasibility detector for Eq. (15) using HiGHS.

    Tests whether there exists ``mu`` in ``[mu_lb, mu_ub]`` satisfying
    ``||mu - mu^{t+1}|| <= ||mu - mu^t||`` for all steps ``t`` in the current
    window. Each inequality simplifies to the normalized half-space::

        u_t^T mu >= u_t^T m_t

    where ``u_t = (mu^{t+1} - mu^t) / ||mu^{t+1} - mu^t||`` and
    ``m_t = 0.5 * (mu^{t+1} + mu^t)``.
    """

    def __init__(
        self,
        mu_lb: np.ndarray,
        mu_ub: np.ndarray,
        threads: int | None = None,
    ) -> None:
        self._dim = int(mu_lb.size)
        self._mu_lb = mu_lb.copy()
        self._mu_ub = mu_ub.copy()
        self._highs = hp.Highs()
        self._highs.setOptionValue("output_flag", False)
        cur_threads = hp.Highs.getThreadSchedulerNumThreads()
        if threads is not None:
            if cur_threads not in (0, threads):
                hp.Highs.resetGlobalScheduler(True)
            self._highs.setOptionValue("threads", int(threads))
        elif cur_threads > 0:
            self._highs.setOptionValue("threads", cur_threads)

        if self._dim > 0:
            col_lb = np.where(np.isfinite(mu_lb), mu_lb, -hp.kHighsInf)
            col_ub = np.where(np.isfinite(mu_ub), mu_ub, hp.kHighsInf)
            zeros = np.zeros(self._dim, dtype=np.float64)
            empty_i = np.empty(0, dtype=np.int32)
            empty_f = np.empty(0, dtype=np.float64)
            self._highs.addCols(
                self._dim, zeros, col_lb, col_ub, 0, empty_i, empty_i, empty_f
            )

        self._num_rows = 0
        self._witness: np.ndarray | None = None
        self._dirty = False

    @property
    def window_size(self) -> int:
        """Number of active half-space inequalities in the current window."""
        return self._num_rows

    def add_step(
        self,
        mu_prev: np.ndarray,
        mu_next: np.ndarray,
        stepsize: float,  # noqa: ARG002
    ) -> bool:
        """Adds one step inequality; returns False if immediately infeasible."""
        if self._dim == 0:
            return True
        delta = mu_next - mu_prev
        norm = float(np.linalg.norm(delta))
        if norm <= 1e-15:
            return True

        unit = delta / norm
        midpoint = 0.5 * (mu_next + mu_prev)
        rhs = float(unit @ midpoint)

        nz_idx = np.flatnonzero(np.abs(unit) > 1e-15).astype(np.int32)
        if nz_idx.size == 0:
            return True
        nz_vals = unit[nz_idx]

        self._highs.addRow(rhs, hp.kHighsInf, int(nz_idx.size), nz_idx, nz_vals)
        self._num_rows += 1

        if self._witness is None:
            # mu_next is always in [mu_lb, mu_ub] and strictly satisfies the
            # first half-space (since u^T (mu_next - midpoint) = norm / 2 > 0).
            self._witness = mu_next.copy()
        elif float(unit @ self._witness) < rhs - 1e-12:
            self._dirty = True
        return True

    def is_feasible(self) -> bool:
        """Checks feasibility of all inequalities in the current window."""
        if self._dim == 0 or self._num_rows == 0 or not self._dirty:
            return True

        self._highs.run()
        status = self._highs.getModelStatus()
        if status in (
            hp.HighsModelStatus.kUnknown,
            hp.HighsModelStatus.kSolveError,
            hp.HighsModelStatus.kUnboundedOrInfeasible,
        ):
            self._highs.clearSolver()
            self._highs.run()
            status = self._highs.getModelStatus()

        if status == hp.HighsModelStatus.kOptimal:
            self._witness = np.asarray(
                self._highs.getSolution().col_value, dtype=np.float64
            ).copy()
            self._dirty = False
            return True
        if status == hp.HighsModelStatus.kInfeasible:
            return False
        raise RuntimeError(
            "HiGHS LP divergence detector returned unexpected status: "
            f"{self._highs.modelStatusToString(status)}"
        )

    def reset(self) -> None:
        """Clears all accumulated half-space rows for a new level window."""
        if self._num_rows > 0:
            row_idx = np.arange(self._num_rows, dtype=np.int32)
            self._highs.deleteRows(self._num_rows, row_idx)
            self._num_rows = 0
        self._witness = None
        self._dirty = False

    def close(self) -> None:
        """Releases HiGHS native resources."""
        self._highs.clearModel()


class _BallDivergenceDetector:
    """Exact Apollonius-ball intersection detector for Eq. (22) (``nu > 0``).

    Each contraction inequality ``||mu - mu^{t+1}|| <= alpha_t ||mu - mu^t||``
    with ``alpha_t = sqrt(1 - 2 * nu * s^t) in (0, 1)`` is equivalent to
    membership in the closed Euclidean ball ``B(c_t, r_t)`` where::

        c_t = mu^{t+1} + (alpha_t^2 / (1 - alpha_t^2)) * (mu^{t+1} - mu^t)
        r_t = (alpha_t / (1 - alpha_t^2)) * ||mu^{t+1} - mu^t||

    Feasibility of ``[mu_lb, mu_ub] cap (cap_t B(c_t, r_t))`` is decided by
    maximizing the smooth concave dual function over the ``n``-simplex using
    accelerated projected gradient (FISTA with adaptive restart), providing
    rigorous primal (feasible witness) and dual (infeasibility) certificates.
    """

    def __init__(
        self,
        mu_lb: np.ndarray,
        mu_ub: np.ndarray,
        nu: float,
    ) -> None:
        self._dim = int(mu_lb.size)
        self._mu_lb = mu_lb.copy()
        self._mu_ub = mu_ub.copy()
        self._nu = float(nu)

        self._anchor: np.ndarray | None = None
        self._lb_shift: np.ndarray | None = None
        self._ub_shift: np.ndarray | None = None
        self._centers: list[np.ndarray] = []
        self._radii: list[float] = []
        self._witness: np.ndarray | None = None
        self._prev_w: np.ndarray | None = None
        self._dirty = False
        self._forced_infeasible = False

    @property
    def window_size(self) -> int:
        """Number of active ball constraints in the current window."""
        return len(self._centers)

    def add_step(
        self,
        mu_prev: np.ndarray,
        mu_next: np.ndarray,
        stepsize: float,
    ) -> bool:
        """Adds one contraction ball; returns False if infeasible."""
        if self._dim == 0:
            return True
        delta = mu_next - mu_prev
        norm = float(np.linalg.norm(delta))
        if norm <= 1e-15:
            return True

        two_nu_s = min(2.0 * self._nu * stepsize, 0.98)

        alpha_sq = 1.0 - two_nu_s
        alpha = math.sqrt(alpha_sq)
        denom = two_nu_s  # 1 - alpha^2

        if self._anchor is None:
            # mu_next is always in [mu_lb, mu_ub] and strictly inside ball 0.
            self._anchor = mu_next.copy()
            self._lb_shift = self._mu_lb - self._anchor
            self._ub_shift = self._mu_ub - self._anchor
            self._witness = np.zeros(self._dim, dtype=np.float64)

        center_shift = (mu_next - self._anchor) + (alpha_sq / denom) * delta
        radius = (alpha / denom) * norm

        self._centers.append(center_shift)
        self._radii.append(radius)

        assert self._witness is not None
        diff_w = self._witness - center_shift
        if float(diff_w @ diff_w) > radius * radius + 1e-12 * max(
            1.0, radius * radius
        ):
            self._dirty = True
        return True

    def is_feasible(self) -> bool:
        """Checks whether all balls intersect the dual feasible box."""
        if self._forced_infeasible:
            return False
        n = len(self._centers)
        if self._dim == 0 or n == 0 or not self._dirty:
            return True

        assert self._lb_shift is not None
        assert self._ub_shift is not None

        c_new = self._centers[-1]
        r_new = self._radii[-1]

        # Fast-path 1: new ball misses the dual box completely.
        proj_c = np.clip(c_new, self._lb_shift, self._ub_shift)
        box_dist = float(np.linalg.norm(c_new - proj_c))
        if box_dist > r_new + 1e-10 * max(1.0, r_new):
            return False

        # Fast-path 2: new ball is pairwise disjoint from an earlier ball.
        if n > 1:
            prev_c = np.vstack(self._centers[:-1])
            prev_r = np.asarray(self._radii[:-1], dtype=np.float64)
            dists = np.linalg.norm(prev_c - c_new, axis=1)
            r_sums = prev_r + r_new
            if np.any(dists > r_sums + 1e-10 * np.maximum(1.0, r_sums)):
                return False

        # Normalize coordinates to O(1) for numerical conditioning.
        centers_mat = np.vstack(self._centers)
        radii_arr = np.asarray(self._radii, dtype=np.float64)
        scale = max(
            1e-12,
            float(np.max(np.abs(centers_mat))),
            float(np.max(radii_arr)),
        )
        c_s = centers_mat / scale
        r_s_sq = (radii_arr / scale) ** 2
        lb_s = self._lb_shift / scale
        ub_s = self._ub_shift / scale

        # Exact Lipschitz constant of dual gradient: 2 * lambda_max(C_s C_s^T).
        gram = c_s @ c_s.T
        eig_max = float(np.linalg.eigvalsh(gram)[-1])
        lip = max(2.0 * eig_max, 1e-12)
        step = 1.0 / lip

        if self._prev_w is not None and self._prev_w.size < n:
            w = np.zeros(n, dtype=np.float64)
            m_prev = self._prev_w.size
            w[:m_prev] = 0.85 * self._prev_w
            w[m_prev:] = 0.15 / float(n - m_prev)
        else:
            w = np.full(n, 1.0 / float(n), dtype=np.float64)

        y = w.copy()
        t_k = 1.0
        tol = 1e-9

        for _ in range(300):
            lam_y = np.clip(c_s.T @ y, lb_s, ub_s)
            diff_y = c_s - lam_y
            g_y = np.einsum("ij,ij->i", diff_y, diff_y) - r_s_sq

            dual_lb = float(y @ g_y)
            if dual_lb > tol:
                self._prev_w = y.copy()
                return False

            primal_ub = float(np.max(g_y))
            if primal_ub <= tol:
                self._witness = lam_y * scale
                self._prev_w = y.copy()
                self._dirty = False
                return True

            if primal_ub - dual_lb <= tol:
                self._prev_w = y.copy()
                if primal_ub <= 1e-8:
                    self._witness = lam_y * scale
                    self._dirty = False
                    return True
                return False

            w_next = _project_simplex(y + step * g_y)

            # Adaptive gradient restart when momentum opposes ascent.
            if float((y - w_next) @ (w_next - w)) > 0.0:
                t_k = 1.0
                y = w_next.copy()
            else:
                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
                y = w_next + ((t_k - 1.0) / t_next) * (w_next - w)
                t_k = t_next
            w = w_next

        # Final evaluation at w after max FISTA iterations.
        lam_w = np.clip(c_s.T @ w, lb_s, ub_s)
        diff_w = c_s - lam_w
        g_w = np.einsum("ij,ij->i", diff_w, diff_w) - r_s_sq
        self._prev_w = w.copy()
        if float(w @ g_w) > tol:
            return False
        if float(np.max(g_w)) <= 1e-7:
            self._witness = lam_w * scale
            self._dirty = False
            return True
        return float(np.max(g_w)) <= 1e-6

    def reset(self) -> None:
        """Clears all accumulated balls for a new level window."""
        self._anchor = None
        self._lb_shift = None
        self._ub_shift = None
        self._centers.clear()
        self._radii.clear()
        self._witness = None
        self._prev_w = None
        self._dirty = False
        self._forced_infeasible = False

    def close(self) -> None:
        """No native resources to release."""


class SurrogateLagrangianRelaxation:
    """Surrogate Level-Based Lagrangian Relaxation (SLBLR) solver.

    Dualizes only coupling master constraints (keeping any pure master-only
    constraints primal-enforced inside a dedicated MOV subproblem LP) and
    updates multipliers incrementally after solving one block (or a mini-batch
    of blocks) at a time using decision-based Polyak level stepsizes.
    """

    def __init__(self, config: SLBLRConfig | None = None) -> None:
        """Initializes the SLBLR solver.

        Args:
            config: Algorithm and solver configuration. Defaults to
                ``SLBLRConfig()`` (HiGHS backend, cyclic single-block updates,
                exact LP divergence detection).
        """
        self.config: SLBLRConfig = (
            config if config is not None else SLBLRConfig()
        )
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
    ) -> SurrogateLagrangianRelaxation:
        """Builds subproblem solvers for SLBLR.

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
                    name="slblr_mov_subproblem",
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
        tuple[np.ndarray, float, float, float, np.ndarray]
        | tuple[None, None, None, float, np.ndarray]
    ):
        """Solves the master-only subproblem over coupling multipliers.

        Returns:
            When bounded: ``(y, primal_red_obj, dual_red_obj, orig_obj,
            q_mov_c)``. ``primal_red_obj`` is the incumbent reduced objective
            used for the surrogate optimality test (Eq. 11), while
            ``dual_red_obj`` is the certified MIP dual bound used for exact
            Lagrangian dual certification.
            When unbounded: ``(None, None, None, ray_rc, ray_col)``.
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
            if sol.is_ray:
                ray_rc = float(eff_c @ sol.x)
                return None, None, None, ray_rc, q_mov_c
            assert sol.objval is not None
            dual_red_obj = (
                sol.dual_bound if sol.dual_bound is not None else sol.objval
            )
            orig_obj = float(master.c_mov @ sol.x)
            return sol.x, sol.objval, dual_red_obj, orig_obj, q_mov_c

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
                    return None, None, None, cj, ray_col
                y[j] = hi
            elif cj > 1e-12:
                if not np.isfinite(lo):
                    ray = np.zeros(n_mov, dtype=np.float64)
                    ray[j] = -1.0
                    ray_col = np.asarray(self._a_mov_c @ ray, dtype=np.float64)
                    return None, None, None, -cj, ray_col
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

    def _evaluate_exact_dual(
        self,
        mu_c: np.ndarray,
        neg_mu_full: np.ndarray,
    ) -> tuple[
        SolveStatus,
        np.ndarray,
        float,
        float,
        list[np.ndarray],
        list[float],
        list[np.ndarray],
        np.ndarray,
        float,
        np.ndarray,
        np.ndarray | None,
    ]:
        """Solves all blocks and MOVs at ``mu_c`` to certify ``q(mu_c)``.

        Returns:
            Tuple ``(status, mu_c_repaired, dual_val, orig_obj, block_xs,
            block_orig_objs, block_qs, mov_x, mov_orig_obj, mov_q, x_full)``.
            If ``status == SolveStatus.UNBOUNDED``, ``mu_c_repaired`` holds the
            repaired multipliers and callers should re-evaluate.
        """
        dw_problem, master, subproblems = self._require_fitted()
        c_rows = self._coupling_rows
        c_rhs = self._coupling_rhs
        m_c = int(c_rows.size)

        y_mov, _, mov_dual_obj, mov_orig_or_rc, q_mov_c = (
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
            repaired_mu = _project_multipliers(
                mu_c + step * q_mov_c, self._mu_lb, self._mu_ub
            )
            return (
                SolveStatus.UNBOUNDED,
                repaired_mu,
                -np.inf,
                0.0,
                [],
                [],
                [],
                np.empty(0, dtype=np.float64),
                0.0,
                np.zeros(m_c, dtype=np.float64),
                None,
            )

        neg_mu_full.fill(0.0)
        neg_mu_full[c_rows] = -mu_c
        solutions = subproblems.update_and_solve(2, neg_mu_full)

        repaired_ray = False
        ray_direction = np.zeros(m_c, dtype=np.float64)
        ray_violation = 0.0

        total_block_vars = (
            self._block_var_offsets[-1][1] if self._block_var_offsets else 0
        )
        total_vars = total_block_vars + master.num_mov
        x_full = np.zeros(total_vars, dtype=np.float64)

        block_xs: list[np.ndarray] = []
        block_orig_objs: list[float] = []
        block_qs: list[np.ndarray] = []

        dual_val = (
            -float(mu_c @ c_rhs) + dw_problem.obj_offset + float(mov_dual_obj)
        )
        total_orig_obj = dw_problem.obj_offset + float(mov_orig_or_rc)

        for subp, sol in zip(subproblems.items, solutions, strict=True):
            if sol.status == SolveStatus.INFEASIBLE:
                raise ValueError(
                    f"Subproblem {subp.block_id} is infeasible; original "
                    "problem is infeasible."
                )
            if sol.status == SolveStatus.TIME_LIMIT:
                return (
                    SolveStatus.TIME_LIMIT,
                    mu_c,
                    -np.inf,
                    0.0,
                    [],
                    [],
                    [],
                    y_mov,
                    float(mov_orig_or_rc),
                    q_mov_c,
                    None,
                )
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
            # Certify q(mu_c) using the solver's MIP dual lower bound rather
            # than the primal incumbent so q(mu_c) <= z* even when mipgap > 0.
            block_dual = (
                sol.dual_bound if sol.dual_bound is not None else sol.objval
            )
            start, end = self._block_var_offsets[subp.block_id]
            x_full[start:end] = sol.x
            block_xs.append(sol.x.copy())
            block_orig_objs.append(obj_orig_j)
            block_qs.append(q_j_c)
            dual_val += block_dual
            total_orig_obj += obj_orig_j

        if repaired_ray:
            ray_norm_sq = float(ray_direction @ ray_direction)
            if ray_norm_sq <= 1e-18:
                raise ValueError(
                    "Subproblem is unbounded with zero coupling column; "
                    "original problem is unbounded."
                )
            step = (ray_violation + 1e-4) / ray_norm_sq
            repaired_mu = _project_multipliers(
                mu_c + step * ray_direction, self._mu_lb, self._mu_ub
            )
            return (
                SolveStatus.UNBOUNDED,
                repaired_mu,
                -np.inf,
                0.0,
                [],
                [],
                [],
                np.empty(0, dtype=np.float64),
                0.0,
                np.zeros(m_c, dtype=np.float64),
                None,
            )

        if master.num_mov > 0:
            x_full[total_block_vars:] = y_mov

        return (
            SolveStatus.OPTIMAL,
            mu_c,
            dual_val,
            total_orig_obj,
            block_xs,
            block_orig_objs,
            block_qs,
            y_mov.copy(),
            float(mov_orig_or_rc),
            q_mov_c,
            x_full,
        )

    def solve(self) -> SLBLRResult:
        """Runs Surrogate Level-Based Lagrangian Relaxation.

        Returns:
            ``SLBLRResult`` containing certified dual bounds, multipliers,
            primal iterates, and SLBLR convergence diagnostics.

        Raises:
            ValueError: If any subproblem is infeasible or if a bounded dual
                starting point cannot be found.
        """
        dw_problem, master, subproblems = self._require_fitted()
        cfg = self.config
        assert self._init_mu_coupling is not None

        mu_c = self._init_mu_coupling.copy()
        m_full = master.num_constrs
        c_rows = self._coupling_rows
        c_senses = self._coupling_senses
        c_rhs = self._coupling_rhs
        m_c = int(c_rows.size)

        n_blocks = subproblems.n_subproblems
        has_mov = master.has_mov
        total_units = n_blocks + (1 if has_mov else 0)
        batch_size = min(cfg.batch_size, total_units)

        gamma = (
            float(cfg.gamma)
            if cfg.gamma is not None
            else min(1.0, float(batch_size) / float(total_units))
        )
        zeta = float(cfg.zeta)
        eval_dual_every = (
            cfg.eval_dual_every
            if cfg.eval_dual_every is not None
            else max(1, math.ceil(total_units / batch_size))
        )

        total_block_vars = (
            self._block_var_offsets[-1][1] if self._block_var_offsets else 0
        )
        neg_mu_full = np.zeros(m_full, dtype=np.float64)

        # Always use exact LP detection during Phase 0 (when q_bar is None)
        # so straight-line ascent from cold start never falsely triggers
        # ball-contraction infeasibility before crossing the optimal region.
        det_threads = (
            subproblems.items[0].solver.config.threads
            if subproblems.items
            else cfg.subproblem.threads
        )
        lp_detector = _LPDivergenceDetector(
            self._mu_lb, self._mu_ub, threads=det_threads
        )
        ball_detector = (
            _BallDivergenceDetector(self._mu_lb, self._mu_ub, cfg.nu)
            if cfg.nu > 0.0
            else None
        )

        try:
            # Phase 0: Find an initial bounded dual point and exact dual bound.
            init_repairs = 0
            max_init_repairs = max(50, cfg.max_iter)
            while True:
                (
                    ev_status,
                    mu_c,
                    init_dual,
                    total_orig_obj,
                    block_xs,
                    block_orig_objs,
                    block_qs,
                    mov_x,
                    mov_orig_obj,
                    mov_q,
                    x_curr,
                ) = self._evaluate_exact_dual(mu_c, neg_mu_full)
                if ev_status == SolveStatus.OPTIMAL:
                    break
                if ev_status == SolveStatus.TIME_LIMIT:
                    raise ValueError(
                        "Subproblem time limit reached during SLBLR "
                        "initialization."
                    )
                init_repairs += 1
                if init_repairs > max_init_repairs:
                    raise ValueError(
                        "SLBLR could not find a bounded dual point during "
                        "initialization."
                    )

            assert x_curr is not None
            q_total_c = mov_q.copy()
            for q_j in block_qs:
                q_total_c += q_j

            best_dual = init_dual
            best_mu_c = mu_c.copy()
            best_dual_x = x_curr.copy()

            best_ub: float | None = (
                float(cfg.upper_bound) if cfg.upper_bound is not None else None
            )
            best_feasible_x: np.ndarray | None = None

            init_subgrad = q_total_c - c_rhs
            init_grad_norm = float(np.linalg.norm(init_subgrad))
            if _is_master_feasible(init_subgrad, c_senses) and (
                best_ub is None or total_orig_obj < best_ub
            ):
                best_ub = total_orig_obj
                best_feasible_x = x_curr.copy()

            dual_history: list[float] = [init_dual]
            best_dual_history: list[float] = [best_dual]
            grad_norm_history: list[float] = []
            surrogate_history: list[float] = []
            level_history: list[float] = []
            stepsize_history: list[float] = []

            ergodic_sum = x_curr.copy()
            ergodic_count = 1
            proposal_pool = (
                ProposalPoolCollector(dw_problem.n_subproblems)
                if cfg.heuristic_freq > 0
                else None
            )
            if proposal_pool is not None:
                proposal_pool.record_full(x_curr, self._block_var_offsets)

            # Phase 0 uses constant stepsize s^0 (auto-doubling if no
            # divergence occurs across warmup sweeps) until the first
            # divergence detection produces a certified level q_bar_1, unless
            # an explicit init_level or upper_bound was supplied.
            q_bar: float | None
            if cfg.init_level is not None:
                q_bar = max(
                    float(cfg.init_level),
                    init_dual + max(0.05 * abs(init_dual), 1.0),
                )
            elif best_ub is not None and best_ub > init_dual + 1e-9:
                q_bar = best_ub
            else:
                q_bar = None

            phase0_step = float(cfg.init_stepsize)
            phase0_warmup_iters = max(4 * eval_dual_every, 20)
            phase0_no_div_iters = 0
            phase0_prev_best_dual = init_dual
            underest_scale = 0.1

            q_max = -np.inf
            level_updates = 0
            aux_runtime = 0.0
            unit_cursor = 0
            final_iter = 0
            final_status = SolveStatus.OPTIMAL
            last_eval_iter = 0

            def _active_detector() -> (
                _LPDivergenceDetector | _BallDivergenceDetector
            ):
                if q_bar is not None and ball_detector is not None:
                    return ball_detector
                return lp_detector

            def _reset_detectors() -> None:
                lp_detector.reset()
                if ball_detector is not None:
                    ball_detector.reset()

            # Early exit if initial point already has zero subgradient or
            # satisfies the gap tolerance.
            already_optimal = init_grad_norm <= cfg.grad_tol
            if not already_optimal and best_ub is not None:
                denom = max(abs(best_ub), abs(best_dual), 1e-10)
                if max(0.0, best_ub - best_dual) / denom * 100.0 <= cfg.gap_tol:
                    already_optimal = True

            for slblr_iter in range(
                1, 0 if already_optimal else cfg.max_iter + 1
            ):
                final_iter = slblr_iter

                # Select next cyclic batch of subproblem units.
                batch_units = [
                    (unit_cursor + offset) % total_units
                    for offset in range(batch_size)
                ]
                unit_cursor = (unit_cursor + batch_size) % total_units

                batch_blocks = [u for u in batch_units if u < n_blocks]
                solve_mov = has_mov and (n_blocks in batch_units)

                repaired_ray = False
                ray_direction = np.zeros(m_c, dtype=np.float64)
                ray_violation = 0.0

                # Solve MOV unit if included in this batch.
                if solve_mov:
                    y_new, mov_red_new, _, mov_orig_or_rc, q_mov_new = (
                        self._solve_mov_subproblem(mu_c)
                    )
                    if y_new is None:
                        ray_direction += q_mov_new
                        ray_violation += max(-mov_orig_or_rc, 0.0)
                        repaired_ray = True
                    else:
                        old_mov_red = mov_orig_obj + float(mu_c @ mov_q)
                        assert mov_red_new is not None
                        if mov_red_new <= old_mov_red + 1e-12:
                            total_orig_obj += (
                                float(mov_orig_or_rc) - mov_orig_obj
                            )
                            q_total_c += q_mov_new - mov_q
                            mov_x = y_new.copy()
                            mov_orig_obj = float(mov_orig_or_rc)
                            mov_q = q_mov_new
                            x_curr[total_block_vars:] = mov_x

                # Solve selected block subproblems.
                if batch_blocks and not repaired_ray:
                    neg_mu_full.fill(0.0)
                    neg_mu_full[c_rows] = -mu_c
                    sols = subproblems.update_and_solve_subset(
                        batch_blocks, 2, neg_mu_full
                    )
                    for bid, sol in zip(batch_blocks, sols, strict=True):
                        if sol.status == SolveStatus.INFEASIBLE:
                            raise ValueError(
                                f"Subproblem {bid} is infeasible; original "
                                "problem is infeasible."
                            )
                        if sol.status == SolveStatus.TIME_LIMIT:
                            final_status = SolveStatus.TIME_LIMIT
                            break
                        assert sol.x is not None
                        subp = subproblems.items[bid]
                        orig_new, q_new_full = subp.project_to_master(sol.x)
                        q_new_c = q_new_full[c_rows]
                        if sol.is_ray:
                            ray_rc = orig_new + float(mu_c @ q_new_c)
                            if ray_rc < -1e-12:
                                ray_direction += q_new_c
                                ray_violation += -ray_rc
                                repaired_ray = True
                            continue

                        assert sol.objval is not None
                        old_red = block_orig_objs[bid] + float(
                            mu_c @ block_qs[bid]
                        )
                        # Enforce surrogate optimality condition (Eq. 11).
                        if sol.objval <= old_red + 1e-12:
                            total_orig_obj += orig_new - block_orig_objs[bid]
                            q_total_c += q_new_c - block_qs[bid]
                            block_xs[bid] = sol.x.copy()
                            block_orig_objs[bid] = orig_new
                            block_qs[bid] = q_new_c
                            start, end = self._block_var_offsets[bid]
                            x_curr[start:end] = sol.x

                if final_status == SolveStatus.TIME_LIMIT:
                    break

                if repaired_ray:
                    ray_norm_sq = float(ray_direction @ ray_direction)
                    if ray_norm_sq <= 1e-18:
                        raise ValueError(
                            "Subproblem is unbounded with zero coupling "
                            "column; original problem is unbounded."
                        )
                    ray_step = (ray_violation + 1e-4) / ray_norm_sq
                    mu_c = _project_multipliers(
                        mu_c + ray_step * ray_direction,
                        self._mu_lb,
                        self._mu_ub,
                    )
                    _reset_detectors()
                    q_max = -np.inf
                    phase0_no_div_iters = 0
                    continue

                # Incremental surrogate subgradient and Lagrangian value.
                subgrad = q_total_c - c_rhs
                grad_norm_sq = float(subgrad @ subgrad)
                grad_norm = math.sqrt(grad_norm_sq)
                surr_val = total_orig_obj + float(mu_c @ subgrad)

                ergodic_sum += x_curr
                ergodic_count += 1

                if _is_master_feasible(subgrad, c_senses) and (
                    best_ub is None or total_orig_obj < best_ub
                ):
                    best_ub = total_orig_obj
                    best_feasible_x = x_curr.copy()

                if proposal_pool is not None:
                    proposal_pool.record_full(x_curr, self._block_var_offsets)
                    if slblr_iter % cfg.heuristic_freq == 0:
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

                # Safeguard: if surrogate L^k >= q_bar (or very close) or
                # g^k == 0, evaluate exact dual q(mu_c) to refresh x_curr.
                level_tol = (
                    1e-9 * max(1.0, abs(q_bar)) if q_bar is not None else 0.0
                )
                if (
                    q_bar is not None and q_bar <= surr_val + level_tol
                ) or grad_norm_sq <= 1e-18:
                    (
                        ev_status,
                        mu_ev,
                        exact_dual,
                        exact_orig,
                        ev_bxs,
                        ev_bobjs,
                        ev_bqs,
                        ev_mx,
                        ev_mobj,
                        ev_mq,
                        ev_x,
                    ) = self._evaluate_exact_dual(mu_c, neg_mu_full)
                    if ev_status == SolveStatus.TIME_LIMIT:
                        final_status = SolveStatus.TIME_LIMIT
                        break
                    if ev_status == SolveStatus.UNBOUNDED:
                        mu_c = mu_ev
                        _reset_detectors()
                        q_max = -np.inf
                        phase0_no_div_iters = 0
                        continue

                    assert ev_x is not None
                    last_eval_iter = slblr_iter
                    block_xs = ev_bxs
                    block_orig_objs = ev_bobjs
                    block_qs = ev_bqs
                    mov_x = ev_mx
                    mov_orig_obj = ev_mobj
                    mov_q = ev_mq
                    x_curr = ev_x
                    total_orig_obj = exact_orig
                    q_total_c = mov_q.copy()
                    for q_j in block_qs:
                        q_total_c += q_j
                    subgrad = q_total_c - c_rhs
                    grad_norm_sq = float(subgrad @ subgrad)
                    grad_norm = math.sqrt(grad_norm_sq)
                    surr_val = exact_dual

                    if _is_master_feasible(subgrad, c_senses) and (
                        best_ub is None or total_orig_obj < best_ub
                    ):
                        best_ub = total_orig_obj
                        best_feasible_x = x_curr.copy()

                    if exact_dual > best_dual + 1e-10:
                        best_dual = exact_dual
                        best_mu_c = mu_c.copy()
                        best_dual_x = x_curr.copy()
                    dual_history.append(exact_dual)
                    best_dual_history.append(best_dual)

                    if grad_norm <= cfg.grad_tol:
                        grad_norm_history.append(grad_norm)
                        surrogate_history.append(surr_val)
                        level_history.append(
                            q_bar if q_bar is not None else exact_dual
                        )
                        stepsize_history.append(0.0)
                        break

                    if q_bar is not None and q_bar <= exact_dual + level_tol:
                        # Under exact LP detection (nu == 0), a level that has
                        # been updated via Theorem 2 certifies q(mu*) < q_bar.
                        if (
                            cfg.nu == 0.0
                            and level_updates > 0
                            and q_bar >= exact_dual - 1e-9
                        ):
                            grad_norm_history.append(grad_norm)
                            surrogate_history.append(surr_val)
                            level_history.append(q_bar)
                            stepsize_history.append(0.0)
                            break
                        # Otherwise q_bar underestimated q(lambda*); expand it.
                        if best_ub is not None and best_ub > exact_dual + 1e-9:
                            q_bar = best_ub
                        else:
                            bump = max(
                                underest_scale * abs(exact_dual),
                                underest_scale * 10.0,
                            )
                            q_bar = exact_dual + bump
                            underest_scale = min(underest_scale * 2.0, 4.0)
                        _reset_detectors()
                        q_max = -np.inf

                # Stepsize: Phase-0 initial step until first divergence,
                # then Polyak surrogate level stepsize (Eq. 21).
                if q_bar is None:
                    step = phase0_step
                    level_rec = surr_val + (step * grad_norm_sq) / (
                        zeta * gamma
                    )
                else:
                    step = zeta * gamma * (q_bar - surr_val) / grad_norm_sq
                    level_rec = q_bar

                grad_norm_history.append(grad_norm)
                surrogate_history.append(surr_val)
                level_history.append(level_rec)
                stepsize_history.append(step)

                if step <= cfg.min_stepsize:
                    break

                # Projected multiplier update (Eq. 6).
                mu_prev = mu_c
                mu_next = _project_multipliers(
                    mu_prev + step * subgrad, self._mu_lb, self._mu_ub
                )
                mu_c = mu_next

                # Track window max level candidate (Eq. 19-20 / Line 7).
                q_cand = (step * grad_norm_sq) / gamma + surr_val
                if q_cand > q_max:
                    q_max = q_cand

                # Multiplier-divergence detection (Eq. 15 / Eq. 22).
                t_aux = time.perf_counter()
                detector = _active_detector()
                step_ok = detector.add_step(mu_prev, mu_next, step)
                should_check = (
                    (not step_ok)
                    or (slblr_iter % cfg.check_divergence_every == 0)
                    or (detector.window_size >= cfg.max_window_size)
                )
                diverged = False
                if should_check:
                    if (
                        not step_ok
                        or detector.window_size >= cfg.max_window_size
                    ):
                        diverged = True
                    else:
                        diverged = not detector.is_feasible()
                aux_runtime += time.perf_counter() - t_aux

                if diverged and np.isfinite(q_max):
                    q_bar = q_max
                    if best_ub is not None and best_ub > best_dual + 1e-9:
                        q_bar = min(q_bar, best_ub)
                    q_max = -np.inf
                    _reset_detectors()
                    level_updates += 1
                    phase0_no_div_iters = 0
                elif q_bar is None:
                    phase0_no_div_iters += 1
                    if phase0_no_div_iters >= phase0_warmup_iters:
                        # Only grow phase-0 stepsize if the dual is still
                        # strictly climbing without crossing the optimum;
                        # keep existing half-spaces so Theorem 2 stays intact.
                        if best_dual > phase0_prev_best_dual + 1e-9:
                            phase0_step *= 2.0
                            phase0_prev_best_dual = best_dual
                        phase0_no_div_iters = 0

                # Periodic certified exact dual evaluation q(mu_k).
                if (
                    slblr_iter % eval_dual_every == 0
                    and last_eval_iter != slblr_iter
                ):
                    (
                        ev_status,
                        mu_ev,
                        exact_dual,
                        exact_orig,
                        ev_bxs,
                        ev_bobjs,
                        ev_bqs,
                        ev_mx,
                        ev_mobj,
                        ev_mq,
                        ev_x,
                    ) = self._evaluate_exact_dual(mu_c, neg_mu_full)
                    if ev_status == SolveStatus.TIME_LIMIT:
                        final_status = SolveStatus.TIME_LIMIT
                        break
                    if ev_status == SolveStatus.UNBOUNDED:
                        mu_c = mu_ev
                        _reset_detectors()
                        q_max = -np.inf
                        continue

                    assert ev_x is not None
                    last_eval_iter = slblr_iter
                    block_xs = ev_bxs
                    block_orig_objs = ev_bobjs
                    block_qs = ev_bqs
                    mov_x = ev_mx
                    mov_orig_obj = ev_mobj
                    mov_q = ev_mq
                    x_curr = ev_x
                    total_orig_obj = exact_orig
                    q_total_c = mov_q.copy()
                    for q_j in block_qs:
                        q_total_c += q_j
                    exact_subgrad = q_total_c - c_rhs
                    exact_grad_norm = float(np.linalg.norm(exact_subgrad))

                    if _is_master_feasible(exact_subgrad, c_senses) and (
                        best_ub is None or total_orig_obj < best_ub
                    ):
                        best_ub = total_orig_obj
                        best_feasible_x = x_curr.copy()

                    if exact_dual > best_dual + 1e-10:
                        best_dual = exact_dual
                        best_mu_c = mu_c.copy()
                        best_dual_x = x_curr.copy()
                    dual_history.append(exact_dual)
                    best_dual_history.append(best_dual)

                    if cfg.verbose:
                        ub_str = (
                            f"{best_ub:.6f}" if best_ub is not None else "n/a"
                        )
                        qbar_str = (
                            f"{q_bar:.6f}"
                            if q_bar is not None
                            else f"p0(s={phase0_step:.3g})"
                        )
                        print(
                            f"SLBLR Iter {slblr_iter:4d}: "
                            f"q(mu)={exact_dual:.6f}, "
                            f"BestLB={best_dual:.6f}, "
                            f"q_bar={qbar_str}, UB={ub_str}, "
                            f"||g||={exact_grad_norm:.4e}, "
                            f"updates={level_updates}"
                        )

                    if exact_grad_norm <= cfg.grad_tol:
                        break
                    if best_ub is not None and np.isfinite(best_ub):
                        denom = max(abs(best_ub), abs(best_dual), 1e-10)
                        rel_gap = max(0.0, best_ub - best_dual) / denom * 100.0
                        if rel_gap <= cfg.gap_tol:
                            break

            # Ensure a final exact dual evaluation at the last iterate.
            if (
                final_status == SolveStatus.OPTIMAL
                and final_iter > 0
                and last_eval_iter != final_iter
            ):
                (
                    ev_status,
                    _,
                    exact_dual,
                    exact_orig,
                    _,
                    _,
                    ev_bqs,
                    _,
                    _,
                    ev_mq,
                    ev_x,
                ) = self._evaluate_exact_dual(mu_c, neg_mu_full)
                if ev_status == SolveStatus.OPTIMAL and ev_x is not None:
                    q_fin = ev_mq.copy()
                    for q_j in ev_bqs:
                        q_fin += q_j
                    fin_subgrad = q_fin - c_rhs
                    if _is_master_feasible(fin_subgrad, c_senses) and (
                        best_ub is None or exact_orig < best_ub
                    ):
                        best_ub = exact_orig
                        best_feasible_x = ev_x.copy()
                    if exact_dual > best_dual + 1e-10:
                        best_dual = exact_dual
                        best_mu_c = mu_c.copy()
                        best_dual_x = ev_x.copy()
                    dual_history.append(exact_dual)
                    best_dual_history.append(best_dual)
        finally:
            lp_detector.close()
            if ball_detector is not None:
                ball_detector.close()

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

        return SLBLRResult(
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
            surrogate_values=surrogate_history,
            level_values=level_history,
            stepsizes=stepsize_history,
            level_updates=level_updates,
            subproblem_runtime=subp_time,
            aux_runtime=aux_runtime,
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

    def __enter__(self) -> SurrogateLagrangianRelaxation:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
