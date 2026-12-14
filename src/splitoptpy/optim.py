"""Vectorized solver backends (HiGHS and Gurobi) for LP and MILP models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
import time
from typing import Any, Literal

import highspy as hp
import numpy as np
import pandas as pd
import scipy.sparse as sp

from splitoptpy.config import SolverConfig
from splitoptpy.problem_class import (
    LinearProgram,
    normalize_senses,
    normalize_vtypes,
)


class SolveStatus(StrEnum):
    """Canonical optimization termination status across solver backends."""

    OPTIMAL = "optimal"
    INFEASIBLE = "infeasible"
    UNBOUNDED = "unbounded"
    TIME_LIMIT = "time_limit"
    OTHER = "other"


@dataclass(slots=True)
class Solution:
    """Result returned by a single LP/MILP/QP solve.

    Attributes:
        status: Canonical termination status.
        x: Primal optimal vector (when ``OPTIMAL``), best incumbent (when
            available on ``TIME_LIMIT``), or extreme ray (when ``UNBOUNDED``),
            or ``None`` otherwise.
        objval: Primal objective value (including ``obj_offset``) when
            available, or ``None`` otherwise. For a minimization MILP solved
            with ``mipgap > 0``, ``objval`` is an upper bound on the true
            minimum.
        dual_bound: Certified lower bound on the minimization objective
            (including ``obj_offset``), or ``None`` if unavailable. Equals
            ``objval`` for optimal LPs/QPs and equals the solver's global MIP
            dual bound (``mip_dual_bound`` / ``ObjBound``) for MILPs.
        is_ray: True when ``x`` represents an unbounded primal ray.
        runtime: Wall-clock solve duration in seconds.
        itercount: Solver simplex/barrier iteration count.
    """

    status: SolveStatus
    x: np.ndarray | None
    objval: float | None
    dual_bound: float | None = None
    is_ray: bool = False
    runtime: float = 0.0
    itercount: int = 0


@dataclass(slots=True)
class Proposal:
    """Subproblem extreme point or ray tagged with block and iteration IDs.

    Attributes:
        x: Subproblem primal solution or extreme ray vector.
        objval: Subproblem objective value (``None`` for an extreme ray).
        is_ray: True if ``x`` is an extreme ray.
        dw_iter: Dantzig-Wolfe iteration at which this proposal was generated.
        block_id: Zero-based subproblem block index.
    """

    x: np.ndarray
    objval: float | None
    is_ray: bool
    dw_iter: int
    block_id: int

    @classmethod
    def from_solution(
        cls,
        solution: Solution,
        dw_iter: int,
        block_id: int,
    ) -> Proposal:
        """Creates a Proposal from a subproblem Solution.

        Args:
            solution: Optimal or unbounded Solution from a subproblem solve.
            dw_iter: Current Dantzig-Wolfe iteration index.
            block_id: Subproblem block index.

        Returns:
            A Proposal instance.

        Raises:
            ValueError: If ``solution.x`` is None.
        """
        if solution.x is None:
            raise ValueError(
                f"Cannot build Proposal for block {block_id} at iter "
                f"{dw_iter}: solution status is {solution.status.value}."
            )
        return cls(
            x=solution.x,
            objval=solution.objval,
            is_ray=solution.is_ray,
            dw_iter=dw_iter,
            block_id=block_id,
        )


def _senses_rhs_to_row_bounds(
    senses: np.ndarray,
    rhs: np.ndarray,
    inf_val: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Converts canonical sense codes and RHS values to (row_lower, row_upper).

    Args:
        senses: 1D array of canonical sense codes ('L', 'G', 'E').
        rhs: 1D float64 array of right-hand side values.
        inf_val: Solver infinity sentinel.

    Returns:
        Tuple ``(row_lower, row_upper)`` of float64 arrays.
    """
    m = len(rhs)
    row_lower = np.full(m, -inf_val, dtype=np.float64)
    row_upper = np.full(m, inf_val, dtype=np.float64)

    is_le = senses == "L"
    is_ge = senses == "G"
    is_eq = senses == "E"

    row_upper[is_le] = rhs[is_le]
    row_lower[is_ge] = rhs[is_ge]
    row_lower[is_eq] = rhs[is_eq]
    row_upper[is_eq] = rhs[is_eq]
    return row_lower, row_upper


class SolverBackend(ABC):
    """Abstract base class for vectorized LP/MILP solver backends."""

    def __init__(self, config: SolverConfig | None = None) -> None:
        """Initializes shared solver state and configuration."""
        self.config: SolverConfig = (
            config if config is not None else SolverConfig()
        )
        self.status: SolveStatus = SolveStatus.OTHER
        self.objval: float | None = None
        self.runtime: float = 0.0
        self.itercount: int = 0
        self._obj_offset: float = 0.0
        self._var_names: list[str] = []
        self._farkas_duals: np.ndarray | None = None

    @property
    def num_vars(self) -> int:
        """Current number of decision variables in the model."""
        return len(self._var_names)

    @property
    @abstractmethod
    def num_constrs(self) -> int:
        """Current number of linear constraints in the model."""

    @property
    def var_names(self) -> tuple[str, ...]:
        """Current variable names in column order."""
        return tuple(self._var_names)

    @abstractmethod
    def optimize(self) -> Solution:
        """Solves the current optimization model and returns a Solution."""

    @abstractmethod
    def get_duals(self) -> np.ndarray:
        """Returns optimal duals or canonical Farkas ray.

        For infeasible models, returns a Farkas dual ray ``f`` satisfying
        ``f^T A >= 0`` and ``f^T b < 0``.

        Returns:
            1D float64 array of length ``num_constrs``.

        Raises:
            RuntimeError: If neither optimal duals nor a Farkas ray exist.
        """

    @abstractmethod
    def get_primal(self) -> np.ndarray:
        """Returns the current primal variable values as a 1D float64 array."""

    @abstractmethod
    def get_reduced_costs(self) -> np.ndarray:
        """Returns LP reduced costs for all variables from the latest solve.

        Returns:
            1D float64 array of length ``num_vars``.

        Raises:
            RuntimeError: If reduced costs are unavailable (e.g., non-optimal
                or integer model).
        """

    @abstractmethod
    def delete_columns(self, col_indices: np.ndarray) -> None:
        """Deletes selected columns from the model in batch.

        Remaining columns shift left in order so indices stay contiguous
        ``0 .. num_vars - 1``.

        Args:
            col_indices: 1D int32 array of zero-based column indices to remove.
        """

    def get_primal_df(self) -> pd.DataFrame:
        """Returns primal variable names and values as a DataFrame."""
        return pd.DataFrame(
            {"variable": self._var_names, "value": self.get_primal()}
        )

    @abstractmethod
    def set_objective(self, coeffs: np.ndarray) -> None:
        """Replaces all linear objective coefficients in a single batch call.

        Args:
            coeffs: 1D float64 array of length ``num_vars``.
        """

    @abstractmethod
    def set_hessian(self, hessian: sp.csc_matrix) -> None:
        """Sets the symmetric positive semidefinite Hessian ``H`` of a QP.

        Sets the quadratic objective term ``0.5 * x^T H x`` while preserving
        linear objective coefficients.

        Args:
            hessian: Symmetric PSD sparse matrix of shape ``(n, n)``.
        """

    @abstractmethod
    def add_column(
        self,
        obj: float,
        row_indices: np.ndarray,
        row_values: np.ndarray,
        lb: float = 0.0,
        ub: float = np.inf,
        vtype: str = "C",
        name: str = "",
    ) -> int:
        """Appends a single sparse column to the model.

        Args:
            obj: Objective coefficient for the new variable.
            row_indices: 1D int32 array of constraint row indices with nonzeros.
            row_values: 1D float64 array of matching nonzero coefficients.
            lb: Variable lower bound.
            ub: Variable upper bound.
            vtype: Canonical variable type ('C', 'B', or 'I').
            name: Optional variable name.

        Returns:
            Zero-based column index of the newly added variable.
        """

    @abstractmethod
    def set_var_types(
        self,
        col_indices: np.ndarray,
        vtypes: Sequence[str],
    ) -> None:
        """Updates variable integrality types in batch.

        Args:
            col_indices: 1D int32 array of column indices to update.
            vtypes: Sequence of canonical variable types ('C', 'B', 'I').
        """

    @abstractmethod
    def add_row(
        self,
        col_indices: np.ndarray,
        col_values: np.ndarray,
        lb: float = -np.inf,
        ub: float = np.inf,
        name: str = "",
    ) -> int:
        """Appends a single sparse linear constraint ``lb <= a^T x <= ub``.

        Args:
            col_indices: 1D int32 array of variable indices with nonzeros.
            col_values: 1D float64 array of matching nonzero coefficients.
            lb: Row lower bound (``-np.inf`` for ``<=`` constraints).
            ub: Row upper bound (``+np.inf`` for ``>=`` constraints).
            name: Optional constraint name.

        Returns:
            Zero-based row index of the newly added constraint.
        """

    @abstractmethod
    def set_var_bounds(
        self,
        col_indices: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
    ) -> None:
        """Updates lower and upper bounds for selected variables in batch.

        Args:
            col_indices: 1D int32 array of column indices to update.
            lb: 1D float64 array of new lower bounds.
            ub: 1D float64 array of new upper bounds.
        """

    def set_lp_method(
        self,
        method: Literal["auto", "simplex", "barrier"] = "auto",
        crossover: bool = True,
    ) -> None:
        """Selects the LP solve algorithm (simplex vs. interior-point).

        Args:
            method: One of ``"auto"``, ``"simplex"``, or ``"barrier"``.
            crossover: Whether barrier/IPM runs crossover to a basic solution.
        """
        raise NotImplementedError

    @abstractmethod
    def fix_vars(
        self,
        col_indices: np.ndarray,
        values: np.ndarray,
    ) -> None:
        """Fixes selected variables by setting both lower and upper bounds.

        Args:
            col_indices: 1D int32 array of column indices to fix.
            values: 1D float64 array of fixed values.
        """

    @abstractmethod
    def relax(self) -> None:
        """Relaxes all integer/binary variables to continuous in-place."""

    @abstractmethod
    def close(self) -> None:
        """Releases native solver memory."""

    def __enter__(self) -> SolverBackend:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class HighsBackend(SolverBackend):
    """HiGHS LP/MILP backend using vectorized highspy C++ bindings."""

    def __init__(
        self,
        highs: hp.Highs,
        num_constrs: int,
        var_names: Sequence[str],
        config: SolverConfig | None = None,
        obj_offset: float = 0.0,
        var_is_int: Sequence[bool] | None = None,
    ) -> None:
        """Initializes the HiGHS backend wrapper around a loaded model."""
        super().__init__(config=config)
        self._highs = highs
        self._num_constrs = int(num_constrs)
        self._var_names = list(var_names)
        self._obj_offset = float(obj_offset)
        self._has_solved = False
        self._col_indices = np.arange(len(self._var_names), dtype=np.int32)
        # Track per-variable integrality explicitly because HiGHS reports
        # info.mip_dual_bound == 0.0 on pure LPs/QPs rather than the LP objval.
        if var_is_int is None:
            self._var_is_int: list[bool] = [False] * len(self._var_names)
        else:
            self._var_is_int = [bool(flag) for flag in var_is_int]
        self._apply_config()

    @property
    def _has_integers(self) -> bool:
        """True when at least one column currently has integer integrality."""
        return any(self._var_is_int)

    def _apply_config(self) -> None:
        """Applies SolverConfig options to the underlying Highs instance."""
        self._highs.setOptionValue("output_flag", bool(self.config.verbose))
        self._highs.setOptionValue("mip_rel_gap", float(self.config.mipgap))
        if self.config.timelimit is not None:
            self._highs.setOptionValue(
                "time_limit", float(self.config.timelimit)
            )
        if self.config.threads is not None:
            target_threads = int(self.config.threads)
            cur_threads = hp.Highs.getThreadSchedulerNumThreads()
            if cur_threads not in (0, target_threads):
                hp.Highs.resetGlobalScheduler(True)
            self._highs.setOptionValue("threads", target_threads)

    @classmethod
    def from_parts(
        cls,
        c: np.ndarray,
        A: sp.csc_matrix,
        rhs: np.ndarray,
        senses: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
        vtypes: np.ndarray,
        var_names: Sequence[str],
        constr_names: Sequence[str],
        config: SolverConfig | None = None,
        relax: bool = False,
        obj_offset: float = 0.0,
        name: str = "model",
    ) -> HighsBackend:
        """Builds a HighsBackend directly from sparse CSC arrays.

        Args:
            c: 1D objective vector, shape ``(n,)``.
            A: Sparse CSC matrix, shape ``(m, n)``.
            rhs: 1D RHS vector, shape ``(m,)``.
            senses: 1D canonical sense codes, shape ``(m,)``.
            lb: 1D lower bounds, shape ``(n,)``.
            ub: 1D upper bounds, shape ``(n,)``.
            vtypes: 1D canonical variable types, shape ``(n,)``.
            var_names: Sequence of ``n`` variable names.
            constr_names: Sequence of ``m`` constraint names.
            config: Optional ``SolverConfig``.
            relax: If True, relax all integer/binary variables to continuous.
            obj_offset: Constant objective offset.
            name: Model name.

        Returns:
            Initialized ``HighsBackend``.
        """
        a_csc = sp.csc_matrix(A, dtype=np.float64)
        a_csc.sort_indices()
        m, n = a_csc.shape

        senses_norm = normalize_senses(senses)
        vtypes_norm = normalize_vtypes(vtypes)
        row_lower, row_upper = _senses_rhs_to_row_bounds(
            senses_norm, np.asarray(rhs, dtype=np.float64), hp.kHighsInf
        )

        col_lb = np.asarray(lb, dtype=np.float64).copy()
        col_ub = np.asarray(ub, dtype=np.float64).copy()
        if not relax:
            is_bin = vtypes_norm == "B"
            col_lb[is_bin] = np.maximum(col_lb[is_bin], 0.0)
            col_ub[is_bin] = np.minimum(col_ub[is_bin], 1.0)

        col_lb = np.where(np.isfinite(col_lb), col_lb, -hp.kHighsInf)
        col_ub = np.where(np.isfinite(col_ub), col_ub, hp.kHighsInf)

        highs = hp.Highs()
        highs.setOptionValue("output_flag", False)

        hlp = hp.HighsLp()
        hlp.model_name_ = name
        hlp.num_col_ = n
        hlp.num_row_ = m
        hlp.sense_ = hp.ObjSense.kMinimize
        hlp.offset_ = 0.0
        hlp.col_cost_ = np.asarray(c, dtype=np.float64)
        hlp.col_lower_ = col_lb
        hlp.col_upper_ = col_ub
        hlp.row_lower_ = row_lower
        hlp.row_upper_ = row_upper
        hlp.a_matrix_.format_ = hp.MatrixFormat.kColwise
        hlp.a_matrix_.start_ = a_csc.indptr.astype(np.int32)
        hlp.a_matrix_.index_ = a_csc.indices.astype(np.int32)
        hlp.a_matrix_.value_ = a_csc.data
        if n > 0:
            hlp.col_names_ = list(var_names)
        if m > 0:
            hlp.row_names_ = list(constr_names)

        var_is_int = (
            [False] * n
            if relax or n == 0
            else [vt != "C" for vt in vtypes_norm]
        )
        if any(var_is_int):
            hlp.integrality_ = [
                hp.HighsVarType.kInteger
                if is_int
                else hp.HighsVarType.kContinuous
                for is_int in var_is_int
            ]

        status = highs.passModel(hlp)
        if status == hp.HighsStatus.kError:
            highs.clearModel()
            raise RuntimeError(f"HiGHS failed to load model {name!r}.")

        return cls(
            highs=highs,
            num_constrs=m,
            var_names=var_names,
            config=config,
            obj_offset=obj_offset,
            var_is_int=var_is_int,
        )

    @classmethod
    def from_linear_program(
        cls,
        lp: LinearProgram,
        config: SolverConfig | None = None,
        relax: bool = False,
    ) -> HighsBackend:
        """Builds a HighsBackend from a sparse LinearProgram."""
        return cls.from_parts(
            c=lp.c,
            A=lp.A,
            rhs=lp.rhs,
            senses=lp.senses,
            lb=lp.lb,
            ub=lp.ub,
            vtypes=lp.vtypes,
            var_names=lp.var_names,
            constr_names=lp.constr_names,
            config=config,
            relax=relax,
            obj_offset=lp.obj_offset,
            name=lp.name,
        )

    @property
    def num_constrs(self) -> int:
        """Current number of linear constraints."""
        return self._num_constrs

    def _run_without_presolve(self) -> hp.HighsModelStatus:
        """Re-solves with presolve disabled to obtain exact status and rays."""
        self._highs.setOptionValue("presolve", "off")
        try:
            self._highs.clearSolver()
            self._highs.run()
            return self._highs.getModelStatus()
        finally:
            self._highs.setOptionValue("presolve", "on")

    def optimize(self) -> Solution:
        """Solves the model and returns a canonical Solution."""
        if self._has_solved and not self.config.warmstart:
            self._highs.clearSolver()

        # HiGHS LP checks time_limit against cumulative getRunTime() across
        # repeated run() calls, whereas HiGHS MIP measures time_limit from 0
        # for each MIP solve. Adjust accordingly so config.timelimit acts as
        # a per-solve limit matching GurobiBackend.
        if self.config.timelimit is not None:
            tl = float(self.config.timelimit)
            if not self._has_integers:
                tl += float(self._highs.getRunTime())
            self._highs.setOptionValue("time_limit", tl)

        t0 = time.perf_counter()
        self._highs.run()
        model_status = self._highs.getModelStatus()

        # Recover from occasional warm-start basis glitches with a cold start.
        if model_status in (
            hp.HighsModelStatus.kUnknown,
            hp.HighsModelStatus.kSolveError,
        ):
            self._highs.clearSolver()
            self._highs.run()
            model_status = self._highs.getModelStatus()

        # Resolve ambiguous presolve status or missing rays by re-running
        # simplex directly without presolve.
        if model_status == hp.HighsModelStatus.kUnboundedOrInfeasible:
            model_status = self._run_without_presolve()

        self._farkas_duals = None

        if model_status == hp.HighsModelStatus.kOptimal:
            elapsed = time.perf_counter() - t0
            self._has_solved = True
            sol = self._highs.getSolution()
            info = self._highs.getInfo()
            x = np.asarray(sol.col_value, dtype=np.float64).copy()
            objval = float(info.objective_function_value) + self._obj_offset
            # For MILPs solved with mipgap > 0, objval is only the incumbent
            # upper bound; extract the solver's certified MIP dual lower bound.
            # Clamp to <= objval to absorb tiny floating-point overshoots.
            if self._has_integers:
                raw_db = float(info.mip_dual_bound)
                if np.isfinite(raw_db) and abs(raw_db) < hp.kHighsInf * 0.5:
                    dual_bound = min(raw_db + self._obj_offset, objval)
                else:
                    dual_bound = objval
            else:
                dual_bound = objval
            iters = max(
                int(info.simplex_iteration_count),
                int(getattr(info, "qp_iteration_count", 0)),
            )

            self.status = SolveStatus.OPTIMAL
            self.objval = objval
            self.runtime = elapsed
            self.itercount = iters
            return Solution(
                status=SolveStatus.OPTIMAL,
                x=x,
                objval=objval,
                dual_bound=dual_bound,
                is_ray=False,
                runtime=elapsed,
                itercount=iters,
            )

        if model_status == hp.HighsModelStatus.kInfeasible:
            _, has_ray, ray = self._highs.getDualRay()
            if not has_ray:
                model_status = self._run_without_presolve()
                _, has_ray, ray = self._highs.getDualRay()

            elapsed = time.perf_counter() - t0
            self._has_solved = True
            info = self._highs.getInfo()
            iters = max(
                int(info.simplex_iteration_count),
                int(getattr(info, "qp_iteration_count", 0)),
            )

            self.status = SolveStatus.INFEASIBLE
            self.objval = None
            self.runtime = elapsed
            self.itercount = iters
            if has_ray:
                # Negate HiGHS dual ray (y^T A <= 0, y^T b > 0) into canonical
                # Farkas form (f^T A >= 0, f^T b < 0) matching Gurobi.
                self._farkas_duals = -np.asarray(ray, dtype=np.float64).copy()

            return Solution(
                status=SolveStatus.INFEASIBLE,
                x=None,
                objval=None,
                is_ray=False,
                runtime=elapsed,
                itercount=iters,
            )

        if model_status == hp.HighsModelStatus.kUnbounded:
            _, has_ray, ray = self._highs.getPrimalRay()
            if not has_ray:
                model_status = self._run_without_presolve()
                _, has_ray, ray = self._highs.getPrimalRay()

            elapsed = time.perf_counter() - t0
            self._has_solved = True
            info = self._highs.getInfo()
            iters = max(
                int(info.simplex_iteration_count),
                int(getattr(info, "qp_iteration_count", 0)),
            )

            if not has_ray:
                raise RuntimeError(
                    "HiGHS reported UNBOUNDED but did not return a primal ray."
                )

            self.status = SolveStatus.UNBOUNDED
            self.objval = None
            self.runtime = elapsed
            self.itercount = iters
            return Solution(
                status=SolveStatus.UNBOUNDED,
                x=np.asarray(ray, dtype=np.float64).copy(),
                objval=None,
                is_ray=True,
                runtime=elapsed,
                itercount=iters,
            )

        elapsed = time.perf_counter() - t0
        self._has_solved = True
        info = self._highs.getInfo()
        iters = int(info.simplex_iteration_count)
        self.runtime = elapsed
        self.itercount = iters
        self.objval = None

        if model_status == hp.HighsModelStatus.kTimeLimit:
            self.status = SolveStatus.TIME_LIMIT
            # Preserve any feasible primal incumbent and valid MIP dual bound
            # discovered before hitting the time limit so callers can still
            # certify lower bounds or extract columns from partial MIP solves.
            x_tl: np.ndarray | None = None
            obj_tl: float | None = None
            db_tl: float | None = None
            has_primal = (
                info.primal_solution_status
                == hp.SolutionStatus.kSolutionStatusFeasible
            )
            if has_primal:
                sol = self._highs.getSolution()
                x_tl = np.asarray(sol.col_value, dtype=np.float64).copy()
                obj_tl = float(info.objective_function_value) + self._obj_offset
                self.objval = obj_tl
            if self._has_integers:
                raw_db = float(info.mip_dual_bound)
                if np.isfinite(raw_db) and abs(raw_db) < hp.kHighsInf * 0.5:
                    db_tl = raw_db + self._obj_offset
                    if obj_tl is not None:
                        db_tl = min(db_tl, obj_tl)
            return Solution(
                status=SolveStatus.TIME_LIMIT,
                x=x_tl,
                objval=obj_tl,
                dual_bound=db_tl,
                is_ray=False,
                runtime=elapsed,
                itercount=iters,
            )

        self.status = SolveStatus.OTHER
        raise RuntimeError(
            f"HiGHS terminated with unexpected status: "
            f"{self._highs.modelStatusToString(model_status)}"
        )

    def get_duals(self) -> np.ndarray:
        """Returns optimal duals or canonical Farkas dual ray."""
        if self.status == SolveStatus.OPTIMAL:
            return np.asarray(
                self._highs.getSolution().row_dual, dtype=np.float64
            ).copy()
        if (
            self.status == SolveStatus.INFEASIBLE
            and self._farkas_duals is not None
        ):
            return self._farkas_duals.copy()
        raise RuntimeError(
            f"Dual values unavailable for solver status {self.status.value!r}."
        )

    def get_primal(self) -> np.ndarray:
        """Returns primal variable values from the latest solve."""
        return np.asarray(
            self._highs.getSolution().col_value, dtype=np.float64
        ).copy()

    def get_reduced_costs(self) -> np.ndarray:
        """Returns LP reduced costs from the latest optimal HiGHS solve."""
        if self.status != SolveStatus.OPTIMAL:
            raise RuntimeError(
                "Reduced costs unavailable for solver status "
                f"{self.status.value!r}."
            )
        return np.asarray(
            self._highs.getSolution().col_dual, dtype=np.float64
        ).copy()

    def delete_columns(self, col_indices: np.ndarray) -> None:
        """Deletes selected columns from the HiGHS model in one batch call."""
        idx = np.unique(np.asarray(col_indices, dtype=np.int32).reshape(-1))
        if idx.size == 0:
            return
        if int(idx[0]) < 0 or int(idx[-1]) >= self.num_vars:
            raise IndexError(
                f"Column index out of bounds for num_vars={self.num_vars}."
            )
        status = self._highs.deleteCols(int(idx.size), idx)
        if status == hp.HighsStatus.kError:
            raise RuntimeError("HiGHS failed to delete columns.")
        drop_set = set(int(i) for i in idx)
        self._var_names = [
            name for i, name in enumerate(self._var_names) if i not in drop_set
        ]
        self._var_is_int = [
            flag for i, flag in enumerate(self._var_is_int) if i not in drop_set
        ]
        self._col_indices = np.arange(len(self._var_names), dtype=np.int32)

    def set_objective(self, coeffs: np.ndarray) -> None:
        """Replaces all linear objective coefficients in one C++ call."""
        arr = np.asarray(coeffs, dtype=np.float64).reshape(-1)
        n = self.num_vars
        if arr.shape != (n,):
            raise ValueError(
                f"Objective coefficient length {len(arr)} != num_vars {n}."
            )
        if n > 0:
            if self._col_indices.size != n:
                self._col_indices = np.arange(n, dtype=np.int32)
            status = self._highs.changeColsCost(n, self._col_indices, arr)
            if status == hp.HighsStatus.kError:
                raise RuntimeError("HiGHS failed to update objective costs.")

    def set_hessian(self, hessian: sp.csc_matrix) -> None:
        """Sets the symmetric PSD quadratic Hessian ``0.5 * x^T H x``."""
        n = self.num_vars
        if hessian.shape != (n, n):
            raise ValueError(
                f"Hessian shape {hessian.shape} does not match ({n}, {n})."
            )
        tril = sp.tril(sp.csc_matrix(hessian, dtype=np.float64), format="csc")
        tril.eliminate_zeros()
        tril.sort_indices()

        hess = hp.HighsHessian()
        hess.dim_ = n
        hess.format_ = hp.HessianFormat.kTriangular
        hess.start_ = tril.indptr.astype(np.int32)
        hess.index_ = tril.indices.astype(np.int32)
        hess.value_ = tril.data
        status = self._highs.passHessian(hess)
        if status == hp.HighsStatus.kError:
            raise RuntimeError("HiGHS failed to set quadratic Hessian.")

    def add_column(
        self,
        obj: float,
        row_indices: np.ndarray,
        row_values: np.ndarray,
        lb: float = 0.0,
        ub: float = np.inf,
        vtype: str = "C",
        name: str = "",
    ) -> int:
        """Appends a sparse column to the HiGHS model."""
        idx = np.asarray(row_indices, dtype=np.int32).reshape(-1)
        vals = np.asarray(row_values, dtype=np.float64).reshape(-1)
        if idx.shape != vals.shape:
            raise ValueError("row_indices and row_values must match in length.")

        vt = normalize_vtypes([vtype])[0]
        if vt == "B":
            lb = max(lb, 0.0)
            ub = min(ub, 1.0)
        lo = float(lb) if np.isfinite(lb) else -hp.kHighsInf
        hi = float(ub) if np.isfinite(ub) else hp.kHighsInf

        col_idx = self.num_vars
        status = self._highs.addCol(
            float(obj), lo, hi, int(idx.size), idx, vals
        )
        if status == hp.HighsStatus.kError:
            raise RuntimeError(f"HiGHS failed to add column {name!r}.")

        is_int = vt in ("B", "I")
        if is_int:
            self._highs.changeColIntegrality(col_idx, hp.HighsVarType.kInteger)

        col_name = name if name else f"var_{col_idx}"
        self._var_names.append(col_name)
        self._var_is_int.append(is_int)
        return col_idx

    def set_var_types(
        self,
        col_indices: np.ndarray,
        vtypes: Sequence[str],
    ) -> None:
        """Updates variable integrality types in batch."""
        idx = np.asarray(col_indices, dtype=np.int32).reshape(-1)
        if idx.size == 0:
            return
        vtypes_norm = normalize_vtypes(vtypes)
        if vtypes_norm.shape != idx.shape:
            raise ValueError("col_indices and vtypes must have equal length.")

        highs_types = [
            hp.HighsVarType.kContinuous
            if vt == "C"
            else hp.HighsVarType.kInteger
            for vt in vtypes_norm
        ]
        status = self._highs.changeColsIntegrality(
            int(idx.size), idx, highs_types
        )
        if status == hp.HighsStatus.kError:
            raise RuntimeError("HiGHS failed to update variable types.")

        for col_i, vt in zip(idx, vtypes_norm, strict=True):
            self._var_is_int[int(col_i)] = vt != "C"

        bin_mask = vtypes_norm == "B"
        if np.any(bin_mask):
            bin_idx = idx[bin_mask]
            self._highs.changeColsBounds(
                int(bin_idx.size),
                bin_idx,
                np.zeros(bin_idx.size, dtype=np.float64),
                np.ones(bin_idx.size, dtype=np.float64),
            )

    def add_row(
        self,
        col_indices: np.ndarray,
        col_values: np.ndarray,
        lb: float = -np.inf,
        ub: float = np.inf,
        name: str = "",
    ) -> int:
        """Appends a sparse linear constraint row to the HiGHS model."""
        idx = np.asarray(col_indices, dtype=np.int32).reshape(-1)
        vals = np.asarray(col_values, dtype=np.float64).reshape(-1)
        if idx.shape != vals.shape:
            raise ValueError("col_indices and col_values must match in length.")
        lo = float(lb) if np.isfinite(lb) else -hp.kHighsInf
        hi = float(ub) if np.isfinite(ub) else hp.kHighsInf

        row_idx = self._num_constrs
        status = self._highs.addRow(lo, hi, int(idx.size), idx, vals)
        if status == hp.HighsStatus.kError:
            raise RuntimeError(f"HiGHS failed to add row {name!r}.")
        self._num_constrs += 1
        return row_idx

    def set_var_bounds(
        self,
        col_indices: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
    ) -> None:
        """Updates variable lower and upper bounds in one HiGHS C++ call."""
        idx = np.asarray(col_indices, dtype=np.int32).reshape(-1)
        lo_arr = np.asarray(lb, dtype=np.float64).reshape(-1)
        hi_arr = np.asarray(ub, dtype=np.float64).reshape(-1)
        if idx.shape != lo_arr.shape or idx.shape != hi_arr.shape:
            raise ValueError("col_indices, lb, and ub must have equal length.")
        if idx.size == 0:
            return
        lo_clean = np.where(np.isfinite(lo_arr), lo_arr, -hp.kHighsInf)
        hi_clean = np.where(np.isfinite(hi_arr), hi_arr, hp.kHighsInf)
        status = self._highs.changeColsBounds(
            int(idx.size), idx, lo_clean, hi_clean
        )
        if status == hp.HighsStatus.kError:
            raise RuntimeError("HiGHS failed to update variable bounds.")

    def set_lp_method(
        self,
        method: Literal["auto", "simplex", "barrier"] = "auto",
        crossover: bool = True,
    ) -> None:
        """Configures HiGHS LP solver algorithm and barrier crossover."""
        solver_map = {
            "auto": "choose",
            "simplex": "simplex",
            "barrier": "ipm",
        }
        if method not in solver_map:
            raise ValueError(
                f"Unsupported LP method {method!r}. "
                "Expected 'auto', 'simplex', or 'barrier'."
            )
        self._highs.setOptionValue("solver", solver_map[method])
        self._highs.setOptionValue(
            "run_crossover", "on" if crossover else "off"
        )

    def fix_vars(
        self,
        col_indices: np.ndarray,
        values: np.ndarray,
    ) -> None:
        """Fixes selected variables to specified values in batch."""
        idx = np.asarray(col_indices, dtype=np.int32).reshape(-1)
        vals = np.asarray(values, dtype=np.float64).reshape(-1)
        if idx.shape != vals.shape:
            raise ValueError("col_indices and values must have equal length.")
        if idx.size == 0:
            return
        status = self._highs.changeColsBounds(int(idx.size), idx, vals, vals)
        if status == hp.HighsStatus.kError:
            raise RuntimeError("HiGHS failed to fix variable bounds.")

    def relax(self) -> None:
        """Relaxes all integer/binary variables to continuous in-place."""
        n = self.num_vars
        if n == 0:
            return
        all_idx = np.arange(n, dtype=np.int32)
        self._highs.changeColsIntegrality(
            n, all_idx, [hp.HighsVarType.kContinuous] * n
        )
        self._var_is_int = [False] * n

    def close(self) -> None:
        """Releases native HiGHS model memory."""
        self._highs.clearModel()


class GurobiBackend(SolverBackend):
    """Gurobi LP/MILP backend with cached handles and batch C-API calls.

    Requires ``gurobipy`` (install via ``uv sync --extra gurobi``).
    """

    def __init__(
        self,
        env: Any,
        model: Any,
        var_names: Sequence[str],
        config: SolverConfig | None = None,
        obj_offset: float = 0.0,
    ) -> None:
        """Initializes the Gurobi backend wrapper with cached API handles."""
        super().__init__(config=config)
        self._env = env
        self._model = model
        self._var_names = list(var_names)
        self._obj_offset = float(obj_offset)
        self._vars: list[Any] = list(self._model.getVars())
        self._constrs: list[Any] = list(self._model.getConstrs())
        self._apply_config()

    def _apply_config(self) -> None:
        """Applies SolverConfig parameters to the Gurobi model."""
        self._model.setParam("OutputFlag", int(self.config.verbose))
        self._model.setParam("LPWarmStart", int(self.config.warmstart))
        self._model.setParam("MIPGap", float(self.config.mipgap))
        self._model.setParam("InfUnbdInfo", 1)
        if self.config.timelimit is not None:
            self._model.setParam("TimeLimit", float(self.config.timelimit))
        if self.config.threads is not None:
            self._model.setParam("Threads", int(self.config.threads))

    @staticmethod
    def _import_gurobipy() -> Any:
        try:
            import gurobipy as gp
        except ImportError as exc:
            raise ImportError(
                "gurobipy is required for backend='gurobi'. "
                "Install it with `uv sync --extra gurobi` or use "
                "backend='highs'."
            ) from exc
        return gp

    @classmethod
    def from_parts(
        cls,
        c: np.ndarray,
        A: sp.csc_matrix,
        rhs: np.ndarray,
        senses: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
        vtypes: np.ndarray,
        var_names: Sequence[str],
        constr_names: Sequence[str],
        config: SolverConfig | None = None,
        relax: bool = False,
        obj_offset: float = 0.0,
        name: str = "model",
    ) -> GurobiBackend:
        """Builds a GurobiBackend directly from sparse CSC arrays."""
        gp = cls._import_gurobipy()
        cfg = config if config is not None else SolverConfig(backend="gurobi")

        a_csc = sp.csc_matrix(A, dtype=np.float64)
        m, n = a_csc.shape
        senses_norm = normalize_senses(senses)
        vtypes_norm = normalize_vtypes(vtypes)

        sense_map = {
            "L": gp.GRB.LESS_EQUAL,
            "G": gp.GRB.GREATER_EQUAL,
            "E": gp.GRB.EQUAL,
        }
        vtype_map = {
            "C": gp.GRB.CONTINUOUS,
            "B": gp.GRB.BINARY,
            "I": gp.GRB.INTEGER,
        }

        env = gp.Env(empty=True)
        env.setParam("OutputFlag", int(cfg.verbose))
        env.start()

        try:
            model = gp.Model(name, env=env)
            rhs_arr = np.asarray(rhs, dtype=np.float64)
            gp_senses = np.array([sense_map[s] for s in senses_norm])

            if n > 0:
                gp_vtypes = (
                    np.full(n, gp.GRB.CONTINUOUS)
                    if relax
                    else np.array([vtype_map[v] for v in vtypes_norm])
                )
                mvar = model.addMVar(
                    shape=n,
                    lb=np.asarray(lb, dtype=np.float64),
                    ub=np.asarray(ub, dtype=np.float64),
                    obj=np.asarray(c, dtype=np.float64),
                    vtype=gp_vtypes,
                    name=list(var_names),
                )
                model.ModelSense = gp.GRB.MINIMIZE
                if m > 0:
                    model.addMConstr(
                        a_csc,
                        mvar,
                        gp_senses,
                        rhs_arr,
                        name=list(constr_names),
                    )
            else:
                model.ModelSense = gp.GRB.MINIMIZE
                for cname, sense, b_val in zip(
                    constr_names, gp_senses, rhs_arr, strict=True
                ):
                    model.addLConstr(
                        gp.LinExpr(), sense, float(b_val), name=str(cname)
                    )

            model.update()
        except Exception:
            env.dispose()
            raise

        return cls(
            env=env,
            model=model,
            var_names=var_names,
            config=cfg,
            obj_offset=obj_offset,
        )

    @classmethod
    def from_linear_program(
        cls,
        lp: LinearProgram,
        config: SolverConfig | None = None,
        relax: bool = False,
    ) -> GurobiBackend:
        """Builds a GurobiBackend from a sparse LinearProgram."""
        return cls.from_parts(
            c=lp.c,
            A=lp.A,
            rhs=lp.rhs,
            senses=lp.senses,
            lb=lp.lb,
            ub=lp.ub,
            vtypes=lp.vtypes,
            var_names=lp.var_names,
            constr_names=lp.constr_names,
            config=config,
            relax=relax,
            obj_offset=lp.obj_offset,
            name=lp.name,
        )

    @property
    def num_constrs(self) -> int:
        """Current number of linear constraints."""
        return len(self._constrs)

    def optimize(self) -> Solution:
        """Solves the Gurobi model and returns a canonical Solution."""
        gp = self._import_gurobipy()
        t0 = time.perf_counter()
        self._model.optimize()
        elapsed = time.perf_counter() - t0

        g_status = self._model.Status
        self._farkas_duals = None
        self.runtime = elapsed
        self.itercount = int(self._model.IterCount)

        if g_status == gp.GRB.OPTIMAL:
            x = np.asarray(
                self._model.getAttr("X", self._vars), dtype=np.float64
            )
            objval = float(self._model.ObjVal) + self._obj_offset
            # For MILPs solved with mipgap > 0, ObjBound is the certified
            # global lower bound while ObjVal is the primal incumbent value.
            if bool(self._model.IsMIP):
                raw_db = float(self._model.ObjBound)
                if np.isfinite(raw_db) and abs(raw_db) < 1e99:
                    dual_bound = min(raw_db + self._obj_offset, objval)
                else:
                    dual_bound = objval
            else:
                dual_bound = objval
            self.status = SolveStatus.OPTIMAL
            self.objval = objval
            return Solution(
                status=SolveStatus.OPTIMAL,
                x=x,
                objval=objval,
                dual_bound=dual_bound,
                is_ray=False,
                runtime=elapsed,
                itercount=self.itercount,
            )

        if g_status == gp.GRB.INFEASIBLE:
            self.status = SolveStatus.INFEASIBLE
            self.objval = None
            self._farkas_duals = np.asarray(
                self._model.getAttr("FarkasDual", self._constrs),
                dtype=np.float64,
            )
            return Solution(
                status=SolveStatus.INFEASIBLE,
                x=None,
                objval=None,
                is_ray=False,
                runtime=elapsed,
                itercount=self.itercount,
            )

        if g_status == gp.GRB.UNBOUNDED:
            self.status = SolveStatus.UNBOUNDED
            self.objval = None
            ray = np.asarray(
                self._model.getAttr("UnbdRay", self._vars), dtype=np.float64
            )
            return Solution(
                status=SolveStatus.UNBOUNDED,
                x=ray,
                objval=None,
                is_ray=True,
                runtime=elapsed,
                itercount=self.itercount,
            )

        if g_status == gp.GRB.TIME_LIMIT:
            self.status = SolveStatus.TIME_LIMIT
            x_tl: np.ndarray | None = None
            obj_tl: float | None = None
            db_tl: float | None = None
            if int(self._model.SolCount) > 0:
                x_tl = np.asarray(
                    self._model.getAttr("X", self._vars), dtype=np.float64
                )
                obj_tl = float(self._model.ObjVal) + self._obj_offset
            if bool(self._model.IsMIP):
                raw_db = float(self._model.ObjBound)
                if np.isfinite(raw_db) and abs(raw_db) < 1e99:
                    db_tl = raw_db + self._obj_offset
                    if obj_tl is not None:
                        db_tl = min(db_tl, obj_tl)
            self.objval = obj_tl
            return Solution(
                status=SolveStatus.TIME_LIMIT,
                x=x_tl,
                objval=obj_tl,
                dual_bound=db_tl,
                is_ray=False,
                runtime=elapsed,
                itercount=self.itercount,
            )

        self.status = SolveStatus.OTHER
        self.objval = None
        raise RuntimeError(
            f"Gurobi terminated with unexpected status code {g_status}."
        )

    def get_duals(self) -> np.ndarray:
        """Returns optimal duals or canonical Farkas dual ray in one batch."""
        if self.status == SolveStatus.OPTIMAL:
            return np.asarray(
                self._model.getAttr("Pi", self._constrs), dtype=np.float64
            )
        if (
            self.status == SolveStatus.INFEASIBLE
            and self._farkas_duals is not None
        ):
            return self._farkas_duals.copy()
        raise RuntimeError(
            f"Dual values unavailable for solver status {self.status.value!r}."
        )

    def get_primal(self) -> np.ndarray:
        """Returns primal variable values in one batch C-API call."""
        return np.asarray(
            self._model.getAttr("X", self._vars), dtype=np.float64
        )

    def get_reduced_costs(self) -> np.ndarray:
        """Returns LP reduced costs in one batch C-API call."""
        if self.status != SolveStatus.OPTIMAL:
            raise RuntimeError(
                "Reduced costs unavailable for solver status "
                f"{self.status.value!r}."
            )
        return np.asarray(
            self._model.getAttr("RC", self._vars), dtype=np.float64
        )

    def delete_columns(self, col_indices: np.ndarray) -> None:
        """Deletes selected variables from the Gurobi model in batch."""
        idx = np.unique(np.asarray(col_indices, dtype=np.int32).reshape(-1))
        if idx.size == 0:
            return
        if int(idx[0]) < 0 or int(idx[-1]) >= self.num_vars:
            raise IndexError(
                f"Column index out of bounds for num_vars={self.num_vars}."
            )
        drop_set = set(int(i) for i in idx)
        to_remove = [self._vars[int(i)] for i in idx]
        self._model.remove(to_remove)
        self._model.update()
        self._vars = [v for i, v in enumerate(self._vars) if i not in drop_set]
        self._var_names = [
            name for i, name in enumerate(self._var_names) if i not in drop_set
        ]

    def set_objective(self, coeffs: np.ndarray) -> None:
        """Replaces all linear objective coefficients without LinExpr build."""
        arr = np.asarray(coeffs, dtype=np.float64).reshape(-1)
        if arr.shape != (self.num_vars,):
            raise ValueError(
                f"Objective coefficient length {len(arr)} != "
                f"num_vars {self.num_vars}."
            )
        if self._vars:
            self._model.setAttr("Obj", self._vars, arr)

    def set_hessian(self, hessian: sp.csc_matrix) -> None:
        """Sets the symmetric PSD quadratic Hessian ``0.5 * x^T H x``."""
        gp = self._import_gurobipy()
        n = self.num_vars
        if hessian.shape != (n, n):
            raise ValueError(
                f"Hessian shape {hessian.shape} does not match ({n}, {n})."
            )
        if not self._vars:
            return
        lin_coeffs = np.asarray(
            self._model.getAttr("Obj", self._vars), dtype=np.float64
        )
        mvar = gp.MVar.fromlist(self._vars)
        q_mat = 0.5 * sp.csc_matrix(hessian, dtype=np.float64)
        self._model.setMObjective(
            q_mat, lin_coeffs, 0.0, mvar, mvar, mvar, gp.GRB.MINIMIZE
        )

    def add_column(
        self,
        obj: float,
        row_indices: np.ndarray,
        row_values: np.ndarray,
        lb: float = 0.0,
        ub: float = np.inf,
        vtype: str = "C",
        name: str = "",
    ) -> int:
        """Appends a sparse column using cached Gurobi constraint handles."""
        gp = self._import_gurobipy()
        idx = np.asarray(row_indices, dtype=np.int32).reshape(-1)
        vals = np.asarray(row_values, dtype=np.float64).reshape(-1)
        if idx.shape != vals.shape:
            raise ValueError("row_indices and row_values must match in length.")

        vt = normalize_vtypes([vtype])[0]
        vtype_map = {
            "C": gp.GRB.CONTINUOUS,
            "B": gp.GRB.BINARY,
            "I": gp.GRB.INTEGER,
        }
        col_constrs = [self._constrs[int(i)] for i in idx]
        col = gp.Column(vals.tolist(), col_constrs)

        col_idx = self.num_vars
        col_name = name if name else f"var_{col_idx}"
        gp_var = self._model.addVar(
            lb=float(lb),
            ub=float(ub),
            obj=float(obj),
            vtype=vtype_map[vt],
            name=col_name,
            column=col,
        )
        self._vars.append(gp_var)
        self._var_names.append(col_name)
        return col_idx

    def set_var_types(
        self,
        col_indices: np.ndarray,
        vtypes: Sequence[str],
    ) -> None:
        """Updates variable integrality types in batch."""
        gp = self._import_gurobipy()
        idx = np.asarray(col_indices, dtype=np.int32).reshape(-1)
        if idx.size == 0:
            return
        vtypes_norm = normalize_vtypes(vtypes)
        vtype_map = {
            "C": gp.GRB.CONTINUOUS,
            "B": gp.GRB.BINARY,
            "I": gp.GRB.INTEGER,
        }
        target_vars = [self._vars[int(i)] for i in idx]
        gp_types = [vtype_map[vt] for vt in vtypes_norm]
        self._model.setAttr("VType", target_vars, gp_types)

    def add_row(
        self,
        col_indices: np.ndarray,
        col_values: np.ndarray,
        lb: float = -np.inf,
        ub: float = np.inf,
        name: str = "",
    ) -> int:
        """Appends a sparse linear constraint row to the Gurobi model."""
        gp = self._import_gurobipy()
        idx = np.asarray(col_indices, dtype=np.int32).reshape(-1)
        vals = np.asarray(col_values, dtype=np.float64).reshape(-1)
        if idx.shape != vals.shape:
            raise ValueError("col_indices and col_values must match in length.")

        row_vars = [self._vars[int(i)] for i in idx]
        expr = gp.LinExpr(vals.tolist(), row_vars)
        row_idx = len(self._constrs)
        row_name = name if name else f"row_{row_idx}"

        has_lb = bool(np.isfinite(lb))
        has_ub = bool(np.isfinite(ub))
        if has_lb and has_ub:
            if abs(ub - lb) <= 1e-12:
                constr = self._model.addLConstr(
                    expr, gp.GRB.EQUAL, float(lb), name=row_name
                )
            else:
                constr = self._model.addRange(
                    expr, float(lb), float(ub), name=row_name
                )
        elif has_ub:
            constr = self._model.addLConstr(
                expr, gp.GRB.LESS_EQUAL, float(ub), name=row_name
            )
        elif has_lb:
            constr = self._model.addLConstr(
                expr, gp.GRB.GREATER_EQUAL, float(lb), name=row_name
            )
        else:
            raise ValueError("Row must have at least one finite bound.")

        self._constrs.append(constr)
        return row_idx

    def set_var_bounds(
        self,
        col_indices: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
    ) -> None:
        """Updates variable lower and upper bounds in batch via Gurobi."""
        idx = np.asarray(col_indices, dtype=np.int32).reshape(-1)
        lo_arr = np.asarray(lb, dtype=np.float64).reshape(-1)
        hi_arr = np.asarray(ub, dtype=np.float64).reshape(-1)
        if idx.shape != lo_arr.shape or idx.shape != hi_arr.shape:
            raise ValueError("col_indices, lb, and ub must have equal length.")
        if idx.size == 0:
            return
        target_vars = [self._vars[int(i)] for i in idx]
        self._model.setAttr("LB", target_vars, lo_arr)
        self._model.setAttr("UB", target_vars, hi_arr)

    def set_lp_method(
        self,
        method: Literal["auto", "simplex", "barrier"] = "auto",
        crossover: bool = True,
    ) -> None:
        """Configures Gurobi LP method and barrier crossover."""
        method_map = {"auto": -1, "simplex": 1, "barrier": 2}
        if method not in method_map:
            raise ValueError(
                f"Unsupported LP method {method!r}. "
                "Expected 'auto', 'simplex', or 'barrier'."
            )
        self._model.setParam("Method", method_map[method])
        self._model.setParam("Crossover", -1 if crossover else 0)

    def fix_vars(
        self,
        col_indices: np.ndarray,
        values: np.ndarray,
    ) -> None:
        """Fixes selected variables to specified values in batch."""
        idx = np.asarray(col_indices, dtype=np.int32).reshape(-1)
        vals = np.asarray(values, dtype=np.float64).reshape(-1)
        if idx.size == 0:
            return
        target_vars = [self._vars[int(i)] for i in idx]
        self._model.setAttr("LB", target_vars, vals)
        self._model.setAttr("UB", target_vars, vals)

    def relax(self) -> None:
        """Relaxes integer/binary variables to continuous in-place."""
        gp = self._import_gurobipy()
        if not self._vars:
            return
        self._model.setAttr(
            "VType", self._vars, [gp.GRB.CONTINUOUS] * len(self._vars)
        )

    def close(self) -> None:
        """Disposes the Gurobi model and its dedicated environment."""
        self._model.dispose()
        self._env.dispose()


def create_solver_from_parts(
    c: np.ndarray,
    A: sp.csc_matrix,
    rhs: np.ndarray,
    senses: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    vtypes: np.ndarray,
    var_names: Sequence[str],
    constr_names: Sequence[str],
    config: SolverConfig | None = None,
    relax: bool = False,
    obj_offset: float = 0.0,
    name: str = "model",
) -> SolverBackend:
    """Instantiates the configured solver backend from sparse model arrays.

    Args:
        c: 1D objective vector.
        A: Sparse CSC constraint matrix.
        rhs: 1D right-hand side vector.
        senses: 1D canonical sense codes.
        lb: 1D lower bounds.
        ub: 1D upper bounds.
        vtypes: 1D canonical variable types.
        var_names: Variable names.
        constr_names: Constraint names.
        config: Optional ``SolverConfig`` selecting the backend and options.
        relax: Whether to relax integrality constraints.
        obj_offset: Constant objective offset.
        name: Model name.

    Returns:
        A ``HighsBackend`` or ``GurobiBackend`` instance.
    """
    cfg = config if config is not None else SolverConfig()
    if cfg.backend == "highs":
        return HighsBackend.from_parts(
            c=c,
            A=A,
            rhs=rhs,
            senses=senses,
            lb=lb,
            ub=ub,
            vtypes=vtypes,
            var_names=var_names,
            constr_names=constr_names,
            config=cfg,
            relax=relax,
            obj_offset=obj_offset,
            name=name,
        )
    if cfg.backend == "gurobi":
        return GurobiBackend.from_parts(
            c=c,
            A=A,
            rhs=rhs,
            senses=senses,
            lb=lb,
            ub=ub,
            vtypes=vtypes,
            var_names=var_names,
            constr_names=constr_names,
            config=cfg,
            relax=relax,
            obj_offset=obj_offset,
            name=name,
        )
    raise ValueError(f"Unsupported backend: {cfg.backend!r}")


def create_solver(
    lp: LinearProgram,
    config: SolverConfig | None = None,
    relax: bool = False,
) -> SolverBackend:
    """Instantiates the configured solver backend from a LinearProgram.

    Args:
        lp: Sparse ``LinearProgram`` to load.
        config: Optional ``SolverConfig`` (defaults to HiGHS).
        relax: Whether to relax integer/binary variables to continuous.

    Returns:
        A ``SolverBackend`` ready to solve ``lp``.
    """
    return create_solver_from_parts(
        c=lp.c,
        A=lp.A,
        rhs=lp.rhs,
        senses=lp.senses,
        lb=lp.lb,
        ub=lp.ub,
        vtypes=lp.vtypes,
        var_names=lp.var_names,
        constr_names=lp.constr_names,
        config=config,
        relax=relax,
        obj_offset=lp.obj_offset,
        name=lp.name,
    )
