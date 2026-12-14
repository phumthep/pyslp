"""Typed configuration dataclasses for solvers and Dantzig-Wolfe."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

SolverBackendName = Literal["highs", "gurobi"]

_VALID_BACKENDS: frozenset[str] = frozenset({"highs", "gurobi"})


def get_project_root() -> Path:
    """Returns the root directory of the repository/package."""
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class SolverConfig:
    """Configuration options for an LP/MILP solver backend.

    Attributes:
        backend: Solver backend name ("highs" or "gurobi").
        warmstart: Whether to enable LP warm-starting between solves.
        mipgap: Relative MIP optimality gap tolerance (>= 0).
        timelimit: Optional wall-clock time limit in seconds (> 0).
        verbose: Whether to display solver log output.
        threads: Optional thread limit for the solver (>= 1).
        record: Whether to record runtime and iteration statistics.
    """

    backend: SolverBackendName = "highs"
    warmstart: bool = False
    mipgap: float = 0.0
    timelimit: float | None = None
    verbose: bool = False
    threads: int | None = None
    record: bool = True

    def __post_init__(self) -> None:
        if self.backend not in _VALID_BACKENDS:
            raise ValueError(
                f"Unsupported solver backend {self.backend!r}. "
                f"Expected one of {sorted(_VALID_BACKENDS)}."
            )
        if self.mipgap < 0.0:
            raise ValueError(f"mipgap must be >= 0, got {self.mipgap}.")
        if self.timelimit is not None and self.timelimit <= 0.0:
            raise ValueError(f"timelimit must be > 0, got {self.timelimit}.")
        if self.threads is not None and self.threads < 1:
            raise ValueError(f"threads must be >= 1, got {self.threads}.")

    def replace(self, **kwargs: object) -> SolverConfig:
        """Returns a copy of this configuration with selected fields updated."""
        return replace(self, **kwargs)


@dataclass(frozen=True, slots=True)
class DWConfig:
    """Configuration options for the Dantzig-Wolfe Decomposition algorithm.

    Attributes:
        max_iter: Maximum number of master-problem iterations (>= 1).
        improve_tol: Termination threshold for incremental objective
            improvement in percent. Values < 0 disable this criterion.
        rmp_gap_tol: Termination threshold for the relative RMP-to-dual-bound
            gap in percent (>= 0).
        rc_tol: Minimum negative reduced-cost magnitude required to enter a
            column in Phase II (>= 0).
        recover_integer: Whether to reoptimize the master with binary weights
            after Phase II terminates.
        relax_subproblems: Whether to relax integrality constraints in
            subproblems.
        stabilization_alpha: Wentges dual smoothing factor in [0, 1). A value
            of 0.0 disables dual stabilization.
        parallel_subproblems: Whether to solve independent subproblems
            concurrently using a thread pool.
        max_workers: Optional worker thread cap when parallel_subproblems is
            True.
        verbose: Whether to print per-iteration Dantzig-Wolfe progress logs.
        master: Solver configuration for the restricted master problem.
        subproblem: Solver configuration for the pricing subproblems.
    """

    max_iter: int = 200
    improve_tol: float = -1.0
    rmp_gap_tol: float = 1e-4
    rc_tol: float = 1e-6
    recover_integer: bool = False
    relax_subproblems: bool = False
    stabilization_alpha: float = 0.0
    parallel_subproblems: bool = False
    max_workers: int | None = None
    verbose: bool = False
    master: SolverConfig = field(
        default_factory=lambda: SolverConfig(warmstart=True, timelimit=600.0)
    )
    subproblem: SolverConfig = field(
        default_factory=lambda: SolverConfig(warmstart=False)
    )

    def __post_init__(self) -> None:
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}.")
        if self.rmp_gap_tol < 0.0:
            raise ValueError(
                f"rmp_gap_tol must be >= 0, got {self.rmp_gap_tol}."
            )
        if self.rc_tol < 0.0:
            raise ValueError(f"rc_tol must be >= 0, got {self.rc_tol}.")
        if not (0.0 <= self.stabilization_alpha < 1.0):
            raise ValueError(
                "stabilization_alpha must be in [0.0, 1.0), "
                f"got {self.stabilization_alpha}."
            )
        if self.max_workers is not None and self.max_workers < 1:
            raise ValueError(
                f"max_workers must be >= 1, got {self.max_workers}."
            )

    def replace(self, **kwargs: object) -> DWConfig:
        """Returns a copy of this configuration with selected fields updated."""
        return replace(self, **kwargs)
