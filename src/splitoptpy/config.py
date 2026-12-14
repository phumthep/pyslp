"""Typed configuration dataclasses for solvers and Dantzig-Wolfe."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

SolverBackendName = Literal["highs", "gurobi"]
DWMasterMethod = Literal["simplex", "bundle"]
LRStepRule = Literal["polyak", "diminishing", "normalized", "adam"]
BnPNodeSelection = Literal["best_first", "depth_first", "hybrid"]
BnPBranchingRule = Literal["most_fractional", "first_fractional"]

_VALID_BACKENDS: frozenset[str] = frozenset({"highs", "gurobi"})
_VALID_DW_MASTER_METHODS: frozenset[str] = frozenset({"simplex", "bundle"})
_VALID_STEP_RULES: frozenset[str] = frozenset(
    {"polyak", "diminishing", "normalized", "adam"}
)
_VALID_BNP_NODE_SELECTIONS: frozenset[str] = frozenset(
    {"best_first", "depth_first", "hybrid"}
)
_VALID_BNP_BRANCHING_RULES: frozenset[str] = frozenset(
    {"most_fractional", "first_fractional"}
)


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
        improve_patience: Consecutive Phase II iterations with improvement
            ``<= improve_tol`` required before terminating (>= 1). Setting
            values > 1 prevents premature termination on degenerate RMP
            plateaus.
        rmp_gap_tol: Termination threshold for the relative RMP-to-dual-bound
            gap in percent (>= 0).
        rc_tol: Minimum negative reduced-cost magnitude required to enter a
            column in Phase II (>= 0).
        recover_integer: Whether to reoptimize the master with binary weights
            after Phase II terminates.
        relax_subproblems: Whether to relax integrality constraints in
            subproblems.
        stabilization_alpha: Wentges dual smoothing factor in [0, 1). A value
            of 0.0 disables dual stabilization (used when
            ``master_method="simplex"``).
        master_method: Master-problem algorithm: ``"simplex"`` (standard
            two-phase primal RMP LP with optional Wentges dual smoothing) or
            ``"bundle"`` (single-phase Kiwiel proximal bundle dual QP paired
            with the primal RMP LP).
        bundle_init_weight: Initial quadratic proximal penalty ``u_0 > 0``
            for ``master_method="bundle"``.
        bundle_min_weight: Lower bound ``u_min > 0`` on the proximal penalty.
        bundle_max_weight: Upper bound ``u_max >= bundle_min_weight`` on the
            proximal penalty.
        bundle_serious_tol: Serious-step sufficient-ascent parameter
            ``m_L`` in ``(0, 0.5)`` for the proximal bundle test.
        bundle_reduce_tol: Weight-reduction threshold ``m_R`` in
            ``(bundle_serious_tol, 1)`` for quadratic interpolation updates.
        bundle_min_increase: Minimum predicted model ascent below which a
            primal-feasible bundle solve terminates (>= 0).
        bundle_max_stalls: Consecutive non-progressing bundle iterations
            allowed before terminating cleanly (>= 1).
        col_age_limit: Optional maximum consecutive non-basic iterations
            before an active RMP column is moved to the inactive pool
            (>= 1, or ``None`` to disable column deletion). Applies to
            ``master_method="simplex"``.
        pool_pricing: Whether to scan inactive pool columns against current
            duals (restoring any negatively-priced columns) before invoking
            the pricing subproblem solvers.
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
    improve_patience: int = 1
    rmp_gap_tol: float = 1e-4
    rc_tol: float = 1e-6
    recover_integer: bool = False
    relax_subproblems: bool = False
    stabilization_alpha: float = 0.0
    master_method: DWMasterMethod = "simplex"
    bundle_init_weight: float = 0.1
    bundle_min_weight: float = 1e-4
    bundle_max_weight: float = 1e4
    bundle_serious_tol: float = 0.1
    bundle_reduce_tol: float = 0.5
    bundle_min_increase: float = 1e-6
    bundle_max_stalls: int = 30
    col_age_limit: int | None = None
    pool_pricing: bool = True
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
        if self.improve_patience < 1:
            raise ValueError(
                f"improve_patience must be >= 1, got {self.improve_patience}."
            )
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
        if self.master_method not in _VALID_DW_MASTER_METHODS:
            raise ValueError(
                f"Unsupported master_method {self.master_method!r}. "
                f"Expected one of {sorted(_VALID_DW_MASTER_METHODS)}."
            )
        if self.bundle_init_weight <= 0.0:
            raise ValueError(
                "bundle_init_weight must be > 0, "
                f"got {self.bundle_init_weight}."
            )
        if self.bundle_min_weight <= 0.0:
            raise ValueError(
                f"bundle_min_weight must be > 0, got {self.bundle_min_weight}."
            )
        if self.bundle_max_weight < self.bundle_min_weight:
            raise ValueError(
                f"bundle_max_weight ({self.bundle_max_weight}) must be >= "
                f"bundle_min_weight ({self.bundle_min_weight})."
            )
        if not (0.0 < self.bundle_serious_tol < 0.5):
            raise ValueError(
                "bundle_serious_tol must be in (0, 0.5), "
                f"got {self.bundle_serious_tol}."
            )
        if not (self.bundle_serious_tol < self.bundle_reduce_tol < 1.0):
            raise ValueError(
                "bundle_reduce_tol must be in (bundle_serious_tol, 1), "
                f"got {self.bundle_reduce_tol}."
            )
        if self.bundle_min_increase < 0.0:
            raise ValueError(
                "bundle_min_increase must be >= 0, "
                f"got {self.bundle_min_increase}."
            )
        if self.bundle_max_stalls < 1:
            raise ValueError(
                f"bundle_max_stalls must be >= 1, got {self.bundle_max_stalls}."
            )
        if self.col_age_limit is not None and self.col_age_limit < 1:
            raise ValueError(
                f"col_age_limit must be >= 1, got {self.col_age_limit}."
            )
        if self.max_workers is not None and self.max_workers < 1:
            raise ValueError(
                f"max_workers must be >= 1, got {self.max_workers}."
            )

    def replace(self, **kwargs: object) -> DWConfig:
        """Returns a copy of this configuration with selected fields updated."""
        return replace(self, **kwargs)


@dataclass(frozen=True, slots=True)
class LRConfig:
    """Configuration options for Lagrangian Relaxation subgradient ascent.

    Attributes:
        max_iter: Maximum number of dual iterations (>= 1).
        step_rule: Step-size schedule: ``"polyak"``, ``"diminishing"``,
            ``"normalized"``, or ``"adam"`` (momentum + RMS preconditioning).
        step_scale: Initial Polyak scaling parameter ``alpha_0`` (typically in
            ``(0, 2]``) or numerator ``a`` for diminishing/normalized rules
            (> 0).
        step_decay_offset: Denominator offset ``b`` in ``a / (b + c * k)``
            (> 0).
        step_decay_rate: Denominator slope ``c`` in ``a / (b + c * k)`` (>= 0).
        halve_patience: Consecutive non-improving iterations before halving
            the Polyak scaling parameter (>= 1).
        min_step_scale: Termination threshold for the Polyak scaling parameter
            (> 0).
        gap_tol: Relative dual-to-primal gap stopping tolerance in percent when
            a finite upper bound is available (>= 0).
        grad_tol: Subgradient Euclidean norm stopping tolerance (>= 0).
        deflection: Whether to use Camerini-Fratta-Maffioli (CFM) deflected
            subgradients to reduce dual zigzagging.
        upper_bound: Optional known primal upper bound for Polyak step sizes.
        heuristic_freq: Frequency (in iterations) to run the restricted
            proposal-pool MIP heuristic to discover primal-feasible upper
            bounds (0 disables periodic heuristic calls).
        relax_subproblems: Whether to relax subproblem integrality constraints.
        parallel_subproblems: Whether to solve independent subproblems
            concurrently using a thread pool.
        max_workers: Optional worker thread cap when parallel_subproblems is
            True.
        verbose: Whether to print per-iteration Lagrangian Relaxation logs.
        subproblem: Solver configuration for the Lagrangian subproblems.
    """

    max_iter: int = 200
    step_rule: LRStepRule = "polyak"
    step_scale: float = 2.0
    step_decay_offset: float = 1.0
    step_decay_rate: float = 0.1
    halve_patience: int = 10
    min_step_scale: float = 1e-4
    gap_tol: float = 1e-4
    grad_tol: float = 1e-6
    deflection: bool = False
    upper_bound: float | None = None
    heuristic_freq: int = 0
    relax_subproblems: bool = False
    parallel_subproblems: bool = False
    max_workers: int | None = None
    verbose: bool = False
    subproblem: SolverConfig = field(
        default_factory=lambda: SolverConfig(warmstart=True)
    )

    def __post_init__(self) -> None:
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}.")
        if self.step_rule not in _VALID_STEP_RULES:
            raise ValueError(
                f"Unsupported step_rule {self.step_rule!r}. "
                f"Expected one of {sorted(_VALID_STEP_RULES)}."
            )
        if self.step_scale <= 0.0:
            raise ValueError(f"step_scale must be > 0, got {self.step_scale}.")
        if self.step_decay_offset <= 0.0:
            raise ValueError(
                f"step_decay_offset must be > 0, got {self.step_decay_offset}."
            )
        if self.step_decay_rate < 0.0:
            raise ValueError(
                f"step_decay_rate must be >= 0, got {self.step_decay_rate}."
            )
        if self.halve_patience < 1:
            raise ValueError(
                f"halve_patience must be >= 1, got {self.halve_patience}."
            )
        if self.min_step_scale <= 0.0:
            raise ValueError(
                f"min_step_scale must be > 0, got {self.min_step_scale}."
            )
        if self.gap_tol < 0.0:
            raise ValueError(f"gap_tol must be >= 0, got {self.gap_tol}.")
        if self.grad_tol < 0.0:
            raise ValueError(f"grad_tol must be >= 0, got {self.grad_tol}.")
        if self.heuristic_freq < 0:
            raise ValueError(
                f"heuristic_freq must be >= 0, got {self.heuristic_freq}."
            )
        if self.max_workers is not None and self.max_workers < 1:
            raise ValueError(
                f"max_workers must be >= 1, got {self.max_workers}."
            )

    def replace(self, **kwargs: object) -> LRConfig:
        """Returns a copy of this configuration with selected fields updated."""
        return replace(self, **kwargs)


@dataclass(frozen=True, slots=True)
class ADMMConfig:
    """Configuration options for 2-block Sharing ADMM decomposition.

    Attributes:
        max_iter: Maximum number of ADMM iterations (>= 1).
        rho: Initial augmented Lagrangian penalty parameter (> 0).
        adaptive_rho: Whether to adapt ``rho`` via Boyd et al. residual
            balancing.
        rho_mu: Primal/dual residual ratio threshold triggering ``rho``
            adaptation (> 1).
        rho_tau: Multiplicative factor for increasing/decreasing ``rho`` (> 1).
        over_relaxation: Relaxation parameter ``alpha`` in ``(0, 2)``. Values
            in ``[1.5, 1.8]`` often accelerate convergence; ``1.0`` disables
            over-relaxation.
        abs_tol: Absolute primal and dual residual stopping tolerance (> 0).
        rel_tol: Relative primal and dual residual stopping tolerance (>= 0).
        relax_subproblems: Whether to relax integer/binary variables to
            continuous (required for HiGHS, which supports continuous QP only).
        parallel_subproblems: Whether to solve independent block QPs
            concurrently using a thread pool.
        max_workers: Optional worker thread cap when parallel_subproblems is
            True.
        verbose: Whether to print per-iteration ADMM progress logs.
        subproblem: Solver configuration for block and master-z QP subproblems.
    """

    max_iter: int = 500
    rho: float = 1.0
    adaptive_rho: bool = True
    rho_mu: float = 10.0
    rho_tau: float = 2.0
    over_relaxation: float = 1.5
    abs_tol: float = 1e-4
    rel_tol: float = 1e-4
    relax_subproblems: bool = True
    parallel_subproblems: bool = False
    max_workers: int | None = None
    verbose: bool = False
    subproblem: SolverConfig = field(
        default_factory=lambda: SolverConfig(warmstart=True)
    )

    def __post_init__(self) -> None:
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}.")
        if self.rho <= 0.0:
            raise ValueError(f"rho must be > 0, got {self.rho}.")
        if self.rho_mu <= 1.0:
            raise ValueError(f"rho_mu must be > 1, got {self.rho_mu}.")
        if self.rho_tau <= 1.0:
            raise ValueError(f"rho_tau must be > 1, got {self.rho_tau}.")
        if not (0.0 < self.over_relaxation < 2.0):
            raise ValueError(
                "over_relaxation must be in (0.0, 2.0), "
                f"got {self.over_relaxation}."
            )
        if self.abs_tol <= 0.0:
            raise ValueError(f"abs_tol must be > 0, got {self.abs_tol}.")
        if self.rel_tol < 0.0:
            raise ValueError(f"rel_tol must be >= 0, got {self.rel_tol}.")
        if self.max_workers is not None and self.max_workers < 1:
            raise ValueError(
                f"max_workers must be >= 1, got {self.max_workers}."
            )

    def replace(self, **kwargs: object) -> ADMMConfig:
        """Returns a copy of this configuration with selected fields updated."""
        return replace(self, **kwargs)


@dataclass(frozen=True, slots=True)
class SLBLRConfig:
    """Configuration for Surrogate Level-Based Lagrangian Relaxation (SLBLR).

    Implements the decision-based Polyak level-estimation algorithm of
    Bragin & Tucker (2022), generalized to support single-block cyclic updates,
    parallel mini-batch updates, exact LP divergence detection (``nu = 0``),
    and heuristic contraction detection (``nu > 0``).

    Attributes:
        max_iter: Maximum number of multiplier-updating iterations (>= 1).
        zeta: Stepsize damping factor in ``(0, 1)`` (Eq. 21). Defaults to
            ``2 / 3`` (``1 / 1.5`` from Table 1 of Bragin & Tucker 2022).
        nu: Contraction-rate parameter ``>= 0`` for divergence detection.
            ``nu = 0`` uses the exact LP feasibility test (Eq. 15, Theorem 2);
            ``nu > 0`` uses the Apollonius-ball contraction test (Eq. 22).
        gamma: Scaling parameter ``gamma`` in ``(0, 2)`` (Eq. 21). If ``None``,
            defaults to ``min(1.0, batch_size / total_blocks)`` (matching
            ``1 / I`` for single-block updates).
        init_level: Optional initial upper-bound level estimate ``q_bar_0``.
            When ``None``, uses ``upper_bound`` if provided, otherwise derives
            ``q_bar_0`` from ``init_stepsize``.
        init_stepsize: Initial stepsize ``s^0 > 0`` used to calibrate
            ``q_bar_0`` when both ``init_level`` and ``upper_bound`` are
            ``None``.
        batch_size: Number of subproblem blocks solved per multiplier update
            (>= 1). ``1`` corresponds to cyclic single-block SLBLR; larger
            values enable parallel mini-batch updates.
        eval_dual_every: Frequency (in multiplier-updating iterations) to
            evaluate the exact Lagrangian dual ``q(mu_k)`` across all blocks.
            When ``None``, defaults to once per full sweep over all blocks.
        check_divergence_every: Frequency (in iterations) to check the
            auxiliary divergence-detection feasibility problem (>= 1).
        max_window_size: Maximum inequalities accumulated before forcing a
            level update (>= 2).
        gap_tol: Relative dual-to-primal gap stopping tolerance in percent
            when a finite upper bound is available (>= 0).
        grad_tol: Exact subgradient Euclidean norm stopping tolerance (>= 0).
        min_stepsize: Minimum stepsize termination threshold (>= 0).
        upper_bound: Optional known primal upper bound for gap tracking and
            initial level estimation.
        heuristic_freq: Frequency (in iterations) to run the restricted
            proposal-pool MIP heuristic to discover primal-feasible upper
            bounds (0 disables periodic heuristic calls).
        relax_subproblems: Whether to relax subproblem integrality constraints.
        parallel_subproblems: Whether to solve multi-block batches and exact
            dual evaluations concurrently using a thread pool.
        max_workers: Optional worker thread cap when ``parallel_subproblems``
            is True.
        verbose: Whether to print per-evaluation SLBLR progress logs.
        subproblem: Solver configuration for the Lagrangian subproblems.
    """

    max_iter: int = 500
    zeta: float = 2.0 / 3.0
    nu: float = 0.0
    gamma: float | None = None
    init_level: float | None = None
    init_stepsize: float = 0.02
    batch_size: int = 1
    eval_dual_every: int | None = None
    check_divergence_every: int = 1
    max_window_size: int = 200
    gap_tol: float = 1e-4
    grad_tol: float = 1e-6
    min_stepsize: float = 1e-12
    upper_bound: float | None = None
    heuristic_freq: int = 0
    relax_subproblems: bool = False
    parallel_subproblems: bool = False
    max_workers: int | None = None
    verbose: bool = False
    subproblem: SolverConfig = field(
        default_factory=lambda: SolverConfig(warmstart=True)
    )

    def __post_init__(self) -> None:
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}.")
        if not (0.0 < self.zeta < 1.0):
            raise ValueError(f"zeta must be in (0, 1), got {self.zeta}.")
        if self.nu < 0.0:
            raise ValueError(f"nu must be >= 0, got {self.nu}.")
        if self.gamma is not None and not (0.0 < self.gamma < 2.0):
            raise ValueError(f"gamma must be in (0, 2), got {self.gamma}.")
        if self.init_stepsize <= 0.0:
            raise ValueError(
                f"init_stepsize must be > 0, got {self.init_stepsize}."
            )
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}.")
        if self.eval_dual_every is not None and self.eval_dual_every < 1:
            raise ValueError(
                f"eval_dual_every must be >= 1, got {self.eval_dual_every}."
            )
        if self.check_divergence_every < 1:
            raise ValueError(
                "check_divergence_every must be >= 1, "
                f"got {self.check_divergence_every}."
            )
        if self.max_window_size < 2:
            raise ValueError(
                f"max_window_size must be >= 2, got {self.max_window_size}."
            )
        if self.gap_tol < 0.0:
            raise ValueError(f"gap_tol must be >= 0, got {self.gap_tol}.")
        if self.grad_tol < 0.0:
            raise ValueError(f"grad_tol must be >= 0, got {self.grad_tol}.")
        if self.min_stepsize < 0.0:
            raise ValueError(
                f"min_stepsize must be >= 0, got {self.min_stepsize}."
            )
        if self.heuristic_freq < 0:
            raise ValueError(
                f"heuristic_freq must be >= 0, got {self.heuristic_freq}."
            )
        if self.max_workers is not None and self.max_workers < 1:
            raise ValueError(
                f"max_workers must be >= 1, got {self.max_workers}."
            )

    def replace(self, **kwargs: object) -> SLBLRConfig:
        """Returns a copy of this configuration with selected fields updated."""
        return replace(self, **kwargs)


@dataclass(frozen=True, slots=True)
class CuttingPlaneLRConfig:
    """Configuration for Multi-Cut Trust-Region Cutting-Plane LR.

    Maximizes the concave Lagrangian dual function ``L(mu)`` via an outer-
    approximation master LP stabilized by an adaptive L-infinity trust region
    (Linderoth & Wright, 2003). Supports disaggregated multi-cut models (one
    epigraph variable per block plus optional MOV unit) as well as single-cut
    aggregation and optional interior-point (analytic-center) master solves.

    Attributes:
        max_iter: Maximum number of cutting-plane master iterations (>= 1).
        multicut: If True (default), create one epigraph variable per block
            (plus one for the MOV subproblem when present) to preserve
            per-block dual curvature; if False, aggregate into a single
            epigraph variable.
        trust_region: Whether to stabilize dual iterates with an adaptive
            L-infinity trust-region box around the best dual center.
        tr_init_radius: Initial trust-region radius ``Delta_0 > 0``.
        tr_min_radius: Lower floor on the trust-region radius (> 0).
        tr_max_radius: Upper cap on the trust-region radius
            (>= ``tr_min_radius``).
        serious_step_tol: Sufficient-ascent parameter ``m_L`` in ``(0, 1)``
            controlling acceptance of a new stability center.
        expand_step_tol: Boundary-expansion threshold ``m_R`` in
            ``[serious_step_tol, 1)``; when a serious step hits the trust-
            region boundary and achieves at least ``m_R`` of predicted ascent,
            the radius doubles.
        null_step_patience: Consecutive null steps before a moderate
            disagreement ratio triggers trust-region contraction (>= 1).
        dual_gap_tol: Relative outer-approximation gap tolerance (%) between
            the cutting-plane master upper bound and best certified dual lower
            bound (>= 0).
        primal_gap_tol: Relative primal-dual gap tolerance (%) when a finite
            primal upper bound is known (>= 0).
        cut_tol: Minimum cut violation required before adding a new cut row to
            the master LP (>= 0).
        max_stalls: Consecutive non-improving iterations with zero new cuts
            added before terminating cleanly (>= 1).
        use_barrier: Whether to solve the cutting-plane master LP with an
            interior-point (barrier, no-crossover) solver to obtain analytic-
            center multipliers, falling back to simplex on numerical issues.
        upper_bound: Optional known primal upper bound for gap tracking.
        heuristic_freq: Frequency (in iterations) to run the restricted
            proposal-pool MIP heuristic to discover primal-feasible upper
            bounds (0 disables periodic heuristic calls).
        relax_subproblems: Whether to relax subproblem integrality constraints.
        parallel_subproblems: Whether to solve independent subproblems
            concurrently using a thread pool.
        max_workers: Optional worker thread cap when ``parallel_subproblems``
            is True.
        verbose: Whether to print per-iteration cutting-plane progress logs.
        master: Solver configuration for the cutting-plane master LP.
        subproblem: Solver configuration for the Lagrangian subproblems.
    """

    max_iter: int = 200
    multicut: bool = True
    trust_region: bool = True
    tr_init_radius: float = 100.0
    tr_min_radius: float = 1e-2
    tr_max_radius: float = 1e4
    serious_step_tol: float = 1e-4
    expand_step_tol: float = 0.5
    null_step_patience: int = 3
    dual_gap_tol: float = 1e-4
    primal_gap_tol: float = 1e-4
    cut_tol: float = 1e-6
    max_stalls: int = 5
    use_barrier: bool = False
    upper_bound: float | None = None
    heuristic_freq: int = 0
    relax_subproblems: bool = False
    parallel_subproblems: bool = False
    max_workers: int | None = None
    verbose: bool = False
    master: SolverConfig = field(
        default_factory=lambda: SolverConfig(warmstart=True)
    )
    subproblem: SolverConfig = field(
        default_factory=lambda: SolverConfig(warmstart=True)
    )

    def __post_init__(self) -> None:
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}.")
        if self.tr_init_radius <= 0.0:
            raise ValueError(
                f"tr_init_radius must be > 0, got {self.tr_init_radius}."
            )
        if self.tr_min_radius <= 0.0:
            raise ValueError(
                f"tr_min_radius must be > 0, got {self.tr_min_radius}."
            )
        if self.tr_max_radius < self.tr_min_radius:
            raise ValueError(
                f"tr_max_radius ({self.tr_max_radius}) must be >= "
                f"tr_min_radius ({self.tr_min_radius})."
            )
        if not (0.0 < self.serious_step_tol < 1.0):
            raise ValueError(
                "serious_step_tol must be in (0, 1), "
                f"got {self.serious_step_tol}."
            )
        if not (self.serious_step_tol <= self.expand_step_tol < 1.0):
            raise ValueError(
                "expand_step_tol must be in [serious_step_tol, 1), "
                f"got {self.expand_step_tol}."
            )
        if self.null_step_patience < 1:
            raise ValueError(
                "null_step_patience must be >= 1, "
                f"got {self.null_step_patience}."
            )
        if self.dual_gap_tol < 0.0:
            raise ValueError(
                f"dual_gap_tol must be >= 0, got {self.dual_gap_tol}."
            )
        if self.primal_gap_tol < 0.0:
            raise ValueError(
                f"primal_gap_tol must be >= 0, got {self.primal_gap_tol}."
            )
        if self.cut_tol < 0.0:
            raise ValueError(f"cut_tol must be >= 0, got {self.cut_tol}.")
        if self.max_stalls < 1:
            raise ValueError(f"max_stalls must be >= 1, got {self.max_stalls}.")
        if self.heuristic_freq < 0:
            raise ValueError(
                f"heuristic_freq must be >= 0, got {self.heuristic_freq}."
            )
        if self.max_workers is not None and self.max_workers < 1:
            raise ValueError(
                f"max_workers must be >= 1, got {self.max_workers}."
            )

    def replace(self, **kwargs: object) -> CuttingPlaneLRConfig:
        """Returns a copy of this configuration with selected fields updated."""
        return replace(self, **kwargs)


@dataclass(frozen=True, slots=True)
class BranchAndPriceConfig:
    """Configuration options for original-space Branch-and-Price MILP solving.

    Attributes:
        dw: ``DWConfig`` used to solve the Dantzig-Wolfe relaxation at each
            branch-and-bound node. Supports both ``master_method="simplex"``
            and ``master_method="bundle"``.
        node_selection: Tree exploration order: ``"best_first"`` (lowest parent
            lower bound first), ``"depth_first"`` (LIFO plunging), or
            ``"hybrid"`` (plunge depth-first until the first feasible incumbent
            is found, then switch to best-first).
        branching_rule: Rule for picking a fractional integer variable in
            original space: ``"most_fractional"`` (closest to 0.5) or
            ``"first_fractional"`` (lowest variable index).
        branch_mov_first: If True, prefer branching on fractional integer
            master-only variables (MOVs) before block integer variables.
        max_nodes: Maximum number of branch-and-bound nodes to explore (>= 1).
        timelimit: Wall-clock time limit in seconds (> 0).
        mip_gap_tol: Relative global MIP optimality gap tolerance in percent
            (>= 0).
        abs_gap_tol: Absolute global optimality gap tolerance (>= 0).
        int_tol: Feasibility tolerance for testing whether an integer variable
            is integral (> 0).
        heuristic_freq: Frequency (in explored nodes) to invoke primal recovery
            heuristics on fractional nodes (0 disables periodic heuristics).
            When > 0, heuristics run at the root node (node 1) and every
            ``heuristic_freq`` nodes thereafter.
        reuse_columns: Whether to reuse compatible columns from the global
            column pool to warm-start child nodes.
        max_pool_size: Optional hard cap on the number of sparse columns kept
            in the global column pool (>= 1, or ``None`` for unlimited). When
            the cap is reached, the oldest columns are evicted to keep RAM
            strictly bounded.
        max_open_nodes: Optional soft threshold on open tree nodes (>= 1, or
            ``None`` to disable). When exceeded under ``"best_first"`` or
            ``"hybrid"``, the search temporarily plunges depth-first to drain
            memory and find incumbents.
        verbose: Whether to print per-node Branch-and-Price progress logs.
    """

    dw: DWConfig = field(default_factory=DWConfig)
    node_selection: BnPNodeSelection = "hybrid"
    branching_rule: BnPBranchingRule = "most_fractional"
    branch_mov_first: bool = True
    max_nodes: int = 1000
    timelimit: float = 600.0
    mip_gap_tol: float = 1e-4
    abs_gap_tol: float = 1e-6
    int_tol: float = 1e-5
    heuristic_freq: int = 5
    reuse_columns: bool = True
    max_pool_size: int | None = 50_000
    max_open_nodes: int | None = 2_000
    verbose: bool = False

    def __post_init__(self) -> None:
        if self.node_selection not in _VALID_BNP_NODE_SELECTIONS:
            raise ValueError(
                f"Unsupported node_selection {self.node_selection!r}. "
                f"Expected one of {sorted(_VALID_BNP_NODE_SELECTIONS)}."
            )
        if self.branching_rule not in _VALID_BNP_BRANCHING_RULES:
            raise ValueError(
                f"Unsupported branching_rule {self.branching_rule!r}. "
                f"Expected one of {sorted(_VALID_BNP_BRANCHING_RULES)}."
            )
        if self.max_nodes < 1:
            raise ValueError(f"max_nodes must be >= 1, got {self.max_nodes}.")
        if self.timelimit <= 0.0:
            raise ValueError(f"timelimit must be > 0, got {self.timelimit}.")
        if self.mip_gap_tol < 0.0:
            raise ValueError(
                f"mip_gap_tol must be >= 0, got {self.mip_gap_tol}."
            )
        if self.abs_gap_tol < 0.0:
            raise ValueError(
                f"abs_gap_tol must be >= 0, got {self.abs_gap_tol}."
            )
        if self.int_tol <= 0.0:
            raise ValueError(f"int_tol must be > 0, got {self.int_tol}.")
        if self.heuristic_freq < 0:
            raise ValueError(
                f"heuristic_freq must be >= 0, got {self.heuristic_freq}."
            )
        if self.max_pool_size is not None and self.max_pool_size < 1:
            raise ValueError(
                f"max_pool_size must be >= 1, got {self.max_pool_size}."
            )
        if self.max_open_nodes is not None and self.max_open_nodes < 1:
            raise ValueError(
                f"max_open_nodes must be >= 1, got {self.max_open_nodes}."
            )

    def replace(self, **kwargs: object) -> BranchAndPriceConfig:
        """Returns a copy of this configuration with selected fields updated."""
        return replace(self, **kwargs)
