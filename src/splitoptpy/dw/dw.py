"""Dantzig-Wolfe Decomposition algorithm manager."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp

from splitoptpy.config import DWConfig
from splitoptpy.dw.bundle import ProximalBundleMaster
from splitoptpy.dw.master import MasterProblem
from splitoptpy.dw.record import DWRecord, ProposalPQ
from splitoptpy.dw.subproblems import Subproblems
from splitoptpy.heuristics import (
    PrimalHeuristicResult,
    recover_primal_by_repricing,
)
from splitoptpy.optim import Proposal, Solution, SolveStatus
from splitoptpy.problem_class import DWProblem


class InfeasibleProblemError(ValueError):
    """Raised when Dantzig-Wolfe certifies that a problem is infeasible."""


@dataclass(slots=True)
class DWResult:
    """Summary returned by ``DantzigWolfe.solve()``.

    Attributes:
        status: Final optimization status (``OPTIMAL``, ``INFEASIBLE``, etc.).
        objval: Final master objective value (including ``obj_offset``).
        dual_bound: Best valid Lagrangian lower bound achieved in Phase II.
        rmp_gap: Final relative gap between RMP objective and dual bound (%).
        iterations: Number of master iterations executed.
        x: Reconstructed primal solution in ``var_names`` order.
        var_names: Original variable names aligned with ``x``.
        primal_objvals: Per-iteration Phase II primal objective trajectory.
        dual_bounds: Per-iteration Phase II dual bound trajectory.
        master_runtime: Cumulative solver time spent in the master (seconds).
        subproblem_runtime: Cumulative solver time across subproblems (seconds).
    """

    status: SolveStatus
    objval: float
    dual_bound: float
    rmp_gap: float
    iterations: int
    x: np.ndarray
    var_names: tuple[str, ...]
    primal_objvals: list[float]
    dual_bounds: list[float]
    master_runtime: float
    subproblem_runtime: float

    def to_dataframe(self) -> pd.DataFrame:
        """Returns the reconstructed primal solution as a Pandas DataFrame."""
        df = pd.DataFrame({"value": self.x}, index=pd.Index(self.var_names))
        df.index.name = "name"
        return df


class DantzigWolfe:
    """Dantzig-Wolfe Decomposition solver with optional dual stabilization.

    Example:
        ```python
        config = DWConfig(max_iter=100, stabilization_alpha=0.2)
        with DantzigWolfe(config) as dw:
            dw.fit(dw_problem)
            result = dw.solve()
        ```
    """

    def __init__(self, config: DWConfig | None = None) -> None:
        """Initializes the Dantzig-Wolfe manager.

        Args:
            config: Algorithm and solver configuration. Defaults to
                ``DWConfig()`` (HiGHS backend).
        """
        self.config: DWConfig = config if config is not None else DWConfig()

        self.master_problem: MasterProblem | None = None
        self.bundle_master: ProximalBundleMaster | None = None
        self.subproblems: Subproblems | None = None
        self.record: DWRecord | None = None

        self._dw_problem: DWProblem | None = None
        self._obj_offset: float = 0.0
        self._block_var_offsets: list[tuple[int, int]] = []
        self._var_names: tuple[str, ...] = ()
        self._a_mov_t: sp.csr_matrix | None = None
        self._owns_master: bool = True
        self._owns_subproblems: bool = True
        self._init_duals: np.ndarray | None = None
        self.last_lambdas: np.ndarray | None = None

        self.phase: int = 1
        self.dw_iter: int = 0
        self.rmp_gap: float = np.inf
        self.dual_bound: float = -np.inf
        self.incre_improve: float = np.inf
        self.solve_as_binary: bool = False

    def fit(
        self,
        dw_problem: DWProblem,
        *,
        master_problem: MasterProblem | None = None,
        subproblems: Subproblems | None = None,
        seed_proposals: Sequence[tuple[Proposal, ProposalPQ]] | None = None,
        init_duals: np.ndarray | None = None,
    ) -> DantzigWolfe:
        """Builds master and subproblem solvers and runs initial iteration 0.

        Args:
            dw_problem: Sparse decomposed problem.
            master_problem: Optional externally-owned ``MasterProblem`` whose
                row/MOV LP skeleton is reused across nodes (e.g., in
                Branch-and-Price after ``reset_betas()``). When supplied,
                ``close()`` leaves it open for the caller to manage.
            subproblems: Optional externally-owned ``Subproblems`` collection
                to reuse across nodes (e.g., in Branch-and-Price). When
                supplied, ``close()`` leaves these subproblems open for the
                caller to manage.
            seed_proposals: Optional pre-projected ``(Proposal, ProposalPQ)``
                pairs from a parent/global column pool to warm-start the RMP.
                Blocks that receive at least one extreme-point seed skip their
                initial iteration-0 subproblem solve.
            init_duals: Optional initial master dual vector used to warm-start
                Wentges stabilization or the proximal bundle center.

        Returns:
            ``self`` for convenient method chaining.
        """
        self.close()
        self._dw_problem = dw_problem
        self._obj_offset = dw_problem.obj_offset
        self._var_names = dw_problem.var_names
        self._owns_master = master_problem is None
        self._owns_subproblems = subproblems is None
        self._init_duals = (
            self._project_master_duals(init_duals)
            if init_duals is not None
            else None
        )
        self.last_lambdas = None
        # Pre-transpose A_mov once to evaluate exact MOV Lagrangian dual terms
        # during Wentges-stabilized pricing iterations in O(nnz).
        self._a_mov_t = (
            dw_problem.master.A_mov.T.tocsr()
            if dw_problem.master.has_mov
            else None
        )

        offsets: list[tuple[int, int]] = []
        cursor = 0
        for block in dw_problem.blocks:
            offsets.append((cursor, cursor + block.num_vars))
            cursor += block.num_vars
        self._block_var_offsets = offsets

        self.record = DWRecord(
            n_subproblems=dw_problem.n_subproblems,
            master_size=dw_problem.master_size,
            verbose=self.config.verbose,
        )
        if master_problem is not None:
            self.master_problem = master_problem
        else:
            self.master_problem = MasterProblem.from_dw_problem(
                dw_problem, config=self.config.master
            )
        self.bundle_master = (
            ProximalBundleMaster.from_dw_problem(dw_problem, config=self.config)
            if self.config.master_method == "bundle"
            else None
        )
        if self.bundle_master is not None and self._init_duals is not None:
            self.bundle_master.set_center(self._init_duals)

        if subproblems is not None:
            self.subproblems = subproblems
        else:
            self.subproblems = Subproblems.from_dw_problem(
                dw_problem,
                config=self.config.subproblem,
                relax=self.config.relax_subproblems,
                parallel=self.config.parallel_subproblems,
                max_workers=self.config.max_workers,
            )

        self.phase = 1
        self.dw_iter = 0
        self.rmp_gap = np.inf
        self.dual_bound = -np.inf
        self.incre_improve = np.inf
        self.solve_as_binary = False

        if self.config.verbose:
            print("\n==== DW ITER 0 (Initial Subproblem Proposals) ====")

        # Stage any warm-start columns from a parent/global pool using unique
        # negative dw_iter tags so they never collide with iterations 0, 1, ...
        seeded_point_blocks: set[int] = set()
        if seed_proposals:
            for seed_idx, (prop, pq) in enumerate(seed_proposals):
                tag = -(seed_idx + 1)
                tagged_prop = Proposal(
                    x=prop.x,
                    objval=prop.objval,
                    is_ray=prop.is_ray,
                    dw_iter=tag,
                    block_id=prop.block_id,
                )
                tagged_pq = ProposalPQ(
                    obj_coeff=pq.obj_coeff,
                    row_indices=pq.row_indices,
                    row_values=pq.row_values,
                    dw_iter=tag,
                    block_id=pq.block_id,
                    is_ray=pq.is_ray,
                )
                if (
                    self.record.add_seeded_proposal(tagged_prop, tagged_pq)
                    and not prop.is_ray
                ):
                    seeded_point_blocks.add(prop.block_id)

        missing_blocks = [
            b
            for b in range(dw_problem.n_subproblems)
            if b not in seeded_point_blocks
        ]

        if not missing_blocks:
            return self

        if self._owns_subproblems and len(missing_blocks) == (
            dw_problem.n_subproblems
        ):
            init_solutions = self.subproblems.solve_initial()
            solved_subps = self.subproblems.items
        else:
            # Persistent subproblems may hold leftover dual objectives from a
            # previous node; solve_initial_subset resets each block to block.c.
            init_solutions = self.subproblems.solve_initial_subset(
                missing_blocks
            )
            solved_subps = [self.subproblems.items[b] for b in missing_blocks]

        init_all_bounded = len(missing_blocks) == dw_problem.n_subproblems
        init_subp_db = 0.0
        for subp, sol in zip(solved_subps, init_solutions, strict=True):
            if sol.status == SolveStatus.INFEASIBLE:
                raise InfeasibleProblemError(
                    f"Subproblem {subp.block_id} is infeasible; original "
                    "problem is infeasible."
                )
            proposal = Proposal.from_solution(
                sol, dw_iter=0, block_id=subp.block_id
            )
            obj_coeff, q_master = subp.project_to_master(proposal.x)
            self.record.add_proposal(proposal, obj_coeff, q_master, force=True)

            block_db = (
                sol.dual_bound if sol.dual_bound is not None else sol.objval
            )
            if sol.is_ray or block_db is None or not np.isfinite(block_db):
                init_all_bounded = False
            else:
                init_subp_db += float(block_db)

        # Seed initial dual bound L(0) for the proximal bundle master when
        # all blocks were solved at pi = 0 (unwarm-started fit).
        if (
            self.bundle_master is not None
            and init_all_bounded
            and self._init_duals is None
        ):
            zeros_pi = np.zeros(dw_problem.master_size, dtype=np.float64)
            init_lb = self._compute_dual_bound(
                used_exact_duals=False,
                total_objval=0.0,
                pricing_lambdas=zeros_pi,
                alphas_exact=np.zeros(
                    dw_problem.n_subproblems, dtype=np.float64
                ),
                total_subp_dual_bound=init_subp_db,
            )
            if init_lb is not None and np.isfinite(init_lb):
                self.bundle_master.best_dual = init_lb
                self.bundle_master.prev_dual = init_lb

        return self

    def _require_fitted(self) -> tuple[MasterProblem, Subproblems, DWRecord]:
        if (
            self.master_problem is None
            or self.subproblems is None
            or self.record is None
        ):
            raise RuntimeError("Call fit(dw_problem) before solve().")
        return self.master_problem, self.subproblems, self.record

    def _project_master_duals(self, lambdas: np.ndarray) -> np.ndarray:
        """Clamps master duals to exact LP sign feasibility for safety.

        Under minimization with canonical LP dual conventions, ``<=`` rows have
        ``lambda <= 0``, ``>=`` rows have ``lambda >= 0``, and ``=`` rows are
        free. Clamping removes tiny floating-point sign noise after convex
        combinations so stabilized Lagrangian dual bounds remain strictly valid.
        """
        assert self._dw_problem is not None
        senses = self._dw_problem.master.senses
        proj = np.asarray(lambdas, dtype=np.float64).copy()
        proj[senses == "L"] = np.minimum(proj[senses == "L"], 0.0)
        proj[senses == "G"] = np.maximum(proj[senses == "G"], 0.0)
        return proj

    def _compute_mov_dual_term(self, lambdas: np.ndarray) -> float:
        """Evaluates ``min_{lb <= y <= ub} (c_mov - A_mov^T lam)^T y``.

        Used to compute a valid Lagrangian lower bound at any sign-feasible
        stabilized dual vector ``lambdas``. Returns ``-np.inf`` if an unbounded
        master-only variable has a dual-infeasible reduced cost.
        """
        assert self._dw_problem is not None
        m_data = self._dw_problem.master
        if not m_data.has_mov:
            return 0.0
        assert self._a_mov_t is not None

        reduced = m_data.c_mov - np.asarray(
            self._a_mov_t @ lambdas, dtype=np.float64
        )
        tol = 1e-9
        mov_term = 0.0

        pos = reduced > tol
        if np.any(pos):
            lb_pos = m_data.lb_mov[pos]
            if not np.all(np.isfinite(lb_pos)):
                return -np.inf
            mov_term += float(reduced[pos] @ lb_pos)

        neg = reduced < -tol
        if np.any(neg):
            ub_neg = m_data.ub_mov[neg]
            if not np.all(np.isfinite(ub_neg)):
                return -np.inf
            mov_term += float(reduced[neg] @ ub_neg)

        return mov_term

    def _compute_dual_bound(
        self,
        used_exact_duals: bool,
        total_objval: float,
        pricing_lambdas: np.ndarray,
        alphas_exact: np.ndarray,
        total_subp_dual_bound: float | None,
    ) -> float | None:
        """Computes a certified Lagrangian lower bound from pricing solves.

        Uses the subproblem MIP dual bounds (``Solution.dual_bound``) rather
        than primal incumbents so the bound remains mathematically valid even
        when MIP subproblems terminate with ``mipgap > 0`` or ``TIME_LIMIT``.

        Args:
            used_exact_duals: True when subproblems were priced using the
                current RMP's exact optimal duals.
            total_objval: Current RMP primal objective (including
                ``obj_offset``).
            pricing_lambdas: Dual vector actually passed to the pricing
                subproblems.
            alphas_exact: Exact RMP convexity-constraint duals.
            total_subp_dual_bound: Sum of certified subproblem lower bounds
                across all blocks, or ``None`` if any block returned an extreme
                ray or lacked a finite dual bound.

        Returns:
            Certified Lagrangian lower bound, or ``None`` if unavailable.
        """
        if total_subp_dual_bound is None:
            return None

        if used_exact_duals:
            # By LP strong duality on the RMP (including any MOV bound duals):
            #   L(lam) = total_objval + sum_j (z_j*(lam) - alpha_j).
            return (
                total_objval
                + total_subp_dual_bound
                - float(np.sum(alphas_exact))
            )

        # For Wentges-stabilized duals lam_tilde, evaluate L(lam_tilde)
        # directly using rhs^T lam_tilde + MOV closed-form dual + subp bounds.
        assert self._dw_problem is not None
        mov_term = self._compute_mov_dual_term(pricing_lambdas)
        if not np.isfinite(mov_term):
            return None
        return (
            self._obj_offset
            + float(pricing_lambdas @ self._dw_problem.master.rhs)
            + mov_term
            + total_subp_dual_bound
        )

    def _stage_pricing_solutions(
        self,
        dw_iter: int,
        phase: int,
        solutions: list[Solution],
        lambdas_exact: np.ndarray,
        alphas_exact: np.ndarray,
        store_non_entering: bool = False,
    ) -> tuple[int, float | None]:
        """Evaluates pricing solutions against exact RMP duals and stages cols.

        Args:
            dw_iter: Current Dantzig-Wolfe iteration.
            phase: Current DW phase (1 = Farkas, 2 = reduced cost).
            solutions: Subproblem solutions aligned with ``subproblems.items``.
            lambdas_exact: Exact RMP master-constraint duals (or Farkas duals).
            alphas_exact: Exact RMP convexity duals (or Farkas duals).
            store_non_entering: If True and ``pool_pricing`` is enabled, record
                unique non-entering Phase II proposals into the master's
                inactive pool so future iterations can restore them for free.

        Returns:
            Tuple ``(num_added, total_subp_dual_bound)``.
            ``total_subp_dual_bound`` is the sum of certified subproblem lower
            bounds ``sol.dual_bound`` across all blocks when in Phase II and
            every subproblem is bounded with a finite dual bound; otherwise
            ``None``.
        """
        master, subproblems, record = self._require_fitted()
        rc_tol = self.config.rc_tol
        num_added = 0
        total_subp_dual_bound = 0.0
        all_bounded = True

        for subp, sol in zip(subproblems.items, solutions, strict=True):
            if sol.status == SolveStatus.INFEASIBLE:
                raise InfeasibleProblemError(
                    f"Subproblem {subp.block_id} is infeasible; original "
                    "problem is infeasible."
                )

            # Accumulate certified subproblem lower bound for Phase II. Using
            # sol.dual_bound (MIP ObjBound) guarantees validity even when
            # subproblem.mipgap > 0 or a subproblem hits TIME_LIMIT.
            if phase == 2:
                block_db = (
                    sol.dual_bound if sol.dual_bound is not None else sol.objval
                )
                if sol.is_ray or block_db is None or not np.isfinite(block_db):
                    all_bounded = False
                else:
                    total_subp_dual_bound += float(block_db)

            if sol.x is None:
                all_bounded = False
                continue

            obj_coeff, q_master = subp.project_to_master(sol.x)

            if phase == 1:
                # Farkas condition: f_master^T q + f_conv * (1 if pt) < 0.
                farkas_rc = float(lambdas_exact @ q_master)
                if not sol.is_ray:
                    farkas_rc += float(alphas_exact[subp.block_id])
                if farkas_rc < -rc_tol:
                    prop = Proposal.from_solution(sol, dw_iter, subp.block_id)
                    if record.add_proposal(prop, obj_coeff, q_master):
                        num_added += 1
            else:
                if sol.is_ray:
                    all_bounded = False
                    ray_rc = obj_coeff - float(lambdas_exact @ q_master)
                    if ray_rc < -rc_tol:
                        prop = Proposal.from_solution(
                            sol, dw_iter, subp.block_id
                        )
                        if record.add_proposal(prop, obj_coeff, q_master):
                            num_added += 1
                else:
                    # Column entry is always checked against exact RMP duals
                    # using the actual incumbent proposal x.
                    rc = (
                        obj_coeff
                        - float(lambdas_exact @ q_master)
                        - float(alphas_exact[subp.block_id])
                    )
                    if rc < -rc_tol:
                        prop = Proposal.from_solution(
                            sol, dw_iter, subp.block_id
                        )
                        if record.add_proposal(prop, obj_coeff, q_master):
                            num_added += 1
                    elif store_non_entering and self.config.pool_pricing:
                        # Cache unique stabilized/non-entering proposals in the
                        # inactive pool so future duals can restore them at
                        # zero subproblem solve cost.
                        prop = Proposal.from_solution(
                            sol, dw_iter, subp.block_id
                        )
                        if record.add_proposal(prop, obj_coeff, q_master):
                            pq: ProposalPQ = record.pending_pqs.pop()
                            master.add_inactive_column(pq)

        return num_added, (
            total_subp_dual_bound if (phase == 2 and all_bounded) else None
        )

    def _stage_bundle_solutions(
        self,
        dw_iter: int,
        solutions: list[Solution],
        trial_lambdas: np.ndarray,
        trial_alphas: np.ndarray,
        center_pi: np.ndarray,
    ) -> tuple[int, float | None, float | None]:
        """Evaluates bundle-priced subproblem solutions and stages new cuts.

        Adds any proposal whose dual cut is violated at ``(trial_alphas,
        trial_lambdas)`` (or any unbounded ray with negative reduced cost) and
        accumulates both the certified subproblem dual bound sum and the
        cut-evaluation sum at ``center_pi`` needed for Kiwiel linearization
        error.

        Returns:
            Tuple ``(num_added, total_subp_dual_bound, center_cut_sum)``.
        """
        _, subproblems, record = self._require_fitted()
        rc_tol = self.config.rc_tol
        num_added = 0
        total_subp_db = 0.0
        center_cut_sum = 0.0
        all_bounded = True

        for subp, sol in zip(subproblems.items, solutions, strict=True):
            if sol.status == SolveStatus.INFEASIBLE:
                raise InfeasibleProblemError(
                    f"Subproblem {subp.block_id} is infeasible; original "
                    "problem is infeasible."
                )

            block_db = (
                sol.dual_bound if sol.dual_bound is not None else sol.objval
            )
            if sol.is_ray or block_db is None or not np.isfinite(block_db):
                all_bounded = False
            else:
                total_subp_db += float(block_db)

            if sol.x is None:
                all_bounded = False
                continue

            obj_coeff, q_master = subp.project_to_master(sol.x)

            if sol.is_ray:
                all_bounded = False
                # Dual ray cut: q^T pi <= p is violated when q^T pi > p + tol.
                ray_rc = obj_coeff - float(trial_lambdas @ q_master)
                if ray_rc < -rc_tol:
                    prop = Proposal.from_solution(sol, dw_iter, subp.block_id)
                    if record.add_proposal(prop, obj_coeff, q_master):
                        num_added += 1
            else:
                center_cut_sum += obj_coeff - float(center_pi @ q_master)
                # Dual point cut: alpha_s + q^T pi <= p is violated when
                # p - q^T pi - alpha_s < -rc_tol.
                rc = (
                    obj_coeff
                    - float(trial_lambdas @ q_master)
                    - float(trial_alphas[subp.block_id])
                )
                if rc < -rc_tol:
                    prop = Proposal.from_solution(sol, dw_iter, subp.block_id)
                    if record.add_proposal(prop, obj_coeff, q_master):
                        num_added += 1

        if all_bounded:
            return num_added, total_subp_db, center_cut_sum
        return num_added, None, None

    def _solve_bundle(self) -> DWResult:
        """Executes single-phase Dantzig-Wolfe with Proximal Bundle Dual QP."""
        master, subproblems, record = self._require_fitted()
        assert self.bundle_master is not None
        assert self._dw_problem is not None
        bundle = self.bundle_master
        cfg = self.config

        prev_objval: float | None = None
        rmp_gap = np.inf
        incre_improve = np.inf
        stall_count = 0
        final_status = SolveStatus.OPTIMAL
        self.phase = 1

        # Stage initial iteration-0 proposals into both dual QP and primal RMP.
        if record.pending_pqs:
            bundle.add_cuts(record.pending_pqs)
            master.add_columns(record.pending_pqs)

        for dw_iter in range(1, cfg.max_iter + 1):
            self.dw_iter = dw_iter
            if cfg.verbose:
                print(
                    f"\n==== DW BUNDLE ITER {dw_iter} "
                    f"(u={bundle.weight:.4g}) ===="
                )

            # Step 1: Solve primal RMP LP to obtain primal objective/incumbent.
            master_sol = master.solve()
            if master_sol.status == SolveStatus.TIME_LIMIT:
                final_status = SolveStatus.TIME_LIMIT
                break

            primal_feasible = master_sol.status == SolveStatus.OPTIMAL
            if primal_feasible:
                self.phase = 2
                assert master.objval is not None
                total_objval = master.objval + self._obj_offset
                record.add_primal_objval(total_objval)

                if prev_objval is not None:
                    denom = max(abs(total_objval), 1e-10)
                    incre_improve = (
                        abs(total_objval - prev_objval) / denom * 100.0
                    )
                    if (
                        cfg.improve_tol >= 0.0
                        and incre_improve <= cfg.improve_tol
                    ):
                        stall_count += 1
                        if stall_count >= cfg.improve_patience:
                            if cfg.verbose:
                                print(
                                    "Terminate DW Bundle: Incremental "
                                    f"improvement {incre_improve:.4f}% <= "
                                    f"{cfg.improve_tol}% for {stall_count} "
                                    "consecutive iteration(s)."
                                )
                            break
                    else:
                        stall_count = 0
                prev_objval = total_objval

                if np.isfinite(bundle.best_dual):
                    gap_denom = max(
                        abs(total_objval), abs(bundle.best_dual), 1e-10
                    )
                    rmp_gap = (
                        max(0.0, total_objval - bundle.best_dual)
                        / gap_denom
                        * 100.0
                    )
                    if rmp_gap <= cfg.rmp_gap_tol:
                        if cfg.verbose:
                            print(
                                f"Terminate DW Bundle: RMPGap {rmp_gap:.4f}% "
                                f"<= {cfg.rmp_gap_tol}%"
                            )
                        break
            else:
                total_objval = np.inf

            if dw_iter == cfg.max_iter:
                if cfg.verbose:
                    print(
                        f"Terminate DW Bundle: Reached max_iter={cfg.max_iter}."
                    )
                break

            # Step 2: Solve proximal bundle dual QP for trial duals (pi, alpha).
            b_sol = bundle.solve()
            if b_sol.status == SolveStatus.TIME_LIMIT:
                final_status = SolveStatus.TIME_LIMIT
                break

            # Step 3: Price subproblems at trial duals pi^k.
            solutions = subproblems.update_and_solve(2, b_sol.lambdas)
            added, total_subp_db, center_cut_sum = self._stage_bundle_solutions(
                dw_iter=dw_iter,
                solutions=solutions,
                trial_lambdas=b_sol.lambdas,
                trial_alphas=b_sol.alphas,
                center_pi=bundle.center_pi,
            )

            dual_cert = self._compute_dual_bound(
                used_exact_duals=False,
                total_objval=total_objval if primal_feasible else 0.0,
                pricing_lambdas=b_sol.lambdas,
                alphas_exact=b_sol.alphas,
                total_subp_dual_bound=total_subp_db,
            )

            # Linearization error of the newly generated cuts at center_pi.
            lin_err = 0.0
            if center_cut_sum is not None and np.isfinite(bundle.best_dual):
                mov_center = self._compute_mov_dual_term(bundle.center_pi)
                if np.isfinite(mov_center):
                    cut_at_center = (
                        self._obj_offset
                        + float(bundle.center_pi @ self._dw_problem.master.rhs)
                        + mov_center
                        + center_cut_sum
                    )
                    lin_err = max(0.0, cut_at_center - bundle.best_dual)

            # Step 4: Kiwiel serious/null test & adaptive weight update.
            is_serious = bundle.update_model(
                bundle_sol=b_sol,
                dual_cert=dual_cert,
                lin_err=lin_err,
                primal_feasible=primal_feasible,
            )

            if np.isfinite(bundle.best_dual):
                record.add_dual_bound(bundle.best_dual)

            if primal_feasible and np.isfinite(bundle.best_dual):
                gap_denom = max(abs(total_objval), abs(bundle.best_dual), 1e-10)
                rmp_gap = (
                    max(0.0, total_objval - bundle.best_dual)
                    / gap_denom
                    * 100.0
                )

            if cfg.verbose:
                step_tag = "SERIOUS" if is_serious else "null   "
                pr_str = (
                    f"{total_objval:.6f}" if primal_feasible else "infeasible"
                )
                db_str = (
                    f"{bundle.best_dual:.6f}"
                    if np.isfinite(bundle.best_dual)
                    else "-inf"
                )
                print(
                    f"DW Bundle [{step_tag}]: RMP={pr_str}, "
                    f"DualLB={db_str}, ModelUB={b_sol.model_val:.6f}, "
                    f"RMPGap={rmp_gap:.4f}%, +{added} cols"
                )

            # Step 5: Termination & infeasibility verification checks.
            if primal_feasible and rmp_gap <= cfg.rmp_gap_tol:
                break

            if (
                primal_feasible
                and added == 0
                and b_sol.predicted_ascent <= cfg.bundle_min_increase
            ):
                break

            # When primal RMP is still infeasible and bundle pricing stalls or
            # hits the artificial dual cap, run a 1-shot Farkas check to either
            # inject feasibility-improving columns or certify infeasibility.
            if not primal_feasible and (
                added == 0 or b_sol.hit_dual_cap or bundle.nstalls >= 3
            ):
                f_lam, f_alpha = master.get_duals()
                f_sols = subproblems.update_and_solve(1, f_lam)
                f_added, _ = self._stage_pricing_solutions(
                    dw_iter, 1, f_sols, f_lam, f_alpha
                )
                if f_added == 0:
                    raise InfeasibleProblemError(
                        "Master problem is infeasible and no Farkas-improving "
                        "proposal exists; the original problem is infeasible."
                    )
                added += f_added

            if bundle.nstalls >= cfg.bundle_max_stalls:
                if cfg.verbose:
                    print(
                        "Terminate DW Bundle: Reached max stalls "
                        f"({cfg.bundle_max_stalls})."
                    )
                break

            # Step 6: Sync newly staged proposals into dual QP and primal RMP.
            if record.pending_pqs:
                bundle.add_cuts(record.pending_pqs)
                master.add_columns(record.pending_pqs)

        # If columns were staged on the final iteration before exit, solve RMP
        # once more so master.objval and primal x reflect all generated cols.
        if record.pending_pqs:
            bundle.add_cuts(record.pending_pqs)
            master.add_columns(record.pending_pqs)
            final_msol = master.solve()
            if final_msol.status == SolveStatus.OPTIMAL:
                self.phase = 2

        if self.phase != 2:
            raise ValueError(
                f"Dantzig-Wolfe did not reach Phase II within "
                f"{cfg.max_iter} iterations."
            )

        best_dual_bound = bundle.best_dual
        assert master.objval is not None
        final_lp_obj = master.objval + self._obj_offset
        if np.isfinite(best_dual_bound):
            gap_denom = max(abs(final_lp_obj), abs(best_dual_bound), 1e-10)
            rmp_gap = (
                max(0.0, final_lp_obj - best_dual_bound) / gap_denom * 100.0
            )

        self.dual_bound = best_dual_bound
        self.rmp_gap = rmp_gap
        self.incre_improve = incre_improve
        self.last_lambdas = bundle.center_pi.copy()

        if cfg.recover_integer and final_status != SolveStatus.TIME_LIMIT:
            self.reoptimize_with_binary_weights()

        if master.objval is not None:
            x_vec = self._reconstruct_primal()
            final_objval = master.objval + self._obj_offset
        elif prev_objval is not None:
            x_vec = self._reconstruct_primal()
            final_objval = prev_objval
        else:
            x_vec = np.zeros(len(self._var_names), dtype=np.float64)
            final_objval = np.inf
        master_time, subp_time = self.get_stats(mode="runtime")

        return DWResult(
            status=final_status,
            objval=final_objval,
            dual_bound=best_dual_bound,
            rmp_gap=rmp_gap,
            iterations=self.dw_iter,
            x=x_vec,
            var_names=self._var_names,
            primal_objvals=list(record.primal_objvals),
            dual_bounds=list(record.dual_bounds),
            master_runtime=float(master_time),
            subproblem_runtime=float(subp_time),
        )

    def solve(self) -> DWResult:
        """Executes the Dantzig-Wolfe column generation loop.

        Dispatches to single-phase proximal bundle column generation when
        ``config.master_method == "bundle"``, or standard two-phase LP column
        generation with optional Wentges dual smoothing when
        ``config.master_method == "simplex"``.

        Returns:
            ``DWResult`` containing the final status, objective, bounds,
            primal solution, and timing statistics.

        Raises:
            ValueError: If the problem is proven infeasible or never enters
                Phase II within ``config.max_iter`` iterations.
        """
        master, subproblems, record = self._require_fitted()
        if self.config.master_method == "bundle":
            return self._solve_bundle()
        cfg = self.config

        prev_objval: float | None = None
        best_dual_bound = -np.inf
        incumbent_lambdas: np.ndarray | None = (
            self._init_duals.copy() if self._init_duals is not None else None
        )
        last_exact_lambdas: np.ndarray | None = None
        rmp_gap = np.inf
        incre_improve = np.inf
        stall_count = 0
        final_status = SolveStatus.OPTIMAL

        for dw_iter in range(1, cfg.max_iter + 1):
            self.dw_iter = dw_iter
            if cfg.verbose:
                print(f"\n==== DW ITER {dw_iter} (Phase {self.phase}) ====")

            master.add_columns(record.pending_pqs)
            master_sol = master.solve()
            self.phase = master.phase

            if master_sol.status == SolveStatus.TIME_LIMIT:
                final_status = SolveStatus.TIME_LIMIT
                break

            lambdas, alphas = master.get_duals()
            if self.phase == 2:
                last_exact_lambdas = lambdas

            if self.phase == 1:
                if dw_iter == cfg.max_iter:
                    break
                if cfg.pool_pricing and master.inactive_columns:
                    restored = master.restore_columns(
                        1, lambdas, alphas, rc_tol=cfg.rc_tol
                    )
                    if restored > 0:
                        continue
                solutions = subproblems.update_and_solve(1, lambdas)
                added, _ = self._stage_pricing_solutions(
                    dw_iter, 1, solutions, lambdas, alphas
                )
                if added == 0:
                    raise InfeasibleProblemError(
                        "Master problem is infeasible and no Farkas-improving "
                        "proposal exists; the original problem is infeasible."
                    )
                continue

            # Phase II: master is optimal.
            assert master.objval is not None
            raw_objval = master.objval
            total_objval = raw_objval + self._obj_offset
            record.add_primal_objval(total_objval)

            if prev_objval is not None:
                denom = max(abs(total_objval), 1e-10)
                incre_improve = abs(total_objval - prev_objval) / denom * 100.0
                if cfg.improve_tol >= 0.0 and incre_improve <= cfg.improve_tol:
                    stall_count += 1
                    if stall_count >= cfg.improve_patience:
                        if cfg.verbose:
                            print(
                                "Terminate DW: Incremental improvement "
                                f"{incre_improve:.4f}% <= {cfg.improve_tol}% "
                                f"for {stall_count} consecutive iteration(s)."
                            )
                        break
                else:
                    stall_count = 0
            prev_objval = total_objval

            if dw_iter == cfg.max_iter:
                if cfg.verbose:
                    print(f"Terminate DW: Reached max_iter={cfg.max_iter}.")
                break

            # Column pool management: prune aged-out non-basic columns, then
            # try restoring negatively-priced inactive pool columns before
            # invoking the subproblem solvers.
            if cfg.col_age_limit is not None:
                master.reduce_columns(
                    age_limit=cfg.col_age_limit,
                    dual_bound=(
                        best_dual_bound
                        if np.isfinite(best_dual_bound)
                        else None
                    ),
                )
            if cfg.pool_pricing and master.inactive_columns:
                restored = master.restore_columns(
                    2, lambdas, alphas, rc_tol=cfg.rc_tol
                )
                if restored > 0:
                    if cfg.verbose:
                        print(
                            f"DW Pool: Restored {restored} inactive column(s)."
                        )
                    continue

            # Optional Wentges dual stabilization with serious-step center
            # updates and exact misprice fallback.
            used_exact_duals = True
            if cfg.stabilization_alpha > 0.0 and incumbent_lambdas is not None:
                pricing_lambdas = self._project_master_duals(
                    cfg.stabilization_alpha * incumbent_lambdas
                    + (1.0 - cfg.stabilization_alpha) * lambdas
                )
                used_exact_duals = False
            else:
                pricing_lambdas = lambdas

            solutions = subproblems.update_and_solve(2, pricing_lambdas)
            added, total_subp_db = self._stage_pricing_solutions(
                dw_iter,
                2,
                solutions,
                lambdas,
                alphas,
                store_non_entering=not used_exact_duals,
            )
            iter_dual_bound = self._compute_dual_bound(
                used_exact_duals=used_exact_duals,
                total_objval=total_objval,
                pricing_lambdas=pricing_lambdas,
                alphas_exact=alphas,
                total_subp_dual_bound=total_subp_db,
            )

            # Serious-step center update: advance incumbent_lambdas only when
            # the trial dual point strictly improves the certified Lagrangian
            # lower bound (or on initialization / unbounded-ray recovery).
            if incumbent_lambdas is None:
                incumbent_lambdas = lambdas.copy()
            if iter_dual_bound is not None:
                if iter_dual_bound > best_dual_bound + 1e-10:
                    best_dual_bound = iter_dual_bound
                    incumbent_lambdas = pricing_lambdas.copy()
            elif used_exact_duals:
                incumbent_lambdas = lambdas.copy()

            # Misprice fallback: if stabilized pricing yielded no entering
            # columns and the certified gap is still above tolerance, re-price
            # with exact RMP duals to certify optimality or find entering cols.
            gap_already_met = False
            if np.isfinite(best_dual_bound):
                gap_denom = max(abs(total_objval), abs(best_dual_bound), 1e-10)
                curr_gap = (
                    max(0.0, total_objval - best_dual_bound) / gap_denom * 100.0
                )
                gap_already_met = curr_gap <= cfg.rmp_gap_tol

            if not used_exact_duals and added == 0 and not gap_already_met:
                solutions = subproblems.update_and_solve(2, lambdas)
                added, total_subp_db = self._stage_pricing_solutions(
                    dw_iter, 2, solutions, lambdas, alphas
                )
                used_exact_duals = True
                exact_db = self._compute_dual_bound(
                    used_exact_duals=True,
                    total_objval=total_objval,
                    pricing_lambdas=lambdas,
                    alphas_exact=alphas,
                    total_subp_dual_bound=total_subp_db,
                )
                if exact_db is not None:
                    iter_dual_bound = exact_db
                    if exact_db > best_dual_bound + 1e-10:
                        best_dual_bound = exact_db
                        incumbent_lambdas = lambdas.copy()
                else:
                    incumbent_lambdas = lambdas.copy()

            if np.isfinite(best_dual_bound):
                record.add_dual_bound(best_dual_bound)

                gap_denom = max(abs(total_objval), abs(best_dual_bound), 1e-10)
                rmp_gap = (
                    max(0.0, total_objval - best_dual_bound) / gap_denom * 100.0
                )

                if cfg.verbose:
                    print(
                        f"DW Solve: RMP={total_objval:.6f}, "
                        f"DualLB={best_dual_bound:.6f}, "
                        f"RMPGap={rmp_gap:.4f}%"
                    )

                if rmp_gap <= cfg.rmp_gap_tol:
                    if cfg.verbose:
                        print(
                            f"Terminate DW: RMPGap {rmp_gap:.4f}% <= "
                            f"{cfg.rmp_gap_tol}%"
                        )
                    break

            if added == 0:
                if cfg.verbose:
                    print("Terminate DW: No column with negative reduced cost.")
                break

        if self.phase != 2:
            raise ValueError(
                f"Dantzig-Wolfe did not reach Phase II within "
                f"{cfg.max_iter} iterations."
            )

        self.dual_bound = best_dual_bound
        self.rmp_gap = rmp_gap
        self.incre_improve = incre_improve
        if last_exact_lambdas is not None:
            self.last_lambdas = last_exact_lambdas.copy()
        elif incumbent_lambdas is not None:
            self.last_lambdas = incumbent_lambdas.copy()

        if cfg.recover_integer and final_status != SolveStatus.TIME_LIMIT:
            self.reoptimize_with_binary_weights()

        if master.objval is not None:
            x_vec = self._reconstruct_primal()
            final_objval = master.objval + self._obj_offset
        elif prev_objval is not None:
            x_vec = self._reconstruct_primal()
            final_objval = prev_objval
        else:
            x_vec = np.zeros(len(self._var_names), dtype=np.float64)
            final_objval = np.inf
        master_time, subp_time = self.get_stats(mode="runtime")

        return DWResult(
            status=final_status,
            objval=final_objval,
            dual_bound=best_dual_bound,
            rmp_gap=rmp_gap,
            iterations=self.dw_iter,
            x=x_vec,
            var_names=self._var_names,
            primal_objvals=list(record.primal_objvals),
            dual_bounds=list(record.dual_bounds),
            master_runtime=float(master_time),
            subproblem_runtime=float(subp_time),
        )

    def _reconstruct_primal(self) -> np.ndarray:
        """Reconstructs the original-space primal vector directly."""
        master, _, record = self._require_fitted()
        primal = master.get_primal()

        total_block_vars = (
            self._block_var_offsets[-1][1] if self._block_var_offsets else 0
        )
        x_full = np.zeros(total_block_vars + master.num_mov, dtype=np.float64)

        for bc in master.beta_columns:
            weight = float(primal[bc.col_idx])
            if weight == 0.0:
                continue
            start, end = self._block_var_offsets[bc.block_id]
            prop = record.get_proposal(bc.block_id, bc.dw_iter)
            x_full[start:end] += weight * prop.x

        if master.num_mov > 0:
            x_full[total_block_vars:] = primal[: master.num_mov]

        return x_full

    def get_solution(self) -> tuple[float, pd.DataFrame]:
        """Returns ``(objval, solution_df)`` for the current master solution."""
        master, _, _ = self._require_fitted()
        if master.objval is None:
            raise RuntimeError("No optimal master solution is available.")
        x_vec = self._reconstruct_primal()
        df = pd.DataFrame({"value": x_vec}, index=pd.Index(self._var_names))
        df.index.name = "name"
        return master.objval + self._obj_offset, df

    def reoptimize_with_binary_weights(self) -> float | None:
        """Reoptimizes the RMP with binary proposal weights to recover MIP sol.

        Returns:
            Updated objective value (including ``obj_offset``), or ``None`` if
            infeasible/time-limited.
        """
        master, _, _ = self._require_fitted()
        self.solve_as_binary = True
        master.convert_betas_to_binary()
        sol = master.solve()
        if sol.objval is None:
            return None
        return sol.objval + self._obj_offset

    def reoptimize_with_rounded_weights(
        self, threshold: float = 0.5
    ) -> float | None:
        """Fixes the largest beta > threshold per block to 1 and reoptimizes.

        Args:
            threshold: Minimum fractional weight to round up to 1.0.

        Returns:
            Updated objective value (including ``obj_offset``), or ``None`` if
            infeasible/time-limited.
        """
        master, _, _ = self._require_fitted()
        self.solve_as_binary = True
        master.fix_rounded_betas(threshold=threshold)
        sol = master.solve()
        if sol.objval is None:
            return None
        return sol.objval + self._obj_offset

    def reoptimize_with_repricing_rounding(
        self,
        max_iter: int = 50,
        fallback_partial_mip: bool = True,
        timelimit: float = 10.0,
    ) -> PrimalHeuristicResult:
        """Recovers an integer primal via original-space rounding + re-pricing.

        Unlike ``reoptimize_with_binary_weights`` (which freezes the generated
        column pool), this heuristic rounds fractional integer variables in
        original variable space, pushes those fixings into the subproblems, and
        runs a fast LP column-generation pass to generate missing continuous
        completions (with an optional partial-fixing MIP fallback).

        Args:
            max_iter: Maximum CG iterations for the re-pricing pass.
            fallback_partial_mip: Whether to fall back to a partial-fixing
                sub-MIP if full rounding renders the problem infeasible.
            timelimit: Wall-clock time limit in seconds for fallback MIP solve.

        Returns:
            ``PrimalHeuristicResult`` containing the recovered integer primal
            solution if one was found.
        """
        self._require_fitted()
        assert self._dw_problem is not None
        x_ref = self._reconstruct_primal()
        return recover_primal_by_repricing(
            dw_problem=self._dw_problem,
            x_ref=x_ref,
            solver_config=self.config.master,
            max_iter=max_iter,
            fallback_partial_mip=fallback_partial_mip,
            timelimit=timelimit,
        )

    def get_runtimes_dict(self) -> dict[int | str, list[float]]:
        """Returns per-iteration runtimes keyed by block ID or 'master'."""
        master, subproblems, _ = self._require_fitted()
        runtimes: dict[int | str, list[float]] = {
            k: list(v) for k, v in subproblems.runtimes.items()
        }
        master_times = list(master.runtimes)
        if self.bundle_master is not None:
            master_times.extend(self.bundle_master.runtimes)
        runtimes["master"] = master_times
        return runtimes

    def get_itercounts_dict(self) -> dict[int | str, list[int]]:
        """Returns per-iteration simplex/QP counts by block ID or 'master'."""
        master, subproblems, _ = self._require_fitted()
        counts: dict[int | str, list[int]] = {
            k: list(v) for k, v in subproblems.itercounts.items()
        }
        master_counts = list(master.itercounts)
        if self.bundle_master is not None:
            master_counts.extend(self.bundle_master.itercounts)
        counts["master"] = master_counts
        return counts

    def get_stats(
        self, mode: Literal["runtime", "itercount"] = "runtime"
    ) -> tuple[float, float]:
        """Returns cumulative ``(master_total, subproblem_total)`` stats.

        Args:
            mode: Either ``"runtime"`` (seconds) or ``"itercount"``.

        Returns:
            Tuple ``(master_total, subproblem_total)``.
        """
        if mode == "runtime":
            stats = self.get_runtimes_dict()
        elif mode == "itercount":
            stats = self.get_itercounts_dict()
        else:
            raise ValueError(
                f"Unsupported mode {mode!r}. Expected 'runtime' or 'itercount'."
            )

        master_total = float(sum(stats["master"]))
        subp_total = float(
            sum(sum(v) for k, v in stats.items() if k != "master")
        )
        return master_total, subp_total

    def get_objvals(self) -> list[float]:
        """Returns the Phase II primal RMP objective trajectory."""
        _, _, record = self._require_fitted()
        return list(record.primal_objvals)

    def close(self) -> None:
        """Releases master, bundle dual, and subproblem solver resources."""
        if self.master_problem is not None:
            if self._owns_master:
                self.master_problem.close()
            self.master_problem = None
        if self.bundle_master is not None:
            self.bundle_master.close()
            self.bundle_master = None
        if self.subproblems is not None:
            if self._owns_subproblems:
                self.subproblems.close()
            self.subproblems = None

    def __enter__(self) -> DantzigWolfe:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
