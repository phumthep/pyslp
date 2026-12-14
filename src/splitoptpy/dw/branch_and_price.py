"""Original-space Branch-and-Price solver for block-angular MILPs.

Solves mixed-integer linear programs decomposed into a ``DWProblem`` to
certified global optimality by combining Dantzig-Wolfe column generation at
each tree node with branching directly on original integer/binary variables:

    x_j <= floor(x_bar_j)    and    x_j >= ceil(x_bar_j)

Because branching decisions tighten only variable bounds inside block
subproblems (or master-only variable columns in the RMP), the pricing problem
structure never changes and no custom branching constraints are injected into
the master LP/QP.

Memory-bounded architecture (designed for large block-angular instances):
  - Open tree nodes store only compact variable-bound deltas relative to the
    root problem (never full matrix copies or solver clones).
  - One persistent set of ``Subproblems`` backends and one persistent
    ``MasterProblem`` LP skeleton (keeping master rows, convexity rows, MOV
    columns, and the MOV simplex basis alive across nodes) are reused across
    the entire tree via in-place ``set_var_bounds()`` and ``reset_betas()``.
  - Per-node proximal bundle QP solvers (when ``master_method="bundle"``) are
    closed immediately after each node.
  - A sparse, deduplicated global column pool (capped by ``max_pool_size``)
    warm-starts child nodes with all bound-compatible extreme points and rays.
  - Optional depth-first plunging (``max_open_nodes``) prevents unbounded open
    tree growth on wide trees.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
import heapq
import time

import numpy as np
import pandas as pd

from splitoptpy.config import BranchAndPriceConfig, DWConfig
from splitoptpy.dw.dw import DantzigWolfe, DWResult, InfeasibleProblemError
from splitoptpy.dw.master import MasterProblem
from splitoptpy.dw.record import ProposalPQ
from splitoptpy.dw.subproblems import Subproblems
from splitoptpy.heuristics import (
    evaluate_objective,
    is_primal_feasible,
    recover_primal_by_repricing,
)
from splitoptpy.optim import Proposal, SolveStatus
from splitoptpy.problem_class import DWProblem, MasterData

# Maximum open-queue size for retaining parent dual warm-start vectors on child
# nodes. Above this threshold, children drop parent_duals to keep open-tree RAM
# strictly O(depth) even on masters with tens of thousands of rows.
_MAX_QUEUE_FOR_DUAL_WARMSTART = 256


@dataclass(slots=True)
class BranchAndPriceResult:
    """Summary returned by ``BranchAndPrice.solve()``.

    Attributes:
        status: Final global optimization status (``OPTIMAL``, ``INFEASIBLE``,
            ``TIME_LIMIT``, or ``OTHER`` when ``max_nodes`` is reached).
        objval: Best certified integer-feasible upper bound (including
            ``obj_offset``), or ``np.inf`` if no feasible incumbent was found.
        dual_bound: Certified global lower bound across the entire search tree
            (``np.inf`` when proven infeasible).
        mip_gap: Final relative MIP optimality gap in percent, or ``np.inf``
            when no finite incumbent/bound pair is available.
        x: Best integer-feasible primal solution vector in ``var_names`` order,
            or ``None`` if no feasible solution was found.
        var_names: Original variable names aligned with ``x``.
        nodes_explored: Number of branch-and-bound nodes solved.
        nodes_pruned: Number of nodes fathomed by bound, infeasibility, or
            integrality.
        columns_generated: Total unique columns stored in the global pool.
        runtime: Total wall-clock runtime in seconds.
    """

    status: SolveStatus
    objval: float
    dual_bound: float
    mip_gap: float
    x: np.ndarray | None
    var_names: tuple[str, ...]
    nodes_explored: int
    nodes_pruned: int
    columns_generated: int
    runtime: float

    def to_dataframe(self) -> pd.DataFrame:
        """Returns the best primal solution as a Pandas DataFrame.

        Raises:
            RuntimeError: If no feasible solution was found.
        """
        if self.x is None:
            raise RuntimeError("No feasible primal solution is available.")
        df = pd.DataFrame({"value": self.x}, index=pd.Index(self.var_names))
        df.index.name = "name"
        return df


@dataclass(slots=True)
class _BnPNode:
    """Memory-lightweight branch-and-bound tree node storing bound deltas."""

    node_id: int
    depth: int
    parent_lb: float
    # Sorted, deduplicated (block_id, local_var_idx, lb, ub) overrides.
    block_bounds: tuple[tuple[int, int, float, float], ...]
    # Sorted, deduplicated (mov_idx, lb, ub) overrides.
    mov_bounds: tuple[tuple[int, float, float], ...]
    parent_duals: np.ndarray | None = None


class _GlobalColumnPool:
    """Sparse, deduplicated, memory-capped pool of generated DW columns.

    Stores ``(Proposal, ProposalPQ)`` pairs per block using O(1) rounded-vector
    hashing. When ``max_pool_size`` is set, evicts the oldest columns in O(1)
    FIFO order so column memory stays strictly bounded across deep trees.
    """

    def __init__(
        self,
        n_subproblems: int,
        max_pool_size: int | None = 50_000,
        dedup_decimals: int = 8,
    ) -> None:
        self.n_subproblems = int(n_subproblems)
        self.max_pool_size = max_pool_size
        self._dedup_decimals = int(dedup_decimals)
        self._by_block: list[
            OrderedDict[tuple[bool, bytes], tuple[Proposal, ProposalPQ]]
        ] = [OrderedDict() for _ in range(self.n_subproblems)]
        self._fifo: deque[tuple[int, tuple[bool, bytes]]] = deque()
        self.total_unique_added: int = 0

    def _key(self, prop: Proposal) -> tuple[bool, bytes]:
        rounded = np.round(prop.x, decimals=self._dedup_decimals)
        rounded[rounded == 0.0] = 0.0
        return (prop.is_ray, rounded.tobytes())

    def add(self, prop: Proposal, pq: ProposalPQ) -> bool:
        """Inserts a unique ``(Proposal, ProposalPQ)`` into the global pool."""
        bid = prop.block_id
        key = self._key(prop)
        bucket = self._by_block[bid]
        if key in bucket:
            return False

        # Enforce hard pool cap via O(1) FIFO eviction before inserting.
        if self.max_pool_size is not None:
            while len(self._fifo) >= self.max_pool_size:
                old_bid, old_key = self._fifo.popleft()
                self._by_block[old_bid].pop(old_key, None)

        bucket[key] = (prop, pq)
        self._fifo.append((bid, key))
        self.total_unique_added += 1
        return True

    def filter_for_node(
        self,
        block_bounds_by_block: dict[int, list[tuple[int, float, float]]],
        tol: float = 1e-7,
    ) -> list[tuple[Proposal, ProposalPQ]]:
        """Returns all pooled columns compatible with a node's block bounds.

        Because child bounds are always subsets of root bounds, any block with
        no bound overrides at the current node can reuse 100% of its pooled
        columns directly without checking coordinates. For blocks with active
        overrides, only the overridden coordinates are checked.
        """
        valid: list[tuple[Proposal, ProposalPQ]] = []
        for bid, bucket in enumerate(self._by_block):
            if not bucket:
                continue
            overrides = block_bounds_by_block.get(bid)
            if not overrides:
                valid.extend(bucket.values())
                continue

            idx_arr = np.fromiter(
                (item[0] for item in overrides),
                dtype=np.int32,
                count=len(overrides),
            )
            lb_arr = np.fromiter(
                (item[1] for item in overrides),
                dtype=np.float64,
                count=len(overrides),
            )
            ub_arr = np.fromiter(
                (item[2] for item in overrides),
                dtype=np.float64,
                count=len(overrides),
            )
            fin_lb = np.isfinite(lb_arr)
            fin_ub = np.isfinite(ub_arr)

            for prop, pq in bucket.values():
                vals = prop.x[idx_arr]
                if prop.is_ray:
                    # An extreme ray r stays a valid recession direction iff
                    # r_i <= 0 whenever ub_i < +inf and r_i >= 0 whenever
                    # lb_i > -inf.
                    if (np.any(fin_ub) and np.any(vals[fin_ub] > tol)) or (
                        np.any(fin_lb) and np.any(vals[fin_lb] < -tol)
                    ):
                        continue
                else:
                    if np.any(vals < lb_arr - tol) or np.any(
                        vals > ub_arr + tol
                    ):
                        continue
                valid.append((prop, pq))
        return valid


def _relative_gap_pct(ub: float, lb: float) -> float:
    """Computes relative MIP gap ``(ub - lb) / max(|ub|, |lb|, 1e-10)`` (%)."""
    if not (np.isfinite(ub) and np.isfinite(lb)):
        return np.inf
    denom = max(abs(ub), abs(lb), 1e-10)
    return max(0.0, ub - lb) / denom * 100.0


def _can_prune(
    node_lb: float,
    best_ub: float,
    mip_gap_tol: float,
    abs_gap_tol: float,
) -> bool:
    """Returns True when a certified ``node_lb`` cannot improve ``best_ub``."""
    if not (np.isfinite(node_lb) and np.isfinite(best_ub)):
        return False
    if best_ub - node_lb <= abs_gap_tol:
        return True
    return _relative_gap_pct(best_ub, node_lb) <= mip_gap_tol


def _group_block_bounds(
    block_bounds: tuple[tuple[int, int, float, float], ...],
) -> dict[int, list[tuple[int, float, float]]]:
    """Groups flat ``(block_id, var_idx, lb, ub)`` deltas by block ID."""
    grouped: dict[int, list[tuple[int, float, float]]] = {}
    for bid, vidx, lb, ub in block_bounds:
        grouped.setdefault(bid, []).append((vidx, lb, ub))
    return grouped


def _build_node_problem(
    root_problem: DWProblem,
    mov_bounds: tuple[tuple[int, float, float], ...],
) -> DWProblem:
    """Returns a zero-matrix-copy ``DWProblem`` view with updated MOV bounds."""
    if not mov_bounds:
        return root_problem

    m = root_problem.master
    lb_mov = m.lb_mov.copy()
    ub_mov = m.ub_mov.copy()
    for mov_idx, lb, ub in mov_bounds:
        lb_mov[mov_idx] = lb
        ub_mov[mov_idx] = ub

    node_master = MasterData(
        A_mov=m.A_mov,
        c_mov=m.c_mov,
        rhs=m.rhs,
        senses=m.senses,
        lb_mov=lb_mov,
        ub_mov=ub_mov,
        vtypes_mov=m.vtypes_mov,
        var_names_mov=m.var_names_mov,
        constr_names=m.constr_names,
    )
    return DWProblem(
        master=node_master,
        blocks=root_problem.blocks,
        obj_offset=root_problem.obj_offset,
        name=root_problem.name,
    )


def _merge_block_bound(
    existing: tuple[tuple[int, int, float, float], ...],
    block_id: int,
    var_idx: int,
    new_lb: float,
    new_ub: float,
) -> tuple[tuple[int, int, float, float], ...]:
    """Returns a new sorted bound-delta tuple with one block var updated."""
    updated = {(b, i): (lo, hi) for b, i, lo, hi in existing}
    updated[(block_id, var_idx)] = (float(new_lb), float(new_ub))
    return tuple((b, i, lo, hi) for (b, i), (lo, hi) in sorted(updated.items()))


def _merge_mov_bound(
    existing: tuple[tuple[int, float, float], ...],
    mov_idx: int,
    new_lb: float,
    new_ub: float,
) -> tuple[tuple[int, float, float], ...]:
    """Returns a new sorted bound-delta tuple with one MOV updated."""
    updated = {i: (lo, hi) for i, lo, hi in existing}
    updated[mov_idx] = (float(new_lb), float(new_ub))
    return tuple((i, lo, hi) for i, (lo, hi) in sorted(updated.items()))


class BranchAndPrice:
    """Original-space Branch-and-Price MILP solver built on Dantzig-Wolfe.

    Example:
        ```python
        config = BranchAndPriceConfig(
            dw=DWConfig(master_method="simplex", stabilization_alpha=0.2),
            max_nodes=500,
        )
        with BranchAndPrice(config) as bnp:
            bnp.fit(dw_problem)
            result = bnp.solve()
        ```
    """

    def __init__(self, config: BranchAndPriceConfig | None = None) -> None:
        """Initializes the Branch-and-Price solver.

        Args:
            config: Algorithm and solver configuration. Defaults to
                ``BranchAndPriceConfig()``.
        """
        self.config: BranchAndPriceConfig = (
            config if config is not None else BranchAndPriceConfig()
        )
        self._dw_problem: DWProblem | None = None
        self._master_problem: MasterProblem | None = None
        self._subproblems: Subproblems | None = None
        # Precomputed integer variable descriptors for fast branching lookups:
        #   block ints: (global_idx, block_id, local_idx)
        #   mov ints:   (global_idx, mov_idx)
        self._block_int_vars: list[tuple[int, int, int]] = []
        self._mov_int_vars: list[tuple[int, int]] = []
        self._all_int_global_idx: np.ndarray = np.empty(0, dtype=np.int32)
        self._block_var_offsets: list[tuple[int, int]] = []
        self._total_block_vars: int = 0

    def fit(self, dw_problem: DWProblem) -> BranchAndPrice:
        """Prepares integer metadata and persistent subproblem solvers.

        Args:
            dw_problem: Decomposed sparse optimization problem.

        Returns:
            ``self`` for convenient method chaining.
        """
        self.close()
        self._dw_problem = dw_problem

        block_int_vars: list[tuple[int, int, int]] = []
        offsets: list[tuple[int, int]] = []
        cursor = 0
        for block in dw_problem.blocks:
            offsets.append((cursor, cursor + block.num_vars))
            int_local = np.flatnonzero(block.vtypes != "C")
            for loc in int_local:
                block_int_vars.append(
                    (cursor + int(loc), block.block_id, int(loc))
                )
            cursor += block.num_vars

        self._block_var_offsets = offsets
        self._total_block_vars = cursor

        mov_int_vars: list[tuple[int, int]] = []
        if dw_problem.master.has_mov:
            int_mov = np.flatnonzero(dw_problem.master.vtypes_mov != "C")
            for m_idx in int_mov:
                mov_int_vars.append((cursor + int(m_idx), int(m_idx)))

        self._block_int_vars = block_int_vars
        self._mov_int_vars = mov_int_vars
        self._all_int_global_idx = np.asarray(
            [g for g, _, _ in block_int_vars] + [g for g, _ in mov_int_vars],
            dtype=np.int32,
        )

        # Build ONE persistent MasterProblem LP skeleton (preserving master
        # rows, convexity rows, MOV columns, and MOV simplex basis across
        # nodes via reset_betas()) and ONE persistent Subproblems collection.
        dw_cfg = self.config.dw
        self._master_problem = MasterProblem.from_dw_problem(
            dw_problem, config=dw_cfg.master
        )
        self._subproblems = Subproblems.from_dw_problem(
            dw_problem,
            config=dw_cfg.subproblem,
            relax=dw_cfg.relax_subproblems,
            parallel=dw_cfg.parallel_subproblems,
            max_workers=dw_cfg.max_workers,
        )
        return self

    def _require_fitted(
        self,
    ) -> tuple[DWProblem, MasterProblem, Subproblems]:
        if (
            self._dw_problem is None
            or self._master_problem is None
            or self._subproblems is None
        ):
            raise RuntimeError("Call fit(dw_problem) before solve().")
        return self._dw_problem, self._master_problem, self._subproblems

    def _apply_and_solve_node(
        self,
        root_problem: DWProblem,
        master_problem: MasterProblem,
        subproblems: Subproblems,
        node: _BnPNode,
        node_dw_cfg: DWConfig,
        pool: _GlobalColumnPool,
        run_heuristic: bool,
        remaining_time: float,
    ) -> tuple[
        DWResult | None,
        np.ndarray | None,
        tuple[float, np.ndarray] | None,
        bool,
    ]:
        """Solves a single B&P node relaxation and harvests new columns.

        Returns:
            Tuple ``(dw_result, final_duals, heur_incumbent, is_infeasible)``:
            - ``dw_result``: Relaxation result, or ``None`` if infeasible or
              Phase I did not converge.
            - ``final_duals``: Final master dual vector for warm-starting
              children (if available).
            - ``heur_incumbent``: Optional ``(objval, x)`` certified integer
              solution discovered by node primal heuristics.
            - ``is_infeasible``: True iff the node was proven infeasible.
        """
        grouped = _group_block_bounds(node.block_bounds)
        node_problem = _build_node_problem(root_problem, node.mov_bounds)

        # Apply tightened block and MOV bounds in-place on persistent solvers.
        applied_blocks: list[tuple[int, np.ndarray]] = []
        applied_mov_idx: np.ndarray | None = None
        orig_master_cfg = master_problem.solver.config
        try:
            for bid, overrides in grouped.items():
                idx_arr = np.fromiter(
                    (v for v, _, _ in overrides),
                    dtype=np.int32,
                    count=len(overrides),
                )
                lb_arr = np.fromiter(
                    (lo for _, lo, _ in overrides),
                    dtype=np.float64,
                    count=len(overrides),
                )
                ub_arr = np.fromiter(
                    (hi for _, _, hi in overrides),
                    dtype=np.float64,
                    count=len(overrides),
                )
                subproblems.items[bid].set_var_bounds(idx_arr, lb_arr, ub_arr)
                applied_blocks.append((bid, idx_arr))

            if node.mov_bounds:
                applied_mov_idx = np.fromiter(
                    (i for i, _, _ in node.mov_bounds),
                    dtype=np.int32,
                    count=len(node.mov_bounds),
                )
                mov_lb = np.fromiter(
                    (lo for _, lo, _ in node.mov_bounds),
                    dtype=np.float64,
                    count=len(node.mov_bounds),
                )
                mov_ub = np.fromiter(
                    (hi for _, _, hi in node.mov_bounds),
                    dtype=np.float64,
                    count=len(node.mov_bounds),
                )
                master_problem.solver.set_var_bounds(
                    applied_mov_idx, mov_lb, mov_ub
                )

            seed_cols = (
                pool.filter_for_node(grouped)
                if self.config.reuse_columns
                else None
            )

            dw = DantzigWolfe(node_dw_cfg)
            heur_incumbent: tuple[float, np.ndarray] | None = None
            try:
                dw.fit(
                    node_problem,
                    master_problem=master_problem,
                    subproblems=subproblems,
                    seed_proposals=seed_cols if seed_cols else None,
                    init_duals=node.parent_duals,
                )
                dw_res = dw.solve()

                # Harvest every column present in this node's master/pool into
                # the global column pool BEFORE resetting or mutating the RMP.
                if (
                    self.config.reuse_columns
                    and dw.master_problem is not None
                    and dw.record is not None
                ):
                    for pq in dw.master_problem._active_pqs:
                        prop = dw.record.proposals.get(
                            (pq.block_id, pq.dw_iter)
                        )
                        if prop is not None:
                            pool.add(prop, pq)
                    for pq in dw.master_problem.inactive_columns:
                        prop = dw.record.proposals.get(
                            (pq.block_id, pq.dw_iter)
                        )
                        if prop is not None:
                            pool.add(prop, pq)

                final_duals = (
                    dw.last_lambdas.copy()
                    if dw.last_lambdas is not None
                    else None
                )

                # Optionally run fast restricted-binary RMP heuristic on the
                # already-built RMP before resetting its beta columns.
                if (
                    run_heuristic
                    and remaining_time > 0.5
                    and dw_res.status == SolveStatus.OPTIMAL
                    and self._find_fractional_candidates(dw_res.x)
                ):
                    if dw.master_problem is not None:
                        heur_tl = min(10.0, max(1.0, remaining_time * 0.25))
                        dw.master_problem.solver.config = (
                            orig_master_cfg.replace(timelimit=heur_tl)
                        )
                    bin_obj = dw.reoptimize_with_binary_weights()
                    if bin_obj is not None and np.isfinite(bin_obj):
                        x_bin = dw._reconstruct_primal()
                        x_bin = self._snap_integers(x_bin)
                        if is_primal_feasible(
                            root_problem,
                            x_bin,
                            tol=self.config.int_tol,
                            check_integrality=True,
                        ):
                            heur_incumbent = (
                                evaluate_objective(root_problem, x_bin),
                                x_bin,
                            )

                    # Fallback to original-space rounding + re-pricing when
                    # restricted binary RMP fails to yield a feasible integer
                    # solution and sufficient time budget remains.
                    if heur_incumbent is None and remaining_time > 0.5:
                        repr_res = recover_primal_by_repricing(
                            dw_problem=root_problem,
                            x_ref=dw_res.x,
                            solver_config=node_dw_cfg.master,
                            max_iter=min(30, node_dw_cfg.max_iter),
                            fallback_partial_mip=True,
                            timelimit=min(5.0, remaining_time * 0.25),
                        )
                        if (
                            repr_res.feasible
                            and repr_res.x is not None
                            and is_primal_feasible(
                                root_problem,
                                repr_res.x,
                                tol=self.config.int_tol,
                                check_integrality=True,
                            )
                        ):
                            heur_incumbent = (
                                evaluate_objective(root_problem, repr_res.x),
                                repr_res.x,
                            )

                return dw_res, final_duals, heur_incumbent, False
            except InfeasibleProblemError:
                return None, None, None, True
            except ValueError:
                # Phase I hit max_iter without proving infeasibility.
                return None, None, None, False
            finally:
                # Close any per-node bundle QP solver (persistent master and
                # subproblems stay open because dw does not own them).
                dw.close()
                master_problem.solver.config = orig_master_cfg
                master_problem.reset_betas()
        finally:
            # Always restore persistent subproblems and MOV bounds back to
            # root variable bounds even on infeasibility or exceptions.
            for bid, idx_arr in applied_blocks:
                block = root_problem.blocks[bid]
                subproblems.items[bid].set_var_bounds(
                    idx_arr, block.lb[idx_arr], block.ub[idx_arr]
                )
            if applied_mov_idx is not None:
                m_root = root_problem.master
                master_problem.solver.set_var_bounds(
                    applied_mov_idx,
                    m_root.lb_mov[applied_mov_idx],
                    m_root.ub_mov[applied_mov_idx],
                )

    def _snap_integers(self, x: np.ndarray) -> np.ndarray:
        """Rounds near-integral integer coordinates cleanly to exact ints."""
        if self._all_int_global_idx.size == 0:
            return x
        out = x.copy()
        idx = self._all_int_global_idx
        vals = out[idx]
        rounded = np.round(vals)
        close = np.abs(vals - rounded) <= self.config.int_tol
        out[idx[close]] = rounded[close]
        return out

    def _find_fractional_candidates(
        self, x: np.ndarray
    ) -> list[tuple[bool, int, int, int, float]]:
        """Returns fractional integer variables in original variable space.

        Each tuple is ``(is_mov, global_idx, block_id_or_neg1, local_idx, val)``
        for every integer/binary variable whose fractionality exceeds
        ``config.int_tol``.
        """
        tol = self.config.int_tol
        mov_cands: list[tuple[bool, int, int, int, float]] = []
        for g_idx, mov_idx in self._mov_int_vars:
            val = float(x[g_idx])
            if abs(val - round(val)) > tol:
                mov_cands.append((True, g_idx, -1, mov_idx, val))

        if self.config.branch_mov_first and mov_cands:
            return mov_cands

        block_cands: list[tuple[bool, int, int, int, float]] = []
        for g_idx, bid, loc_idx in self._block_int_vars:
            val = float(x[g_idx])
            if abs(val - round(val)) > tol:
                block_cands.append((False, g_idx, bid, loc_idx, val))

        return mov_cands + block_cands

    def _select_branch_var(
        self, candidates: list[tuple[bool, int, int, int, float]]
    ) -> tuple[bool, int, int, int, float]:
        """Selects the branching variable according to ``branching_rule``."""
        if self.config.branching_rule == "first_fractional":
            return min(candidates, key=lambda c: c[1])

        # Default: "most_fractional" — maximize distance to nearest integer
        # (closest to 0.5), breaking ties deterministically by global index.
        return max(
            candidates,
            key=lambda c: (
                min(c[4] - np.floor(c[4]), np.ceil(c[4]) - c[4]),
                -c[1],
            ),
        )

    def _solve_pure_lp(
        self,
        root_problem: DWProblem,
        master_problem: MasterProblem,
        subproblems: Subproblems,
        node_dw_cfg: DWConfig,
        t0: float,
    ) -> BranchAndPriceResult:
        """Fast path for pure continuous LPs: single root DW solve, no tree."""
        dw = DantzigWolfe(node_dw_cfg)
        try:
            dw.fit(
                root_problem,
                master_problem=master_problem,
                subproblems=subproblems,
            )
            dw_res = dw.solve()
            cols = (
                len(dw.master_problem._active_pqs)
                + len(dw.master_problem.inactive_columns)
                if dw.master_problem is not None
                else 0
            )
            return BranchAndPriceResult(
                status=dw_res.status,
                objval=dw_res.objval,
                dual_bound=dw_res.dual_bound,
                mip_gap=dw_res.rmp_gap,
                x=dw_res.x,
                var_names=dw_res.var_names,
                nodes_explored=1,
                nodes_pruned=0,
                columns_generated=cols,
                runtime=time.perf_counter() - t0,
            )
        except InfeasibleProblemError:
            return BranchAndPriceResult(
                status=SolveStatus.INFEASIBLE,
                objval=np.inf,
                dual_bound=np.inf,
                mip_gap=np.inf,
                x=None,
                var_names=root_problem.var_names,
                nodes_explored=1,
                nodes_pruned=1,
                columns_generated=0,
                runtime=time.perf_counter() - t0,
            )
        finally:
            dw.close()
            master_problem.reset_betas()

    def solve(self) -> BranchAndPriceResult:
        """Executes the original-space Branch-and-Price tree search.

        Returns:
            ``BranchAndPriceResult`` containing the certified global lower
            bound, best integer-feasible solution, and tree statistics.
        """
        root_problem, master_problem, subproblems = self._require_fitted()
        t0 = time.perf_counter()
        cfg = self.config

        # Ensure per-node DW relaxations never mutate the RMP into a binary MIP
        # automatically inside DW.solve().
        node_dw_cfg = cfg.dw.replace(recover_integer=False)

        # Pure LP fast path: zero tree/heuristic overhead.
        if self._all_int_global_idx.size == 0:
            return self._solve_pure_lp(
                root_problem, master_problem, subproblems, node_dw_cfg, t0
            )

        pool = _GlobalColumnPool(
            n_subproblems=root_problem.n_subproblems,
            max_pool_size=cfg.max_pool_size,
        )

        # Dual-index open queue supporting O(log N) best-first, O(1) depth-first
        # plunging, and O(1) amortized global lower-bound queries via lazy
        # deletion on active_ids.
        best_first_heap: list[tuple[float, int, _BnPNode]] = []
        depth_first_stack: list[_BnPNode] = []
        active_ids: set[int] = set()

        def _push(node: _BnPNode) -> None:
            active_ids.add(node.node_id)
            heapq.heappush(
                best_first_heap, (node.parent_lb, node.node_id, node)
            )
            depth_first_stack.append(node)

        def _peek_global_lb() -> float:
            while best_first_heap and best_first_heap[0][1] not in active_ids:
                heapq.heappop(best_first_heap)
            if not best_first_heap:
                return np.inf
            return best_first_heap[0][0]

        def _pop_next(use_dfs: bool) -> _BnPNode | None:
            if use_dfs:
                while depth_first_stack:
                    cand = depth_first_stack.pop()
                    if cand.node_id in active_ids:
                        active_ids.remove(cand.node_id)
                        return cand
                return None
            while best_first_heap:
                _, nid, cand = heapq.heappop(best_first_heap)
                if nid in active_ids:
                    active_ids.remove(nid)
                    return cand
            return None

        next_node_id = 0
        root_node = _BnPNode(
            node_id=next_node_id,
            depth=0,
            parent_lb=-np.inf,
            block_bounds=(),
            mov_bounds=(),
            parent_duals=None,
        )
        next_node_id += 1
        _push(root_node)

        best_ub = np.inf
        best_x: np.ndarray | None = None
        # Tracks the minimum lower bound of any node that terminated without
        # full proof (e.g., CG hit max_iter) so global_lb never overestimates.
        unresolved_lb = np.inf
        nodes_explored = 0
        nodes_pruned = 0
        status = SolveStatus.OPTIMAL

        while active_ids:
            elapsed = time.perf_counter() - t0
            if elapsed >= cfg.timelimit:
                status = SolveStatus.TIME_LIMIT
                break
            if nodes_explored >= cfg.max_nodes:
                status = SolveStatus.OTHER
                break

            # Select DFS plunging vs. best-first according to strategy and
            # memory cap.
            use_dfs = (
                cfg.node_selection == "depth_first"
                or (cfg.node_selection == "hybrid" and not np.isfinite(best_ub))
                or (
                    cfg.max_open_nodes is not None
                    and len(active_ids) >= cfg.max_open_nodes
                )
            )
            node = _pop_next(use_dfs)
            if node is None:
                break

            # Pre-solve bound pruning: parent_lb is a certified lower bound for
            # this entire subtree.
            if _can_prune(
                node.parent_lb, best_ub, cfg.mip_gap_tol, cfg.abs_gap_tol
            ):
                nodes_pruned += 1
                continue

            nodes_explored += 1
            remaining_time = max(
                0.0, cfg.timelimit - (time.perf_counter() - t0)
            )
            run_heur = cfg.heuristic_freq > 0 and (
                nodes_explored == 1 or nodes_explored % cfg.heuristic_freq == 0
            )

            dw_res, final_duals, heur_inc, is_infeas = (
                self._apply_and_solve_node(
                    root_problem=root_problem,
                    master_problem=master_problem,
                    subproblems=subproblems,
                    node=node,
                    node_dw_cfg=node_dw_cfg,
                    pool=pool,
                    run_heuristic=run_heur,
                    remaining_time=remaining_time,
                )
            )

            if is_infeas:
                nodes_pruned += 1
                if cfg.verbose:
                    print(
                        f"B&P Node {node.node_id} (d={node.depth}): INFEASIBLE"
                    )
                continue

            if dw_res is None:
                # Phase I did not converge within dw.max_iter; cannot fathom.
                unresolved_lb = min(unresolved_lb, node.parent_lb)
                continue

            # Update incumbent from periodic primal heuristic if improved.
            if heur_inc is not None and heur_inc[0] < best_ub:
                best_ub = heur_inc[0]
                best_x = heur_inc[1]

            # Certified node lower bound from Lagrangian dual bound (never from
            # the RMP primal objective, which may overestimate on early exit).
            node_lb = node.parent_lb
            if np.isfinite(dw_res.dual_bound):
                node_lb = max(node_lb, float(dw_res.dual_bound))

            if cfg.verbose:
                ub_str = f"{best_ub:.6f}" if np.isfinite(best_ub) else "inf"
                lb_str = f"{node_lb:.6f}" if np.isfinite(node_lb) else "-inf"
                print(
                    f"B&P Node {node.node_id} (d={node.depth}): "
                    f"NodeLB={lb_str}, RMP={dw_res.objval:.6f}, "
                    f"BestUB={ub_str}, Open={len(active_ids)}"
                )

            if dw_res.status == SolveStatus.TIME_LIMIT:
                unresolved_lb = min(unresolved_lb, node_lb)
                status = SolveStatus.TIME_LIMIT
                break

            # Post-solve bound pruning.
            if _can_prune(node_lb, best_ub, cfg.mip_gap_tol, cfg.abs_gap_tol):
                nodes_pruned += 1
                continue

            # Inspect original-space integer variables for integrality.
            frac_cands = self._find_fractional_candidates(dw_res.x)
            if not frac_cands:
                x_cand = self._snap_integers(dw_res.x)
                if not is_primal_feasible(
                    root_problem,
                    x_cand,
                    tol=cfg.int_tol,
                    check_integrality=True,
                ):
                    x_cand = dw_res.x
                if is_primal_feasible(
                    root_problem,
                    x_cand,
                    tol=cfg.int_tol,
                    check_integrality=True,
                ):
                    cand_obj = evaluate_objective(root_problem, x_cand)
                    if cand_obj < best_ub:
                        best_ub = cand_obj
                        best_x = x_cand.copy()

                # If CG stopped before closing the RMP gap on an integral node,
                # record unresolved_lb so the global lower bound stays valid.
                if (
                    np.isfinite(dw_res.rmp_gap)
                    and dw_res.rmp_gap > max(node_dw_cfg.rmp_gap_tol, 1e-4)
                    and not _can_prune(
                        node_lb, best_ub, cfg.mip_gap_tol, cfg.abs_gap_tol
                    )
                ):
                    unresolved_lb = min(unresolved_lb, node_lb)

                nodes_pruned += 1
                continue

            # Branch on the selected original integer variable:
            #   left:  x_j <= floor(val)
            #   right: x_j >= ceil(val)
            is_mov, _, bid, loc_idx, val = self._select_branch_var(frac_cands)
            floor_val = float(np.floor(val))
            ceil_val = float(np.ceil(val))

            # Current effective bounds on the branching variable at this node.
            if is_mov:
                curr_lb = float(root_problem.master.lb_mov[loc_idx])
                curr_ub = float(root_problem.master.ub_mov[loc_idx])
                for m_i, lo, hi in node.mov_bounds:
                    if m_i == loc_idx:
                        curr_lb, curr_ub = lo, hi
                        break
            else:
                curr_lb = float(root_problem.blocks[bid].lb[loc_idx])
                curr_ub = float(root_problem.blocks[bid].ub[loc_idx])
                for b_i, v_i, lo, hi in node.block_bounds:
                    if b_i == bid and v_i == loc_idx:
                        curr_lb, curr_ub = lo, hi
                        break

            # Keep parent dual warm-starts only while the open queue is modest
            # so large trees never accumulate dual arrays in RAM.
            child_duals = (
                final_duals
                if (
                    final_duals is not None
                    and len(active_ids) < _MAX_QUEUE_FOR_DUAL_WARMSTART
                )
                else None
            )

            children: list[_BnPNode] = []
            # Left child: ub <- min(curr_ub, floor_val)
            left_ub = min(curr_ub, floor_val)
            if curr_lb <= left_ub + 1e-9:
                if is_mov:
                    l_mov = _merge_mov_bound(
                        node.mov_bounds, loc_idx, curr_lb, left_ub
                    )
                    l_blk = node.block_bounds
                else:
                    l_mov = node.mov_bounds
                    l_blk = _merge_block_bound(
                        node.block_bounds, bid, loc_idx, curr_lb, left_ub
                    )
                children.append(
                    _BnPNode(
                        node_id=next_node_id,
                        depth=node.depth + 1,
                        parent_lb=node_lb,
                        block_bounds=l_blk,
                        mov_bounds=l_mov,
                        parent_duals=child_duals,
                    )
                )
                next_node_id += 1

            # Right child: lb <- max(curr_lb, ceil_val)
            right_lb = max(curr_lb, ceil_val)
            if right_lb <= curr_ub + 1e-9:
                if is_mov:
                    r_mov = _merge_mov_bound(
                        node.mov_bounds, loc_idx, right_lb, curr_ub
                    )
                    r_blk = node.block_bounds
                else:
                    r_mov = node.mov_bounds
                    r_blk = _merge_block_bound(
                        node.block_bounds, bid, loc_idx, right_lb, curr_ub
                    )
                children.append(
                    _BnPNode(
                        node_id=next_node_id,
                        depth=node.depth + 1,
                        parent_lb=node_lb,
                        block_bounds=r_blk,
                        mov_bounds=r_mov,
                        parent_duals=child_duals,
                    )
                )
                next_node_id += 1

            # Push preferred (closer-to-rounded) branch second so LIFO DFS
            # dives into the rounded direction first.
            if len(children) == 2 and (val - floor_val) < 0.5:
                children.reverse()
            for child in children:
                _push(child)

            # Check global optimality gap across all remaining open nodes.
            if np.isfinite(best_ub):
                open_lb = min(_peek_global_lb(), unresolved_lb)
                if _can_prune(
                    open_lb, best_ub, cfg.mip_gap_tol, cfg.abs_gap_tol
                ):
                    nodes_pruned += len(active_ids)
                    active_ids.clear()
                    break

        runtime = time.perf_counter() - t0
        open_min_lb = _peek_global_lb()
        global_lb = min(open_min_lb, unresolved_lb)

        if not active_ids and not np.isfinite(unresolved_lb):
            # Entire tree explored cleanly.
            if best_x is None:
                status = SolveStatus.INFEASIBLE
                global_lb = np.inf
                mip_gap = np.inf
            else:
                status = SolveStatus.OPTIMAL
                global_lb = (
                    min(global_lb, best_ub)
                    if np.isfinite(global_lb)
                    else best_ub
                )
                mip_gap = _relative_gap_pct(best_ub, global_lb)
        else:
            if np.isfinite(best_ub) and np.isfinite(global_lb):
                global_lb = min(global_lb, best_ub)
                mip_gap = _relative_gap_pct(best_ub, global_lb)
                if _can_prune(
                    global_lb, best_ub, cfg.mip_gap_tol, cfg.abs_gap_tol
                ):
                    status = SolveStatus.OPTIMAL
            else:
                if not np.isfinite(global_lb):
                    global_lb = -np.inf
                mip_gap = np.inf

        return BranchAndPriceResult(
            status=status,
            objval=float(best_ub),
            dual_bound=float(global_lb),
            mip_gap=float(mip_gap),
            x=best_x,
            var_names=root_problem.var_names,
            nodes_explored=nodes_explored,
            nodes_pruned=nodes_pruned,
            columns_generated=pool.total_unique_added,
            runtime=runtime,
        )

    def close(self) -> None:
        """Releases persistent master and subproblem solver resources."""
        if self._master_problem is not None:
            self._master_problem.close()
            self._master_problem = None
        if self._subproblems is not None:
            self._subproblems.close()
            self._subproblems = None

    def __enter__(self) -> BranchAndPrice:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
