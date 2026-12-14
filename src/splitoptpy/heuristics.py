"""Active primal feasibility and upper-bounding heuristics for decomposition.

Provides two general, problem-agnostic primal heuristics that operate directly
on any ``DWProblem`` (with or without master-only variables):

1. **Restricted Proposal-Pool MIP (`recover_primal_from_pool`)**:
   Combines extreme-point block solutions already visited during Lagrangian
   Relaxation (or Dantzig-Wolfe) by solving a compact multiple-choice
   restricted master MIP (selecting one visited proposal per block plus
   master-only variables subject to the master coupling constraints). Requires
   zero additional subproblem solves and discovers certified integer-feasible
   upper bounds live during dual optimization.

2. **Original-Space Rounding with Re-Pricing (`recover_primal_by_repricing`)**:
   Given a fractional reference solution ``x_ref`` (e.g., from a Dantzig-Wolfe
   LP relaxation or LR ergodic average), rounds fractional integer variables in
   original variable space, pushes the fixed bounds into the block subproblems
   and master-only variables, and runs a fast continuous column-generation pass
   to generate any missing continuous completion columns. If full rounding is
   infeasible, optionally falls back to a partial-fixing restricted MIP that
   fixes only variables already close to integral values.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import time

import numpy as np
import scipy.sparse as sp

from splitoptpy.config import DWConfig, SolverConfig
from splitoptpy.optim import SolveStatus, create_solver_from_parts
from splitoptpy.problem_class import BlockData, DWProblem, MasterData


@dataclass(slots=True)
class PrimalHeuristicResult:
    """Outcome of a primal feasibility / upper-bounding heuristic.

    Attributes:
        feasible: True if an original-feasible (and integer-feasible) primal
            solution was found.
        objval: Objective value of ``x`` (including ``obj_offset``), or
            ``None`` if no feasible solution was found.
        x: Full primal solution vector in ``dw_problem.var_names`` order, or
            ``None`` if infeasible.
        method: Name of the heuristic strategy that produced the solution.
        runtime: Wall-clock runtime spent inside the heuristic (seconds).
    """

    feasible: bool
    objval: float | None
    x: np.ndarray | None
    method: str
    runtime: float


def is_primal_feasible(
    dw_problem: DWProblem,
    x: np.ndarray,
    tol: float = 1e-5,
    check_integrality: bool = True,
) -> bool:
    """Checks full primal feasibility of ``x`` on ``dw_problem``.

    Verifies master coupling constraints, every block's local constraints,
    variable bounds, and (when ``check_integrality=True``) integrality of
    binary/integer variables.
    """
    m_data = dw_problem.master
    master_lhs = np.zeros(m_data.num_constrs, dtype=np.float64)
    cursor = 0

    for block in dw_problem.blocks:
        end = cursor + block.num_vars
        xb = x[cursor:end]
        cursor = end

        if np.any(xb < block.lb - tol) or np.any(xb > block.ub + tol):
            return False
        if check_integrality:
            int_mask = block.vtypes != "C"
            if np.any(int_mask) and np.any(
                np.abs(xb[int_mask] - np.round(xb[int_mask])) > tol
            ):
                return False

        if block.num_constrs > 0:
            b_lhs = np.asarray(block.A_block @ xb, dtype=np.float64)
            if not _check_senses(b_lhs, block.rhs, block.senses, tol):
                return False

        if m_data.num_constrs > 0:
            master_lhs += np.asarray(block.A_master @ xb, dtype=np.float64)

    if m_data.has_mov:
        ym = x[cursor:]
        if np.any(ym < m_data.lb_mov - tol) or np.any(ym > m_data.ub_mov + tol):
            return False
        if check_integrality:
            int_mask = m_data.vtypes_mov != "C"
            if np.any(int_mask) and np.any(
                np.abs(ym[int_mask] - np.round(ym[int_mask])) > tol
            ):
                return False
        if m_data.num_constrs > 0:
            master_lhs += np.asarray(m_data.A_mov @ ym, dtype=np.float64)

    return not (
        m_data.num_constrs > 0
        and not _check_senses(master_lhs, m_data.rhs, m_data.senses, tol)
    )


def _check_senses(
    lhs: np.ndarray,
    rhs: np.ndarray,
    senses: np.ndarray,
    tol: float,
) -> bool:
    """Checks ``lhs {<=, >=, ==} rhs`` within tolerance ``tol``."""
    is_le = senses == "L"
    is_ge = senses == "G"
    is_eq = senses == "E"
    if np.any(is_le) and not bool(np.all(lhs[is_le] <= rhs[is_le] + tol)):
        return False
    if np.any(is_ge) and not bool(np.all(lhs[is_ge] >= rhs[is_ge] - tol)):
        return False
    return not (
        np.any(is_eq)
        and not bool(np.all(np.abs(lhs[is_eq] - rhs[is_eq]) <= tol))
    )


def evaluate_objective(dw_problem: DWProblem, x: np.ndarray) -> float:
    """Computes the exact original objective ``c^T x + obj_offset``."""
    obj = dw_problem.obj_offset
    cursor = 0
    for block in dw_problem.blocks:
        end = cursor + block.num_vars
        obj += float(block.c @ x[cursor:end])
        cursor = end
    if dw_problem.master.has_mov:
        obj += float(dw_problem.master.c_mov @ x[cursor:])
    return obj


def recover_primal_from_pool(
    dw_problem: DWProblem,
    block_proposals: Sequence[Sequence[np.ndarray]],
    solver_config: SolverConfig | None = None,
    relax: bool = False,
    timelimit: float = 5.0,
) -> PrimalHeuristicResult:
    """Recovers a primal-feasible solution by combining visited block proposals.

    Solves the compact multiple-choice Restricted Master MIP:

        min   c_0 + c_mov^T y + sum_{s, r} (c_s^T x_s^r) * beta_{s, r}
        s.t.  A_mov y + sum_{s, r} (A_{s,master} x_s^r) * beta_{s, r} ~ b
              sum_r beta_{s, r} == 1      for all blocks s
              beta_{s, r} in {0, 1}       (or [0, 1] when relax=True)
              lb_mov <= y <= ub_mov       (with original vtypes_mov)

    Every proposal ``x_s^r`` is already feasible (and integer-feasible) for
    block ``s``, so any feasible binary combination yields a certified feasible
    primal upper bound for the original decomposed problem.

    Args:
        dw_problem: Decomposed optimization problem.
        block_proposals: Sequence of length ``n_subproblems`` where entry ``s``
            is a sequence of feasible primal vectors ``x_s^r`` for block ``s``.
        solver_config: Optional ``SolverConfig`` (defaults to HiGHS).
        relax: If True, solve with continuous ``beta`` weights and continuous
            MOVs (useful for pure-LP relaxations).
        timelimit: Time limit in seconds for the heuristic MIP solve.

    Returns:
        ``PrimalHeuristicResult`` containing the best feasible primal solution
        if one exists.
    """
    t0 = time.perf_counter()
    k_blocks = dw_problem.n_subproblems
    if len(block_proposals) != k_blocks:
        raise ValueError(
            f"Expected proposals for {k_blocks} blocks, got "
            f"{len(block_proposals)}."
        )
    if any(len(props) == 0 for props in block_proposals):
        return PrimalHeuristicResult(
            feasible=False,
            objval=None,
            x=None,
            method="proposal_pool_mip",
            runtime=time.perf_counter() - t0,
        )

    m_data = dw_problem.master
    m0 = m_data.num_constrs
    n_mov = m_data.num_mov
    n_rows = m0 + k_blocks

    # Count total proposal columns and build sparse column blocks.
    prop_counts = [len(props) for props in block_proposals]
    total_props = sum(prop_counts)
    total_cols = n_mov + total_props

    c_parts: list[np.ndarray] = []
    lb_parts: list[np.ndarray] = []
    ub_parts: list[np.ndarray] = []
    vt_parts: list[np.ndarray] = []
    col_blocks: list[sp.csc_matrix] = []

    if n_mov > 0:
        c_parts.append(m_data.c_mov)
        lb_parts.append(m_data.lb_mov)
        ub_parts.append(m_data.ub_mov)
        vt_parts.append(
            np.full(n_mov, "C", dtype="<U1") if relax else m_data.vtypes_mov
        )
        zero_conv = sp.csc_matrix((k_blocks, n_mov), dtype=np.float64)
        col_blocks.append(sp.vstack([m_data.A_mov, zero_conv], format="csc"))

    # Project each block's proposals into master space in one matrix multiply.
    for block, props in zip(dw_problem.blocks, block_proposals, strict=True):
        x_mat = np.column_stack(props)  # shape (num_vars_s, n_props_s)
        n_p = x_mat.shape[1]
        costs = np.asarray(block.c @ x_mat, dtype=np.float64).reshape(-1)
        q_mat = np.asarray(block.A_master @ x_mat, dtype=np.float64)
        if q_mat.ndim == 1:
            q_mat = q_mat.reshape(m0, n_p)

        # Build sparse CSC block: top m0 master rows + 1s on convexity row.
        q_sparse = sp.csc_matrix(q_mat)
        q_sparse.eliminate_zeros()
        conv_rows = np.full(n_p, block.block_id, dtype=np.int32)
        conv_cols = np.arange(n_p, dtype=np.int32)
        conv_mat = sp.csc_matrix(
            (np.ones(n_p, dtype=np.float64), (conv_rows, conv_cols)),
            shape=(k_blocks, n_p),
            dtype=np.float64,
        )
        col_blocks.append(sp.vstack([q_sparse, conv_mat], format="csc"))

        c_parts.append(costs)
        lb_parts.append(np.zeros(n_p, dtype=np.float64))
        ub_parts.append(np.ones(n_p, dtype=np.float64))
        vt_parts.append(np.full(n_p, "C" if relax else "B", dtype="<U1"))

    a_mip = (
        sp.hstack(col_blocks, format="csc")
        if col_blocks
        else sp.csc_matrix((n_rows, 0), dtype=np.float64)
    )
    c_mip = np.concatenate(c_parts)
    lb_mip = np.concatenate(lb_parts)
    ub_mip = np.concatenate(ub_parts)
    vt_mip = np.concatenate(vt_parts)
    rhs_mip = np.concatenate((m_data.rhs, np.ones(k_blocks, dtype=np.float64)))
    senses_mip = np.concatenate(
        (m_data.senses, np.full(k_blocks, "E", dtype="<U1"))
    )

    base_cfg = solver_config if solver_config is not None else SolverConfig()
    eff_tl = (
        min(base_cfg.timelimit, timelimit)
        if base_cfg.timelimit is not None
        else timelimit
    )
    heur_cfg = base_cfg.replace(
        verbose=False,
        timelimit=max(eff_tl, 0.05),
        warmstart=False,
    )

    var_names = tuple(f"h_{i}" for i in range(total_cols))
    constr_names = tuple(f"hc_{i}" for i in range(n_rows))

    with create_solver_from_parts(
        c=c_mip,
        A=a_mip,
        rhs=rhs_mip,
        senses=senses_mip,
        lb=lb_mip,
        ub=ub_mip,
        vtypes=vt_mip,
        var_names=var_names,
        constr_names=constr_names,
        config=heur_cfg,
        relax=relax,
        obj_offset=dw_problem.obj_offset,
        name="proposal_pool_heuristic",
    ) as solver:
        sol = solver.optimize()

    if sol.x is None or sol.objval is None:
        return PrimalHeuristicResult(
            feasible=False,
            objval=None,
            x=None,
            method="proposal_pool_mip",
            runtime=time.perf_counter() - t0,
        )

    # Reconstruct original-space primal vector x from chosen beta weights + y.
    total_block_vars = sum(b.num_vars for b in dw_problem.blocks)
    x_full = np.zeros(total_block_vars + n_mov, dtype=np.float64)

    var_cursor = 0
    col_cursor = n_mov
    for block, props in zip(dw_problem.blocks, block_proposals, strict=True):
        n_p = len(props)
        weights = sol.x[col_cursor : col_cursor + n_p]
        x_b = np.zeros(block.num_vars, dtype=np.float64)
        for w, prop_x in zip(weights, props, strict=True):
            if abs(float(w)) > 1e-12:
                x_b += float(w) * prop_x
        x_full[var_cursor : var_cursor + block.num_vars] = x_b
        var_cursor += block.num_vars
        col_cursor += n_p

    if n_mov > 0:
        x_full[total_block_vars:] = sol.x[:n_mov]

    feasible = is_primal_feasible(
        dw_problem, x_full, tol=1e-5, check_integrality=not relax
    )
    if not feasible:
        return PrimalHeuristicResult(
            feasible=False,
            objval=None,
            x=None,
            method="proposal_pool_mip",
            runtime=time.perf_counter() - t0,
        )

    objval = evaluate_objective(dw_problem, x_full)
    return PrimalHeuristicResult(
        feasible=True,
        objval=objval,
        x=x_full,
        method="proposal_pool_mip",
        runtime=time.perf_counter() - t0,
    )


def _restrict_dw_problem_bounds(
    dw_problem: DWProblem,
    x_ref: np.ndarray,
    fix_all_integers: bool,
    int_tol: float = 1e-5,
) -> DWProblem:
    """Creates a bound-restricted copy of ``dw_problem`` around ``x_ref``.

    When ``fix_all_integers=True``, every integer/binary variable is rounded
    and fixed to ``clip(round(x_ref_j), lb_j, ub_j)``. When False, only
    integer/binary variables already within ``int_tol`` of an integer are
    fixed, leaving fractional integer variables free for a small sub-MIP.
    """
    new_blocks: list[BlockData] = []
    cursor = 0
    for block in dw_problem.blocks:
        end = cursor + block.num_vars
        xb = x_ref[cursor:end]
        cursor = end

        lb_new = block.lb.copy()
        ub_new = block.ub.copy()
        for j in range(block.num_vars):
            if block.vtypes[j] == "C":
                continue
            rounded = float(np.round(xb[j]))
            rounded = min(max(rounded, float(lb_new[j])), float(ub_new[j]))
            if fix_all_integers or abs(float(xb[j]) - rounded) <= int_tol:
                lb_new[j] = rounded
                ub_new[j] = rounded

        new_blocks.append(
            BlockData(
                block_id=block.block_id,
                c=block.c,
                A_block=block.A_block,
                A_master=block.A_master,
                rhs=block.rhs,
                senses=block.senses,
                lb=lb_new,
                ub=ub_new,
                vtypes=block.vtypes,
                var_names=block.var_names,
                constr_names=block.constr_names,
            )
        )

    m_data = dw_problem.master
    lb_mov_new = m_data.lb_mov.copy()
    ub_mov_new = m_data.ub_mov.copy()
    if m_data.has_mov:
        ym = x_ref[cursor:]
        for j in range(m_data.num_mov):
            if m_data.vtypes_mov[j] == "C":
                continue
            rounded = float(np.round(ym[j]))
            rounded = min(
                max(rounded, float(lb_mov_new[j])), float(ub_mov_new[j])
            )
            if fix_all_integers or abs(float(ym[j]) - rounded) <= int_tol:
                lb_mov_new[j] = rounded
                ub_mov_new[j] = rounded

    new_master = MasterData(
        rhs=m_data.rhs,
        senses=m_data.senses,
        constr_names=m_data.constr_names,
        c_mov=m_data.c_mov,
        A_mov=m_data.A_mov,
        lb_mov=lb_mov_new,
        ub_mov=ub_mov_new,
        vtypes_mov=m_data.vtypes_mov,
        var_names_mov=m_data.var_names_mov,
    )
    return DWProblem(
        master=new_master,
        blocks=tuple(new_blocks),
        obj_offset=dw_problem.obj_offset,
        name=f"{dw_problem.name}_rounded",
    )


def recover_primal_by_repricing(
    dw_problem: DWProblem,
    x_ref: np.ndarray,
    solver_config: SolverConfig | None = None,
    max_iter: int = 50,
    fallback_partial_mip: bool = True,
    timelimit: float = 10.0,
) -> PrimalHeuristicResult:
    """Recovers an integer-feasible primal via original-space rounding + CG.

    Unlike frozen-pool binary RMP recovery, this heuristic rounds integer
    variables in original variable space, fixes their bounds in the subproblems
    and MOVs, and executes a fast LP column-generation pass (``DantzigWolfe``)
    to generate any continuous completion columns needed for feasibility.

    If full rounding yields an infeasible subproblem or master (common under
    tight equality/capacity coupling), optionally falls back to a partial-
    fixing restricted MIP that fixes only variables already near-integral in
    ``x_ref`` and solves the reduced MIP directly.

    Args:
        dw_problem: Original decomposed optimization problem.
        x_ref: Reference primal solution vector of length
            ``dw_problem.num_vars``.
        solver_config: Optional ``SolverConfig`` (defaults to HiGHS).
        max_iter: Maximum column-generation iterations for the re-pricing pass.
        fallback_partial_mip: Whether to try partial-fixing MIP if full
            rounding + re-pricing is infeasible.
        timelimit: Wall-clock time limit in seconds for fallback MIP solve.

    Returns:
        ``PrimalHeuristicResult`` describing the recovered solution, if any.
    """
    from splitoptpy.dw.dw import DantzigWolfe

    t0 = time.perf_counter()
    x_arr = np.asarray(x_ref, dtype=np.float64).reshape(-1)
    if x_arr.size != dw_problem.num_vars:
        raise ValueError(
            f"x_ref length {x_arr.size} != dw_problem.num_vars "
            f"{dw_problem.num_vars}."
        )

    # Fast path: reference solution is already primal- and integer-feasible.
    if is_primal_feasible(dw_problem, x_arr, tol=1e-5, check_integrality=True):
        return PrimalHeuristicResult(
            feasible=True,
            objval=evaluate_objective(dw_problem, x_arr),
            x=x_arr.copy(),
            method="already_feasible",
            runtime=time.perf_counter() - t0,
        )

    base_cfg = solver_config if solver_config is not None else SolverConfig()

    # Pass 1: Round and fix all integer/binary variables in original space,
    # then run fast continuous Dantzig-Wolfe column generation to price any
    # missing continuous completions.
    rounded_dw = _restrict_dw_problem_bounds(
        dw_problem, x_arr, fix_all_integers=True
    )
    reprice_cfg = DWConfig(
        max_iter=max_iter,
        rmp_gap_tol=1e-4,
        relax_subproblems=True,
        master=base_cfg.replace(verbose=False, warmstart=True),
        subproblem=base_cfg.replace(verbose=False, warmstart=True),
    )
    try:
        with DantzigWolfe(reprice_cfg) as dw_sub:
            dw_sub.fit(rounded_dw)
            res = dw_sub.solve()
        if res.status == SolveStatus.OPTIMAL and is_primal_feasible(
            dw_problem, res.x, tol=1e-5, check_integrality=True
        ):
            return PrimalHeuristicResult(
                feasible=True,
                objval=evaluate_objective(dw_problem, res.x),
                x=res.x.copy(),
                method="repricing_rounding",
                runtime=time.perf_counter() - t0,
            )
    except ValueError:
        # Full rounding rendered a block or master infeasible; fall through.
        pass

    if not fallback_partial_mip:
        return PrimalHeuristicResult(
            feasible=False,
            objval=None,
            x=None,
            method="repricing_rounding",
            runtime=time.perf_counter() - t0,
        )

    # Pass 2: Partial-fixing restricted MIP — fix only variables already close
    # to integer values in x_ref and solve the remaining small MIP directly.
    partial_dw = _restrict_dw_problem_bounds(
        dw_problem, x_arr, fix_all_integers=False
    )
    partial_lp = partial_dw.to_linear_program()
    rem_tl = max(0.05, timelimit - (time.perf_counter() - t0))
    mip_cfg = base_cfg.replace(verbose=False, timelimit=rem_tl)
    with create_solver_from_parts(
        c=partial_lp.c,
        A=partial_lp.A,
        rhs=partial_lp.rhs,
        senses=partial_lp.senses,
        lb=partial_lp.lb,
        ub=partial_lp.ub,
        vtypes=partial_lp.vtypes,
        var_names=partial_lp.var_names,
        constr_names=partial_lp.constr_names,
        config=mip_cfg,
        relax=False,
        obj_offset=partial_lp.obj_offset,
        name="partial_fixing_mip",
    ) as mip_solver:
        sol = mip_solver.optimize()

    if sol.x is not None and is_primal_feasible(
        dw_problem, sol.x, tol=1e-5, check_integrality=True
    ):
        return PrimalHeuristicResult(
            feasible=True,
            objval=evaluate_objective(dw_problem, sol.x),
            x=sol.x.copy(),
            method="partial_fixing_mip",
            runtime=time.perf_counter() - t0,
        )

    return PrimalHeuristicResult(
        feasible=False,
        objval=None,
        x=None,
        method="partial_fixing_mip",
        runtime=time.perf_counter() - t0,
    )


class ProposalPoolCollector:
    """Deduplicating per-block collector of visited subproblem proposals.

    Used by Lagrangian Relaxation solvers (``LagrangianRelaxation``,
    ``SurrogateLagrangianRelaxation``, ``CuttingPlaneLR``) when
    ``heuristic_freq > 0`` to accumulate unique block extreme points across
    dual iterations and periodically invoke ``recover_primal_from_pool`` for
    certified primal upper bounds.
    """

    def __init__(
        self,
        n_blocks: int,
        max_per_block: int = 100,
        dedup_decimals: int = 8,
    ) -> None:
        """Initializes empty per-block proposal pools."""
        self.n_blocks = int(n_blocks)
        self.max_per_block = int(max_per_block)
        self._dedup_decimals = int(dedup_decimals)
        self.pools: list[list[np.ndarray]] = [[] for _ in range(self.n_blocks)]
        self._seen: list[set[bytes]] = [set() for _ in range(self.n_blocks)]

    def record_block(self, block_id: int, x_block: np.ndarray) -> bool:
        """Records a block solution if unique and below the per-block cap."""
        pool = self.pools[block_id]
        if len(pool) >= self.max_per_block:
            return False
        rounded = np.round(x_block, decimals=self._dedup_decimals)
        rounded[rounded == 0.0] = 0.0
        key = rounded.tobytes()
        seen = self._seen[block_id]
        if key in seen:
            return False
        seen.add(key)
        pool.append(x_block.copy())
        return True

    def record_full(
        self,
        x_full: np.ndarray,
        block_var_offsets: Sequence[tuple[int, int]],
    ) -> None:
        """Records all block slices from a full primal iterate vector."""
        for bid, (start, end) in enumerate(block_var_offsets):
            self.record_block(bid, x_full[start:end])

    def run_heuristic(
        self,
        dw_problem: DWProblem,
        solver_config: SolverConfig | None = None,
        relax: bool = False,
        timelimit: float = 2.0,
    ) -> PrimalHeuristicResult:
        """Runs ``recover_primal_from_pool`` over the collected proposals."""
        return recover_primal_from_pool(
            dw_problem=dw_problem,
            block_proposals=self.pools,
            solver_config=solver_config,
            relax=relax,
            timelimit=timelimit,
        )
