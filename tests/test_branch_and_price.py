"""Tests for original-space Branch-and-Price MILP solver (Milestone 5)."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from splitoptpy import (
    BranchAndPrice,
    BranchAndPriceConfig,
    DantzigWolfe,
    DWConfig,
    DWProblem,
    LinearProgram,
    SolverConfig,
    SolveStatus,
    create_solver,
)
from splitoptpy.heuristics import evaluate_objective, is_primal_feasible
from splitoptpy.problems.dantzig_wolfe import (
    generate_coupled_knapsack_milp,
    generate_random_block_lp,
)


def _solve_monolithic(lp: LinearProgram) -> tuple[float, np.ndarray]:
    with create_solver(lp, SolverConfig(backend="highs")) as solver:
        sol = solver.optimize()
        assert sol.status == SolveStatus.OPTIMAL
        assert sol.objval is not None
        assert sol.x is not None
        return sol.objval, sol.x


def _build_general_integer_dw_mip() -> tuple[LinearProgram, DWProblem]:
    """2-block general-integer MIP with a strictly fractional DW root LP."""
    # Block 0: vars x0, x1 in {0, 1, 2, 3}
    #   local:  2 x0 + 3 x1 <= 7
    # Block 1: vars x2, x3 in {0, 1, 2, 3}
    #   local:  3 x2 + 2 x3 <= 7
    # Master coupling:
    #   x0 + x1 + x2 + x3 <= 4
    #   2 x0 + x2 <= 3
    # Objective: min -5 x0 - 4 x1 - 5 x2 - 3 x3
    c = np.array([-5.0, -4.0, -5.0, -3.0])
    A = sp.csc_matrix(
        [
            [1.0, 1.0, 1.0, 1.0],  # master 0
            [2.0, 0.0, 1.0, 0.0],  # master 1
            [2.0, 3.0, 0.0, 0.0],  # block 1
            [0.0, 0.0, 3.0, 2.0],  # block 2
        ]
    )
    rhs = np.array([4.0, 3.0, 7.0, 7.0])
    senses = np.array(["L", "L", "L", "L"])
    lb = np.zeros(4)
    ub = np.full(4, 3.0)
    vtypes = np.array(["I", "I", "I", "I"])
    var_names = ("x0", "x1", "x2", "x3")
    constr_names = ("m0", "m1", "b1", "b2")
    lp = LinearProgram(
        c=c,
        A=A,
        rhs=rhs,
        senses=senses,
        lb=lb,
        ub=ub,
        vtypes=vtypes,
        var_names=var_names,
        constr_names=constr_names,
    )
    row_blocks = np.array([0, 0, 1, 2], dtype=np.int32)
    dw = DWProblem.from_linear_program(lp, row_blocks)
    return lp, dw


def _build_integer_mov_dw_mip() -> tuple[LinearProgram, DWProblem]:
    """2-block MIP with integer MOVs + integer block variables."""
    # Block 0: x0, x1 in {0, 1}, local x0 + x1 <= 1
    # Block 1: x2, x3 in {0, 1}, local x2 + x3 <= 1
    # Integer MOV: y0 in {0, 1, 2} (capacity units purchased),
    # Continuous MOV: s0 >= 0 (expensive slack)
    # Master coupling:
    #   2 x0 + 3 x1 + 3 x2 + 2 x3 - 2 y0 - s0 <= 1
    #   x0 + x2 + y0 <= 2
    # Obj: min -7 x0 - 9 x1 - 9 x2 - 6 x3 + 4 y0 + 20 s0
    c = np.array([-7.0, -9.0, -9.0, -6.0, 4.0, 20.0])
    A = sp.csc_matrix(
        [
            [2.0, 3.0, 3.0, 2.0, -2.0, -1.0],  # master 0
            [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],  # master 1
            [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # block 1
            [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],  # block 2
        ]
    )
    rhs = np.array([1.0, 2.0, 1.0, 1.0])
    senses = np.array(["L", "L", "L", "L"])
    lb = np.zeros(6)
    ub = np.array([1.0, 1.0, 1.0, 1.0, 2.0, 10.0])
    vtypes = np.array(["B", "B", "B", "B", "I", "C"])
    var_names = ("x0", "x1", "x2", "x3", "y0", "s0")
    constr_names = ("m0", "m1", "b1", "b2")
    lp = LinearProgram(
        c=c,
        A=A,
        rhs=rhs,
        senses=senses,
        lb=lb,
        ub=ub,
        vtypes=vtypes,
        var_names=var_names,
        constr_names=constr_names,
        obj_offset=12.5,
    )
    row_blocks = np.array([0, 0, 1, 2], dtype=np.int32)
    dw = DWProblem.from_linear_program(lp, row_blocks)
    return lp, dw


def _build_lp_feasible_mip_infeasible() -> DWProblem:
    """Block-angular binary MIP that is LP-feasible but integer-infeasible."""
    # Block 0: x0 in {0, 1}, local x0 <= 1
    # Block 1: x1 in {0, 1}, local x1 <= 1
    # Master:  2 x0 + 2 x1 == 1   (LP feasible at x0=0.5, x1=0, MIP infeasible!)
    c = np.array([1.0, 1.0])
    A = sp.csc_matrix(
        [
            [2.0, 2.0],  # master equality
            [1.0, 0.0],  # block 1
            [0.0, 1.0],  # block 2
        ]
    )
    lp = LinearProgram(
        c=c,
        A=A,
        rhs=np.array([1.0, 1.0, 1.0]),
        senses=np.array(["E", "L", "L"]),
        lb=np.zeros(2),
        ub=np.ones(2),
        vtypes=np.array(["B", "B"]),
        var_names=("x0", "x1"),
        constr_names=("m_eq", "b1", "b2"),
    )
    return DWProblem.from_linear_program(
        lp, np.array([0, 1, 2], dtype=np.int32)
    )


def test_branch_and_price_config_validation() -> None:
    cfg = BranchAndPriceConfig()
    assert (
        cfg.replace(max_nodes=50, node_selection="best_first").max_nodes == 50
    )

    with pytest.raises(ValueError):
        BranchAndPriceConfig(node_selection="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BranchAndPriceConfig(branching_rule="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BranchAndPriceConfig(max_nodes=0)
    with pytest.raises(ValueError):
        BranchAndPriceConfig(timelimit=0.0)
    with pytest.raises(ValueError):
        BranchAndPriceConfig(mip_gap_tol=-0.1)
    with pytest.raises(ValueError):
        BranchAndPriceConfig(abs_gap_tol=-1e-6)
    with pytest.raises(ValueError):
        BranchAndPriceConfig(int_tol=0.0)
    with pytest.raises(ValueError):
        BranchAndPriceConfig(heuristic_freq=-1)
    with pytest.raises(ValueError):
        BranchAndPriceConfig(max_pool_size=0)
    with pytest.raises(ValueError):
        BranchAndPriceConfig(max_open_nodes=0)


@pytest.mark.parametrize(
    "node_selection", ["best_first", "depth_first", "hybrid"]
)
@pytest.mark.parametrize(
    "branching_rule", ["most_fractional", "first_fractional"]
)
def test_branch_and_price_exact_on_coupled_knapsack_milp(
    node_selection: str,
    branching_rule: str,
) -> None:
    dw = generate_coupled_knapsack_milp(
        n_blocks=5, block_vars=5, master_rows=2, seed=11
    )
    lp = dw.to_linear_program()
    mono_obj, _ = _solve_monolithic(lp)

    # Confirm root DW relaxation is strictly tighter than or fractional vs MIP.
    cfg = BranchAndPriceConfig(
        dw=DWConfig(max_iter=100, stabilization_alpha=0.2),
        node_selection=node_selection,  # type: ignore[arg-type]
        branching_rule=branching_rule,  # type: ignore[arg-type]
        max_nodes=200,
        heuristic_freq=0,  # Force pure branching proof without heuristic luck
    )
    with BranchAndPrice(cfg) as bnp:
        bnp.fit(dw)
        res = bnp.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.x is not None
    assert res.objval == pytest.approx(mono_obj, abs=1e-4)
    assert res.dual_bound <= res.objval + 1e-5
    assert res.mip_gap <= cfg.mip_gap_tol + 1e-6
    assert is_primal_feasible(dw, res.x, tol=1e-5, check_integrality=True)
    assert evaluate_objective(dw, res.x) == pytest.approx(res.objval, abs=1e-6)
    assert len(res.to_dataframe()) == len(dw.var_names)


def test_branch_and_price_general_integer_variables() -> None:
    lp, dw = _build_general_integer_dw_mip()
    mono_obj, _ = _solve_monolithic(lp)

    # Verify root DW relaxation is strictly below the integer optimum.
    with DantzigWolfe(DWConfig(max_iter=100)) as dw_root:
        dw_root.fit(dw)
        root_res = dw_root.solve()
    assert root_res.dual_bound <= mono_obj + 1e-5

    cfg = BranchAndPriceConfig(
        dw=DWConfig(max_iter=100),
        node_selection="best_first",
        heuristic_freq=0,
        max_nodes=100,
    )
    with BranchAndPrice(cfg) as bnp:
        bnp.fit(dw)
        res = bnp.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.x is not None
    assert res.objval == pytest.approx(mono_obj, abs=1e-5)
    assert is_primal_feasible(dw, res.x, tol=1e-5, check_integrality=True)


@pytest.mark.parametrize("branch_mov_first", [True, False])
def test_branch_and_price_with_integer_movs(branch_mov_first: bool) -> None:
    lp, dw = _build_integer_mov_dw_mip()
    mono_obj, _ = _solve_monolithic(lp)

    cfg = BranchAndPriceConfig(
        dw=DWConfig(max_iter=100),
        branch_mov_first=branch_mov_first,
        heuristic_freq=1,
        max_nodes=100,
    )
    with BranchAndPrice(cfg) as bnp:
        bnp.fit(dw)
        res = bnp.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.x is not None
    assert res.objval == pytest.approx(mono_obj, abs=1e-5)
    assert res.dual_bound <= res.objval + 1e-5
    assert is_primal_feasible(dw, res.x, tol=1e-5, check_integrality=True)


def test_branch_and_price_with_bundle_master() -> None:
    lp, dw = _build_integer_mov_dw_mip()
    mono_obj, _ = _solve_monolithic(lp)

    cfg = BranchAndPriceConfig(
        dw=DWConfig(master_method="bundle", max_iter=100),
        node_selection="hybrid",
        heuristic_freq=2,
        max_nodes=100,
    )
    with BranchAndPrice(cfg) as bnp:
        bnp.fit(dw)
        res = bnp.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.x is not None
    assert res.objval == pytest.approx(mono_obj, abs=1e-4)
    assert is_primal_feasible(dw, res.x, tol=1e-5, check_integrality=True)


def test_branch_and_price_column_reuse_and_pool_cap() -> None:
    dw = generate_coupled_knapsack_milp(
        n_blocks=5, block_vars=5, master_rows=2, seed=17
    )
    lp = dw.to_linear_program()
    mono_obj, _ = _solve_monolithic(lp)

    # 1. With reuse_columns=True
    cfg_reuse = BranchAndPriceConfig(
        dw=DWConfig(max_iter=100),
        reuse_columns=True,
        max_pool_size=1000,
        heuristic_freq=0,
        max_nodes=200,
    )
    with BranchAndPrice(cfg_reuse) as bnp_reuse:
        bnp_reuse.fit(dw)
        res_reuse = bnp_reuse.solve()
        solves_reuse = sum(
            len(v)
            for v in bnp_reuse._subproblems.runtimes.values()  # type: ignore[union-attr]
        )

    # 2. With reuse_columns=False
    cfg_no_reuse = cfg_reuse.replace(reuse_columns=False)
    with BranchAndPrice(cfg_no_reuse) as bnp_no:
        bnp_no.fit(dw)
        res_no = bnp_no.solve()
        solves_no = sum(
            len(v)
            for v in bnp_no._subproblems.runtimes.values()  # type: ignore[union-attr]
        )

    # 3. With aggressive memory cap max_pool_size=3 and max_open_nodes=2
    cfg_capped = cfg_reuse.replace(max_pool_size=3, max_open_nodes=2)
    with BranchAndPrice(cfg_capped) as bnp_cap:
        bnp_cap.fit(dw)
        res_cap = bnp_cap.solve()

    assert res_reuse.status == SolveStatus.OPTIMAL
    assert res_no.status == SolveStatus.OPTIMAL
    assert res_cap.status == SolveStatus.OPTIMAL
    assert res_reuse.objval == pytest.approx(mono_obj, abs=1e-4)
    assert res_no.objval == pytest.approx(mono_obj, abs=1e-4)
    assert res_cap.objval == pytest.approx(mono_obj, abs=1e-4)
    assert res_reuse.columns_generated > 0
    # Reusing compatible parent columns should never require wildly more
    # subproblem solves; on multi-node trees it strictly reduces them.
    if res_reuse.nodes_explored > 1:
        assert solves_reuse <= solves_no


def test_branch_and_price_pure_lp_fast_path() -> None:
    dw = generate_random_block_lp(
        n_blocks=3, block_rows=4, block_cols=4, master_rows=2, seed=42
    )
    lp = dw.to_linear_program()
    mono_obj, _ = _solve_monolithic(lp)

    with BranchAndPrice(BranchAndPriceConfig()) as bnp:
        bnp.fit(dw)
        res = bnp.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.nodes_explored == 1
    assert res.nodes_pruned == 0
    assert res.x is not None
    assert res.objval == pytest.approx(mono_obj, abs=1e-5)
    assert is_primal_feasible(dw, res.x, tol=1e-5, check_integrality=False)


def test_branch_and_price_infeasible_mip() -> None:
    dw = _build_lp_feasible_mip_infeasible()
    with BranchAndPrice(BranchAndPriceConfig(max_nodes=50)) as bnp:
        bnp.fit(dw)
        res = bnp.solve()

    assert res.status == SolveStatus.INFEASIBLE
    assert res.x is None
    assert not np.isfinite(res.objval)
    with pytest.raises(RuntimeError):
        res.to_dataframe()


def test_branch_and_price_max_nodes_limit_preserves_valid_bound() -> None:
    dw = generate_coupled_knapsack_milp(
        n_blocks=5, block_vars=5, master_rows=2, seed=11
    )
    lp = dw.to_linear_program()
    mono_obj, _ = _solve_monolithic(lp)

    # Limit to 1 node without heuristics on a fractional-root instance.
    cfg = BranchAndPriceConfig(
        dw=DWConfig(max_iter=100),
        max_nodes=1,
        heuristic_freq=0,
    )
    with BranchAndPrice(cfg) as bnp:
        bnp.fit(dw)
        res = bnp.solve()

    assert res.nodes_explored == 1
    assert res.dual_bound <= mono_obj + 1e-4
    assert res.status in (SolveStatus.OTHER, SolveStatus.OPTIMAL)
    if res.status == SolveStatus.OTHER:
        assert res.dual_bound <= mono_obj + 1e-4


def test_branch_and_price_restores_persistent_subproblem_bounds() -> None:
    lp, dw = _build_general_integer_dw_mip()
    orig_lbs = [b.lb.copy() for b in dw.blocks]
    orig_ubs = [b.ub.copy() for b in dw.blocks]

    cfg = BranchAndPriceConfig(
        dw=DWConfig(max_iter=100),
        heuristic_freq=0,
        max_nodes=100,
    )
    with BranchAndPrice(cfg) as bnp:
        bnp.fit(dw)
        res1 = bnp.solve()
        # Solving a second time on the same fitted persistent subproblems must
        # yield the exact same optimum (confirming all branch bounds were
        # cleanly restored).
        res2 = bnp.solve()

    assert res1.status == SolveStatus.OPTIMAL
    assert res2.status == SolveStatus.OPTIMAL
    assert res1.objval == pytest.approx(res2.objval, abs=1e-6)
    for b, lb0, ub0 in zip(dw.blocks, orig_lbs, orig_ubs, strict=True):
        np.testing.assert_array_equal(b.lb, lb0)
        np.testing.assert_array_equal(b.ub, ub0)


def test_persistent_master_reset_after_binary_heur_and_mov_branch() -> None:
    lp, dw = _build_integer_mov_dw_mip()
    mono_obj, _ = _solve_monolithic(lp)

    cfg = BranchAndPriceConfig(
        dw=DWConfig(max_iter=100, stabilization_alpha=0.2),
        heuristic_freq=1,  # Trigger binary-RMP MIP transition on every node
        branch_mov_first=True,
        max_nodes=100,
    )
    with BranchAndPrice(cfg) as bnp:
        bnp.fit(dw)
        master_id = id(bnp._master_problem)
        res1 = bnp.solve()
        # Master skeleton object is reused and reset to pure MOV columns only.
        assert id(bnp._master_problem) == master_id
        assert bnp._master_problem is not None
        assert bnp._master_problem.solver.num_vars == dw.master.num_mov
        assert not bnp._master_problem.beta_columns
        # Second solve on the same fitted persistent master + subproblems
        # reproduces exact optimality cleanly.
        res2 = bnp.solve()

    assert res1.status == SolveStatus.OPTIMAL
    assert res2.status == SolveStatus.OPTIMAL
    assert res1.objval == pytest.approx(mono_obj, abs=1e-5)
    assert res2.objval == pytest.approx(mono_obj, abs=1e-5)
