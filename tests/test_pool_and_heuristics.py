"""Tests for column pool management and active primal heuristics."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from splitoptpy import (
    CuttingPlaneLR,
    CuttingPlaneLRConfig,
    DantzigWolfe,
    DWConfig,
    DWProblem,
    LagrangianRelaxation,
    LinearProgram,
    LRConfig,
    SLBLRConfig,
    SolverConfig,
    SolveStatus,
    SurrogateLagrangianRelaxation,
    create_solver,
    recover_primal_by_repricing,
    recover_primal_from_pool,
)
from splitoptpy.heuristics import is_primal_feasible
from splitoptpy.optim import HighsBackend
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


def test_highs_reduced_costs_and_delete_columns() -> None:
    # min -3 x0 - 2 x1 - 1 x2  s.t.  x0 + x1 + x2 <= 5, 0 <= x <= 10
    # Optimum: x0 = 5, x1 = 0, x2 = 0 (obj = -15, rc = [0, 1, 2]).
    backend = HighsBackend.from_parts(
        c=np.array([-3.0, -2.0, -1.0]),
        A=sp.csc_matrix([[1.0, 1.0, 1.0]]),
        rhs=np.array([5.0]),
        senses=np.array(["L"]),
        lb=np.zeros(3),
        ub=np.full(3, 10.0),
        vtypes=np.array(["C", "C", "C"]),
        var_names=["x0", "x1", "x2"],
        constr_names=["cap"],
    )
    with backend:
        sol1 = backend.optimize()
        assert sol1.status == SolveStatus.OPTIMAL
        rc = backend.get_reduced_costs()
        np.testing.assert_allclose(rc, [0.0, 1.0, 2.0], atol=1e-6)

        # Delete non-basic column x1 (index 1); x2 shifts left to index 1.
        backend.delete_columns(np.array([1], dtype=np.int32))
        assert backend.num_vars == 2
        assert backend.var_names == ("x0", "x2")

        sol2 = backend.optimize()
        assert sol2.status == SolveStatus.OPTIMAL
        assert sol2.objval == pytest.approx(-15.0, abs=1e-6)
        np.testing.assert_allclose(sol2.x, [5.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(
            backend.get_reduced_costs(), [0.0, 2.0], atol=1e-6
        )


def test_milestone4_config_validation() -> None:
    with pytest.raises(ValueError):
        DWConfig(col_age_limit=0)
    with pytest.raises(ValueError):
        LRConfig(heuristic_freq=-1)
    with pytest.raises(ValueError):
        SLBLRConfig(heuristic_freq=-1)
    with pytest.raises(ValueError):
        CuttingPlaneLRConfig(heuristic_freq=-1)


@pytest.mark.parametrize("stabilization_alpha", [0.0, 0.3])
def test_dw_column_aging_and_pool_pricing_converge_exactly(
    stabilization_alpha: float,
) -> None:
    dw_problem = generate_random_block_lp(
        n_blocks=5,
        block_rows=10,
        block_cols=14,
        master_rows=8,
        n_mov=4,
        density=0.25,
        integer=False,
        seed=909,
    )
    lp = dw_problem.to_linear_program()
    true_obj, _ = _solve_monolithic(lp)

    cfg = DWConfig(
        max_iter=200,
        rmp_gap_tol=1e-5,
        stabilization_alpha=stabilization_alpha,
        col_age_limit=2,
        pool_pricing=True,
    )
    with DantzigWolfe(cfg) as dw:
        dw.fit(dw_problem)
        res = dw.solve()
        assert dw.master_problem is not None
        assert dw.master_problem.columns_removed_total > 0

    assert res.status == SolveStatus.OPTIMAL
    assert res.objval == pytest.approx(true_obj, rel=1e-4, abs=1e-4)
    assert res.dual_bound <= res.objval + 1e-4
    assert is_primal_feasible(
        dw_problem, res.x, tol=1e-4, check_integrality=False
    )


def test_dw_repricing_rounding_recovers_feasible_mixed_integer_solution() -> (
    None
):
    # Mixed-integer block problem with both binary and continuous variables
    # where rounding integers requires continuous re-pricing for feasibility.
    lp = LinearProgram.from_arrays(
        c=[-5.0, -1.0, -4.0, -1.5, -2.0],
        A=np.array(
            [
                # Master coupling: 2*b0 + c0 + 2*b1 + c1 + y <= 5.5
                [2.0, 1.0, 2.0, 1.0, 1.0],
                # Master demand:   c0 + c1 + y >= 2.0
                [0.0, 1.0, 0.0, 1.0, 1.0],
                # Block 0: c0 <= 2*b0 + 0.5
                [-2.0, 1.0, 0.0, 0.0, 0.0],
                # Block 1: c1 <= 2*b1 + 0.5
                [0.0, 0.0, -2.0, 1.0, 0.0],
            ]
        ),
        rhs=[5.5, 2.0, 0.5, 0.5],
        senses=["L", "G", "L", "L"],
        lb=[0.0, 0.0, 0.0, 0.0, 0.0],
        ub=[1.0, 3.0, 1.0, 3.0, 2.0],
        vtypes=["B", "C", "B", "C", "C"],
        var_names=["b0", "c0", "b1", "c1", "y"],
        constr_names=["m_cap", "m_dem", "blk0", "blk1"],
    )
    dw_problem = DWProblem.from_linear_program(lp, np.array([0, 0, 1, 2]))
    mip_opt, _ = _solve_monolithic(lp)

    with DantzigWolfe(DWConfig(max_iter=80, rmp_gap_tol=1e-5)) as dw:
        dw.fit(dw_problem)
        res = dw.solve()
        assert res.objval <= mip_opt + 1e-5

        h_res = dw.reoptimize_with_repricing_rounding()

    assert h_res.feasible is True
    assert h_res.objval is not None
    assert h_res.x is not None
    assert h_res.objval >= mip_opt - 1e-5
    assert is_primal_feasible(
        dw_problem, h_res.x, tol=1e-5, check_integrality=True
    )


def test_repricing_heuristic_partial_fixing_fallback_on_tight_mip() -> None:
    # Tight equality-coupled binary MIP where blind rounding of a fractional
    # reference vector [0.6, 0.6] -> [1, 1] violates x0 + x1 <= 1, triggering
    # the partial-fixing MIP fallback.
    lp = LinearProgram.from_arrays(
        c=[-3.0, -2.0],
        A=np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]),
        rhs=[1.0, 1.0, 1.0],
        senses=["L", "L", "L"],
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
        vtypes=["B", "B"],
    )
    dw_problem = DWProblem.from_linear_program(lp, np.array([0, 1, 2]))
    x_frac = np.array([0.6, 0.6], dtype=np.float64)

    h_res = recover_primal_by_repricing(
        dw_problem, x_frac, fallback_partial_mip=True
    )
    assert h_res.feasible is True
    assert h_res.method == "partial_fixing_mip"
    assert h_res.objval == pytest.approx(-3.0, abs=1e-6)
    assert h_res.x is not None
    assert is_primal_feasible(
        dw_problem, h_res.x, tol=1e-6, check_integrality=True
    )


def test_recover_primal_from_pool_standalone() -> None:
    dw_problem = generate_coupled_knapsack_milp(
        n_blocks=4, block_vars=6, master_rows=3, seed=11
    )
    lp = dw_problem.to_linear_program()
    mip_opt, _ = _solve_monolithic(lp)

    # Supply feasible zero vectors plus random binary corners for each block.
    rng = np.random.default_rng(11)
    pools = []
    for block in dw_problem.blocks:
        cands = [np.zeros(block.num_vars, dtype=np.float64)]
        for _ in range(10):
            cand = rng.integers(0, 2, size=block.num_vars).astype(np.float64)
            if np.all(block.A_block @ cand <= block.rhs + 1e-8):
                cands.append(cand)
        pools.append(cands)

    h_res = recover_primal_from_pool(dw_problem, pools)
    assert h_res.feasible is True
    assert h_res.objval is not None
    assert h_res.x is not None
    assert h_res.objval >= mip_opt - 1e-5
    assert is_primal_feasible(
        dw_problem, h_res.x, tol=1e-5, check_integrality=True
    )


def test_active_primal_heuristic_discovers_ub_in_all_lr_solvers() -> None:
    # Coupled binary knapsack MILP where subproblem vertices rarely satisfy all
    # master rows simultaneously, so passive checking misses primal UBs.
    dw_problem = generate_coupled_knapsack_milp(
        n_blocks=6, block_vars=6, master_rows=3, seed=21
    )
    lp = dw_problem.to_linear_program()
    mip_opt, _ = _solve_monolithic(lp)

    # 1. CuttingPlaneLR with heuristic_freq=3
    with CuttingPlaneLR(
        CuttingPlaneLRConfig(max_iter=30, heuristic_freq=3, dual_gap_tol=1e-4)
    ) as cplr:
        cplr.fit(dw_problem)
        cp_res = cplr.solve()
    assert cp_res.upper_bound is not None
    assert cp_res.x_feasible is not None
    assert cp_res.dual_bound <= mip_opt + 1e-4
    assert cp_res.upper_bound >= mip_opt - 1e-4
    assert is_primal_feasible(
        dw_problem, cp_res.x_feasible, tol=1e-5, check_integrality=True
    )

    # 2. Subgradient LR with heuristic_freq=5
    with LagrangianRelaxation(
        LRConfig(
            max_iter=25,
            step_rule="adam",
            step_scale=0.5,
            heuristic_freq=5,
        )
    ) as lr:
        lr.fit(dw_problem)
        lr_res = lr.solve()
    assert lr_res.upper_bound is not None
    assert lr_res.x_feasible is not None
    assert lr_res.dual_bound <= mip_opt + 1e-4
    assert lr_res.upper_bound >= mip_opt - 1e-4
    assert is_primal_feasible(
        dw_problem, lr_res.x_feasible, tol=1e-5, check_integrality=True
    )

    # 3. SLBLR with heuristic_freq=10
    with SurrogateLagrangianRelaxation(
        SLBLRConfig(
            max_iter=30,
            init_stepsize=0.05,
            heuristic_freq=10,
        )
    ) as slblr:
        slblr.fit(dw_problem)
        sl_res = slblr.solve()
    assert sl_res.upper_bound is not None
    assert sl_res.x_feasible is not None
    assert sl_res.dual_bound <= mip_opt + 1e-4
    assert sl_res.upper_bound >= mip_opt - 1e-4
    assert is_primal_feasible(
        dw_problem, sl_res.x_feasible, tol=1e-5, check_integrality=True
    )
