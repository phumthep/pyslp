"""Tests for Surrogate Level-Based Lagrangian Relaxation (SLBLR)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from splitoptpy import (
    DantzigWolfe,
    DWConfig,
    DWProblem,
    LinearProgram,
    SLBLRConfig,
    SolverConfig,
    SolveStatus,
    SurrogateLagrangianRelaxation,
    create_solver,
)
from splitoptpy.lr.slblr import (
    _BallDivergenceDetector,
    _LPDivergenceDetector,
)
from splitoptpy.problems.dantzig_wolfe import (
    bragin_example_1,
    generate_coupled_knapsack_milp,
    generate_gap_milp,
    generate_random_block_lp,
    problem_01,
    problem_02,
)


def _solve_monolithic(lp: LinearProgram, relax: bool = False) -> float:
    with create_solver(
        lp, SolverConfig(backend="highs"), relax=relax
    ) as solver:
        sol = solver.optimize()
        assert sol.status == SolveStatus.OPTIMAL
        assert sol.objval is not None
        return sol.objval


def test_slblr_config_defaults_and_replace() -> None:
    cfg = SLBLRConfig()
    assert cfg.max_iter == 500
    assert cfg.zeta == pytest.approx(2.0 / 3.0)
    assert cfg.nu == 0.0
    assert cfg.gamma is None
    assert cfg.batch_size == 1
    assert cfg.subproblem.backend == "highs"
    assert cfg.subproblem.warmstart is True

    updated = cfg.replace(nu=2.0, zeta=0.5, batch_size=4, max_iter=100)
    assert updated.nu == 2.0
    assert updated.zeta == 0.5
    assert updated.batch_size == 4
    assert updated.max_iter == 100
    assert cfg.nu == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iter": 0},
        {"zeta": 0.0},
        {"zeta": 1.0},
        {"nu": -0.1},
        {"gamma": 0.0},
        {"gamma": 2.0},
        {"init_stepsize": 0.0},
        {"batch_size": 0},
        {"eval_dual_every": 0},
        {"check_divergence_every": 0},
        {"max_window_size": 1},
        {"gap_tol": -1.0},
        {"grad_tol": -1.0},
        {"min_stepsize": -1e-6},
        {"max_workers": 0},
    ],
)
def test_slblr_config_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SLBLRConfig(**kwargs)


def test_lp_divergence_detector_exact_infeasibility_and_reset() -> None:
    lb = np.array([-np.inf, 0.0])
    ub = np.array([np.inf, np.inf])
    det = _LPDivergenceDetector(lb, ub)
    try:
        # Step 1: (0, 0) -> (1, 0) requires mu_0 >= 0.5.
        det.add_step(np.array([0.0, 0.0]), np.array([1.0, 0.0]), 1.0)
        assert det.is_feasible() is True

        # Step 2: (1, 0) -> (0, 0) requires mu_0 <= 0.5 (feasible at 0.5).
        det.add_step(np.array([1.0, 0.0]), np.array([0.0, 0.0]), 1.0)
        assert det.is_feasible() is True

        # Step 3: (0, 0) -> (-1, 0) requires mu_0 <= -0.5 -> infeasible!
        det.add_step(np.array([0.0, 0.0]), np.array([-1.0, 0.0]), 1.0)
        assert det.is_feasible() is False

        # Reset clears rows and restores feasibility.
        det.reset()
        assert det.window_size == 0
        det.add_step(np.array([0.0, 1.0]), np.array([0.0, 2.0]), 1.0)
        assert det.is_feasible() is True
    finally:
        det.close()


def test_ball_divergence_detector_handles_contraction_and_box_bounds() -> None:
    lb = np.array([0.0, 0.0])
    ub = np.array([np.inf, np.inf])
    det = _BallDivergenceDetector(lb, ub, nu=1.0)
    try:
        # Step 1: (0, 0) -> (1, 0) with s = 0.25 -> alpha^2 = 0.5.
        det.add_step(np.array([0.0, 0.0]), np.array([1.0, 0.0]), 0.25)
        assert det.is_feasible() is True

        # Reversing sharply back to (-1, 0) produces disjoint Apollonius balls.
        det.add_step(np.array([1.0, 0.0]), np.array([-1.0, 0.0]), 0.25)
        assert det.is_feasible() is False

        det.reset()
        assert det.window_size == 0
        # Moving toward a single target inside the non-negative box stays
        # feasible.
        det.add_step(np.array([0.0, 0.0]), np.array([0.5, 0.5]), 0.1)
        det.add_step(np.array([0.5, 0.5]), np.array([0.8, 0.8]), 0.1)
        assert det.is_feasible() is True
    finally:
        det.close()


@pytest.mark.parametrize(
    ("nu", "zeta"),
    [
        (0.0, 0.5),
        (0.0, 2.0 / 3.0),
        (2.0, 2.0 / 3.0),
    ],
)
def test_slblr_bragin_example_1_known_optimal_multipliers(
    nu: float,
    zeta: float,
) -> None:
    """Reproduces Bragin & Tucker (2022) Eqs. (23)-(25) / Fig. 2."""
    lp, dw_problem = bragin_example_1()
    mip_opt = _solve_monolithic(lp)
    assert mip_opt == pytest.approx(16.0, abs=1e-6)

    cfg = SLBLRConfig(
        max_iter=150,
        zeta=zeta,
        nu=nu,
        init_stepsize=0.02,
        eval_dual_every=6,
    )
    with SurrogateLagrangianRelaxation(cfg) as slblr:
        slblr.fit(dw_problem)
        res = slblr.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.level_updates >= 5
    # Exact dual optimum is q(mu*) = 15.6 at mu* = (-0.6, 0.0).
    assert res.dual_bound <= 15.6 + 1e-6
    assert res.dual_bound == pytest.approx(15.6, abs=2e-2)
    np.testing.assert_allclose(
        res.multipliers, np.array([-0.6, 0.0]), atol=2e-2
    )


@pytest.mark.parametrize("gap_type", ["D", "E"])
def test_slblr_gap_supplement_formulation_beats_lp_relaxation(
    gap_type: str,
) -> None:
    """Tests GAP formulation from Supplement Section 4.2 (Eqs. 33-35)."""
    dw_gap = generate_gap_milp(
        n_machines=5,
        n_jobs=18,
        gap_type=gap_type,
        seed=42,
    )
    lp_gap = dw_gap.to_linear_program()

    with create_solver(lp_gap, SolverConfig(backend="highs"), relax=True) as s:
        lp_sol = s.optimize()
        assert lp_sol.objval is not None
        lp_opt = lp_sol.objval
        # LP duals on the leading n_jobs assignment rows (negated to match
        # SplitOptPy's L(mu) = c^T x + mu^T (Ax - b) convention).
        init_mu = -s.get_duals()[: dw_gap.master_size]

    with DantzigWolfe(DWConfig(max_iter=150, rmp_gap_tol=1e-4)) as dw:
        dw.fit(dw_gap)
        dw_res = dw.solve()

    cfg = SLBLRConfig(
        max_iter=200,
        zeta=2.0 / 3.0,
        nu=0.5,
        init_stepsize=0.2,
        eval_dual_every=10,
    )
    with SurrogateLagrangianRelaxation(cfg) as slblr:
        slblr.fit(dw_gap, init_multipliers=init_mu)
        res = slblr.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.dual_bound <= dw_res.objval + 1e-4
    # Must achieve a dual bound close to DW convexification and >= LP bound.
    assert res.dual_bound >= lp_opt - 1e-2
    rel_gap_dw = (
        max(0.0, dw_res.objval - res.dual_bound) / abs(dw_res.objval) * 100.0
    )
    assert rel_gap_dw < 1.5


def test_slblr_problem_01_strong_duality() -> None:
    lp, dw_problem = problem_01()
    true_obj = _solve_monolithic(lp)

    cfg = SLBLRConfig(
        max_iter=250,
        zeta=2.0 / 3.0,
        nu=0.0,
        init_stepsize=0.2,
    )
    with SurrogateLagrangianRelaxation(cfg) as slblr:
        slblr.fit(dw_problem)
        res = slblr.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.dual_bound <= true_obj + 1e-6
    assert res.dual_bound == pytest.approx(true_obj, abs=5e-2)
    assert np.all(res.multipliers >= -1e-12)
    df = res.to_dataframe("ergodic")
    assert list(df.index) == list(lp.var_names)


def test_slblr_problem_02_with_unbounded_mov() -> None:
    lp, dw_problem = problem_02()
    true_obj = _solve_monolithic(lp)

    cfg = SLBLRConfig(
        max_iter=250,
        zeta=2.0 / 3.0,
        nu=0.0,
        init_stepsize=0.2,
    )
    with SurrogateLagrangianRelaxation(cfg) as slblr:
        slblr.fit(dw_problem)
        res = slblr.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.dual_bound <= true_obj + 1e-5
    assert res.dual_bound == pytest.approx(true_obj, rel=2e-2, abs=5e-2)


def test_slblr_mixed_constraint_senses_and_projection() -> None:
    lp = LinearProgram.from_arrays(
        c=[-3.0, -2.0],
        A=np.array(
            [
                [1.0, 1.0],
                [1.0, 1.0],
                [1.0, -1.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        ),
        rhs=[5.0, 3.0, 1.0, 4.0, 4.0],
        senses=["L", "G", "E", "L", "L"],
        var_names=["x0", "x1"],
        constr_names=["m_le", "m_ge", "m_eq", "b0", "b1"],
    )
    dw_problem = DWProblem.from_linear_program(lp, np.array([0, 0, 0, 1, 2]))
    true_obj = _solve_monolithic(lp)
    assert true_obj == pytest.approx(-13.0, abs=1e-6)

    cfg = SLBLRConfig(
        max_iter=250,
        zeta=2.0 / 3.0,
        nu=0.0,
        init_stepsize=0.2,
    )
    with SurrogateLagrangianRelaxation(cfg) as slblr:
        slblr.fit(dw_problem)
        res = slblr.solve()

    assert res.multipliers[0] >= -1e-12
    assert res.multipliers[1] <= 1e-12
    assert res.dual_bound <= true_obj + 1e-5
    assert res.dual_bound == pytest.approx(true_obj, abs=5e-2)


def test_slblr_repairs_unbounded_subproblem_ray() -> None:
    lp = LinearProgram.from_arrays(
        c=[-3.0, -2.0, -1.0],
        A=np.array(
            [
                [1.0, 1.0, 1.0],
                [1.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        ),
        rhs=[6.0, 2.0, 4.0],
        senses=["L", "L", "L"],
    )
    dw_problem = DWProblem.from_linear_program(lp, np.array([0, 1, 2]))

    cfg = SLBLRConfig(max_iter=200, zeta=2.0 / 3.0, nu=0.0, init_stepsize=0.2)
    with SurrogateLagrangianRelaxation(cfg) as slblr:
        slblr.fit(dw_problem)
        res = slblr.solve()

    assert res.dual_bound <= -16.0 + 1e-5
    assert res.dual_bound == pytest.approx(-16.0, abs=0.1)


def test_slblr_infeasible_subproblem_raises() -> None:
    lp = LinearProgram.from_arrays(
        c=[-1.0],
        A=np.array([[1.0], [1.0], [1.0]]),
        rhs=[5.0, 1.0, 3.0],
        senses=["L", "L", "G"],
    )
    dw_problem = DWProblem.from_linear_program(lp, np.array([0, 1, 1]))
    with SurrogateLagrangianRelaxation() as slblr:
        slblr.fit(dw_problem)
        with pytest.raises(ValueError, match="infeasible"):
            slblr.solve()


def test_slblr_keeps_pure_mov_constraints_in_mov_subproblem() -> None:
    lp = LinearProgram.from_arrays(
        c=[-2.0, -3.0, -1.0],
        A=np.array(
            [
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 1.0],
                [1.0, 0.0, 0.0],
            ]
        ),
        rhs=[6.0, 4.0, 5.0],
        senses=["L", "L", "L"],
        ub=[5.0, 10.0, 10.0],
        var_names=["x0", "y0", "y1"],
        constr_names=["m_couple", "m_pure_mov", "b0"],
    )
    dw_problem = DWProblem.from_linear_program(lp, np.array([0, 0, 1]))
    true_obj = _solve_monolithic(lp)

    cfg = SLBLRConfig(
        max_iter=150,
        zeta=2.0 / 3.0,
        nu=0.0,
        init_stepsize=0.2,
    )
    with SurrogateLagrangianRelaxation(cfg) as slblr:
        slblr.fit(dw_problem)
        assert len(slblr._coupling_rows) == 1
        assert len(slblr._pure_mov_rows) == 1
        res = slblr.solve()

    assert res.dual_bound <= true_obj + 1e-5
    assert res.dual_bound == pytest.approx(true_obj, abs=5e-2)
    assert res.multipliers[1] == 0.0


def test_slblr_parallel_minibatch_matches_sequential_on_random_lp() -> None:
    dw_problem = generate_random_block_lp(
        n_blocks=4,
        block_rows=10,
        block_cols=12,
        master_rows=6,
        n_mov=3,
        density=0.25,
        integer=False,
        seed=55,
    )
    lp = dw_problem.to_linear_program()
    true_obj = _solve_monolithic(lp)

    seq_cfg = SLBLRConfig(
        max_iter=200,
        zeta=2.0 / 3.0,
        nu=0.0,
        batch_size=2,
        init_stepsize=0.1,
    )
    with SurrogateLagrangianRelaxation(seq_cfg) as s_seq:
        s_seq.fit(dw_problem)
        res_seq = s_seq.solve()

    par_cfg = seq_cfg.replace(parallel_subproblems=True, max_workers=2)
    with SurrogateLagrangianRelaxation(par_cfg) as s_par:
        s_par.fit(dw_problem)
        res_par = s_par.solve()

    assert res_seq.dual_bound <= true_obj + 1e-4
    assert res_par.dual_bound == pytest.approx(res_seq.dual_bound, abs=1e-6)
    assert res_seq.dual_bound == pytest.approx(true_obj, rel=5e-2)


def test_slblr_coupled_knapsack_milp_tighter_than_lp_and_faster_than_mip() -> (
    None
):
    """SLBLR beats LP relaxation and monolithic HiGHS on coupled knapsack."""
    dw_problem = generate_coupled_knapsack_milp(
        n_blocks=12,
        block_vars=8,
        master_rows=4,
        seed=42,
    )
    lp = dw_problem.to_linear_program()
    lp_opt = _solve_monolithic(lp, relax=True)

    t0_mip = time.perf_counter()
    with create_solver(lp, SolverConfig(backend="highs", mipgap=1e-4)) as s_mip:
        mip_sol = s_mip.optimize()
        assert mip_sol.status == SolveStatus.OPTIMAL
        assert mip_sol.objval is not None
    mip_wall = time.perf_counter() - t0_mip

    cfg = SLBLRConfig(
        max_iter=60,
        zeta=2.0 / 3.0,
        nu=0.0,
        batch_size=4,
        init_stepsize=0.05,
        eval_dual_every=12,
        parallel_subproblems=True,
        max_workers=4,
    )
    t0_slblr = time.perf_counter()
    with SurrogateLagrangianRelaxation(cfg) as slblr:
        slblr.fit(dw_problem)
        res = slblr.solve()
    slblr_wall = time.perf_counter() - t0_slblr

    assert res.dual_bound > lp_opt + 10.0
    assert res.dual_bound <= mip_sol.objval + 1e-4
    rel_gap = (mip_sol.objval - res.dual_bound) / abs(mip_sol.objval) * 100.0
    assert rel_gap < 1.0
    assert slblr_wall < mip_wall


def test_slblr_mip_dual_bound_valid_with_loose_subproblem_mipgap() -> None:
    dw_problem = generate_random_block_lp(
        n_blocks=3,
        block_rows=6,
        block_cols=10,
        master_rows=4,
        n_mov=2,
        density=0.35,
        integer=True,
        seed=314,
    )
    lp = dw_problem.to_linear_program()
    mip_opt = _solve_monolithic(lp)

    cfg = SLBLRConfig(
        max_iter=40,
        zeta=2.0 / 3.0,
        nu=0.0,
        batch_size=1,
        init_stepsize=0.05,
        subproblem=SolverConfig(backend="highs", mipgap=0.3),
    )
    with SurrogateLagrangianRelaxation(cfg) as slblr:
        slblr.fit(dw_problem)
        res = slblr.solve()

    assert res.dual_bound <= mip_opt + 1e-4
