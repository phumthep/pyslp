"""Tests for Lagrangian Relaxation (LRConfig and LagrangianRelaxation)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from splitoptpy import (
    DantzigWolfe,
    DWConfig,
    DWProblem,
    LagrangianRelaxation,
    LinearProgram,
    LRConfig,
    SolverConfig,
    SolveStatus,
    create_solver,
)
from splitoptpy.problems.dantzig_wolfe import (
    generate_coupled_knapsack_milp,
    generate_random_block_lp,
    problem_01,
    problem_02,
)


def _solve_monolithic(lp: LinearProgram) -> float:
    with create_solver(lp, SolverConfig(backend="highs")) as solver:
        sol = solver.optimize()
        assert sol.status == SolveStatus.OPTIMAL
        assert sol.objval is not None
        return sol.objval


def test_lr_config_defaults_and_replace() -> None:
    cfg = LRConfig()
    assert cfg.step_rule == "polyak"
    assert cfg.max_iter == 200
    assert cfg.subproblem.backend == "highs"
    assert cfg.subproblem.warmstart is True

    updated = cfg.replace(step_rule="diminishing", max_iter=50, deflection=True)
    assert updated.step_rule == "diminishing"
    assert updated.max_iter == 50
    assert updated.deflection is True
    assert cfg.step_rule == "polyak"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iter": 0},
        {"step_rule": "unknown"},
        {"step_scale": 0.0},
        {"step_decay_offset": 0.0},
        {"step_decay_rate": -0.1},
        {"halve_patience": 0},
        {"min_step_scale": 0.0},
        {"gap_tol": -1.0},
        {"grad_tol": -1.0},
        {"max_workers": 0},
    ],
)
def test_lr_config_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        LRConfig(**kwargs)


def test_lr_problem_01_strong_duality() -> None:
    lp, dw_problem = problem_01()
    true_obj = _solve_monolithic(lp)

    cfg = LRConfig(
        max_iter=300,
        step_rule="polyak",
        step_scale=1.5,
        halve_patience=10,
        upper_bound=true_obj,
    )
    with LagrangianRelaxation(cfg) as lr:
        lr.fit(dw_problem)
        res = lr.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.dual_bound <= true_obj + 1e-6
    assert res.dual_bound == pytest.approx(true_obj, abs=1e-2)
    # All master constraints are '<=' -> multipliers must be >= 0.
    assert np.all(res.multipliers >= -1e-12)
    assert len(res.dual_bounds) == len(res.best_dual_bounds)
    assert res.best_dual_bounds[-1] == pytest.approx(res.dual_bound)

    df = res.to_dataframe("ergodic")
    assert list(df.index) == list(lp.var_names)


def test_lr_problem_02_with_unbounded_mov() -> None:
    lp, dw_problem = problem_02()
    true_obj = _solve_monolithic(lp)

    # Problem 02 has master-only variables with ub=+inf, testing automatic
    # unbounded MOV ray repair from init_multipliers = 0.
    cfg = LRConfig(
        max_iter=300,
        step_rule="polyak",
        step_scale=1.5,
        halve_patience=10,
    )
    with LagrangianRelaxation(cfg) as lr:
        lr.fit(dw_problem)
        res = lr.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.dual_bound <= true_obj + 1e-5
    assert res.dual_bound == pytest.approx(true_obj, rel=1e-2, abs=1e-2)


def test_lr_mixed_constraint_senses_projection_and_duality() -> None:
    # Block 0: 0 <= x0 <= 4, min -3 x0
    # Block 1: 0 <= x1 <= 4, min -2 x1
    # Master:
    #   x0 + x1 <= 5  ('L', mu_0 >= 0)
    #   x0 + x1 >= 3  ('G', mu_1 <= 0)
    #   x0 - x1 == 1  ('E', mu_2 free)
    # Optimal: x0 = 3, x1 = 2 -> obj = -9 - 4 = -13.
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

    cfg = LRConfig(
        max_iter=300,
        step_rule="polyak",
        step_scale=1.5,
        halve_patience=8,
        deflection=True,
    )
    with LagrangianRelaxation(cfg) as lr:
        lr.fit(dw_problem)
        res = lr.solve()

    assert res.multipliers[0] >= -1e-12
    assert res.multipliers[1] <= 1e-12
    assert res.dual_bound <= true_obj + 1e-5
    assert res.dual_bound == pytest.approx(true_obj, abs=5e-2)


@pytest.mark.parametrize(
    "step_rule", ["polyak", "diminishing", "normalized", "adam"]
)
@pytest.mark.parametrize("deflection", [False, True])
def test_lr_step_rules_and_deflection(
    step_rule: str,
    deflection: bool,
) -> None:
    lp, dw_problem = problem_01()
    true_obj = _solve_monolithic(lp)

    cfg = LRConfig(
        max_iter=250,
        step_rule=step_rule,  # type: ignore[arg-type]
        step_scale=1.0,
        step_decay_offset=1.0,
        step_decay_rate=0.1,
        halve_patience=10,
        deflection=deflection,
    )
    with LagrangianRelaxation(cfg) as lr:
        lr.fit(dw_problem)
        res = lr.solve()

    assert res.dual_bound <= true_obj + 1e-5
    assert res.dual_bound == pytest.approx(true_obj, rel=5e-2, abs=0.2)


def test_lr_parallel_matches_sequential_on_random_sparse_lp() -> None:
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

    base_cfg = LRConfig(
        max_iter=250,
        step_rule="polyak",
        step_scale=1.5,
        halve_patience=10,
        deflection=True,
    )
    with LagrangianRelaxation(base_cfg) as lr_seq:
        lr_seq.fit(dw_problem)
        res_seq = lr_seq.solve()

    par_cfg = base_cfg.replace(parallel_subproblems=True, max_workers=2)
    with LagrangianRelaxation(par_cfg) as lr_par:
        lr_par.fit(dw_problem)
        res_par = lr_par.solve()

    assert res_seq.dual_bound <= true_obj + 1e-4
    assert res_par.dual_bound == pytest.approx(res_seq.dual_bound, abs=1e-6)
    assert res_seq.dual_bound == pytest.approx(true_obj, rel=2e-2)


def test_lr_mip_dual_bound_matches_dw_convexification() -> None:
    # Fundamental theorem of Lagrangian duality:
    #   LP_relax <= max_mu L(mu) == DW_convexification <= MIP_opt
    dw_problem = generate_random_block_lp(
        n_blocks=3,
        block_rows=6,
        block_cols=8,
        master_rows=4,
        n_mov=0,
        density=0.35,
        integer=True,
        seed=101,
    )
    lp = dw_problem.to_linear_program()
    mip_opt = _solve_monolithic(lp)

    with DantzigWolfe(DWConfig(max_iter=150, rmp_gap_tol=1e-5)) as dw:
        dw.fit(dw_problem)
        dw_res = dw.solve()

    with LagrangianRelaxation(
        LRConfig(
            max_iter=400,
            step_rule="polyak",
            step_scale=1.5,
            halve_patience=12,
            deflection=True,
            upper_bound=mip_opt,
        )
    ) as lr:
        lr.fit(dw_problem)
        lr_res = lr.solve()

    assert lr_res.dual_bound <= dw_res.objval + 1e-4
    assert lr_res.dual_bound <= mip_opt + 1e-4
    assert lr_res.dual_bound == pytest.approx(dw_res.objval, rel=2e-2, abs=0.2)


def test_lr_repairs_unbounded_subproblem_ray() -> None:
    # Same unbounded-subproblem instance tested in DW:
    # Block 0: x0 - x1 <= 2 (unbounded ray (1, 1) at mu = 0)
    # Block 1: x2 <= 4
    # Master:  x0 + x1 + x2 <= 6 -> optimum -16.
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

    cfg = LRConfig(
        max_iter=200,
        step_rule="polyak",
        step_scale=1.5,
        halve_patience=8,
    )
    with LagrangianRelaxation(cfg) as lr:
        lr.fit(dw_problem)
        res = lr.solve()

    assert res.dual_bound <= -16.0 + 1e-5
    assert res.dual_bound == pytest.approx(-16.0, abs=0.1)


def test_lr_infeasible_subproblem_raises() -> None:
    lp = LinearProgram.from_arrays(
        c=[-1.0],
        A=np.array([[1.0], [1.0], [1.0]]),
        rhs=[5.0, 1.0, 3.0],
        senses=["L", "L", "G"],
    )
    dw_problem = DWProblem.from_linear_program(lp, np.array([0, 1, 1]))
    with LagrangianRelaxation() as lr:
        lr.fit(dw_problem)
        with pytest.raises(ValueError, match="infeasible"):
            lr.solve()


def test_lr_keeps_pure_mov_constraints_in_mov_subproblem() -> None:
    # Master row 0 couples block 0 (x0) and MOV (y0, y1): x0 + y0 <= 6.
    # Master row 1 involves ONLY MOVs: y0 + y1 <= 4 (must stay in MOV LP).
    # Block 0: 0 <= x0 <= 5.
    lp = LinearProgram.from_arrays(
        c=[-2.0, -3.0, -1.0],
        A=np.array(
            [
                [1.0, 1.0, 0.0],  # coupling master row
                [0.0, 1.0, 1.0],  # pure-MOV master row
                [1.0, 0.0, 0.0],  # block 0 row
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

    cfg = LRConfig(
        max_iter=150,
        step_rule="polyak",
        step_scale=1.5,
        upper_bound=true_obj,
    )
    with LagrangianRelaxation(cfg) as lr:
        lr.fit(dw_problem)
        assert len(lr._coupling_rows) == 1
        assert len(lr._pure_mov_rows) == 1
        res = lr.solve()

    assert res.dual_bound <= true_obj + 1e-5
    assert res.dual_bound == pytest.approx(true_obj, abs=1e-2)
    assert res.multipliers[1] == 0.0


def test_lr_faster_than_monolithic_on_coupled_knapsack_milp() -> None:
    """Shows LR outperforming monolithic HiGHS on a coupled binary MILP.

    On a strongly correlated 12-block x 8-variable coupled 0-1 knapsack MILP
    (96 binary vars, 4 global resource constraints), parallel Lagrangian
    Relaxation:
      1. Runs significantly faster than monolithic HiGHS branch-and-bound.
      2. Produces a dual lower bound strictly tighter than the LP relaxation
         and within 1% of the exact MIP optimum.
    """
    dw_problem = generate_coupled_knapsack_milp(
        n_blocks=12,
        block_vars=8,
        master_rows=4,
        seed=42,
    )
    lp = dw_problem.to_linear_program()

    with create_solver(lp, SolverConfig(backend="highs"), relax=True) as s_lp:
        lp_sol = s_lp.optimize()
        assert lp_sol.objval is not None

    t0_mip = time.perf_counter()
    with create_solver(lp, SolverConfig(backend="highs", mipgap=1e-4)) as s_mip:
        mip_sol = s_mip.optimize()
        assert mip_sol.status == SolveStatus.OPTIMAL
        assert mip_sol.objval is not None
    mip_wall = time.perf_counter() - t0_mip

    lr_cfg = LRConfig(
        max_iter=25,
        step_rule="adam",
        step_scale=0.6,
        step_decay_offset=1.0,
        step_decay_rate=0.05,
        parallel_subproblems=True,
        max_workers=4,
    )
    t0_lr = time.perf_counter()
    with LagrangianRelaxation(lr_cfg) as lr:
        lr.fit(dw_problem)
        lr_res = lr.solve()
    lr_wall = time.perf_counter() - t0_lr

    # Valid dual bound strictly tighter than LP relaxation and close to MIP opt.
    assert lr_res.dual_bound > lp_sol.objval + 10.0
    assert lr_res.dual_bound <= mip_sol.objval + 1e-4
    rel_gap = (mip_sol.objval - lr_res.dual_bound) / abs(mip_sol.objval) * 100.0
    assert rel_gap < 1.0

    # Parallel LR beats monolithic HiGHS branch-and-bound wall-clock time.
    assert lr_wall < mip_wall


def test_lr_mip_dual_bound_valid_with_loose_subproblem_mipgap() -> None:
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

    cfg = LRConfig(
        max_iter=40,
        step_rule="adam",
        step_scale=0.5,
        subproblem=SolverConfig(backend="highs", mipgap=0.3),
    )
    with LagrangianRelaxation(cfg) as lr:
        lr.fit(dw_problem)
        res = lr.solve()

    assert res.dual_bound <= mip_opt + 1e-4
