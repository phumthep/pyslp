"""Tests for vectorized HiGHS (and optional Gurobi) solver backends."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from splitoptpy.config import SolverConfig
from splitoptpy.optim import (
    HighsBackend,
    Proposal,
    SolveStatus,
    create_solver,
)
from splitoptpy.problem_class import LinearProgram
from splitoptpy.problems.dantzig_wolfe import problem_01 as dw_problem_01
from splitoptpy.problems.simple import infeasible_problem, unbounded_problem
from splitoptpy.problems.simple import problem_02 as simple_02


def test_highs_optimal_primal_and_duals() -> None:
    lp, _ = dw_problem_01()
    with create_solver(lp, SolverConfig(backend="highs")) as solver:
        sol = solver.optimize()
        assert sol.status == SolveStatus.OPTIMAL
        assert sol.is_ray is False
        assert sol.objval == pytest.approx(-14.0, abs=1e-7)
        np.testing.assert_allclose(sol.x, [4.0, 0.0, 2.0, 0.0], atol=1e-7)

        duals = solver.get_duals()
        assert duals.shape == (lp.num_constrs,)
        # Strong duality: dual^T rhs == primal objval for <= constraints.
        assert float(duals @ lp.rhs) == pytest.approx(sol.objval, abs=1e-6)
        assert np.all(duals <= 1e-9)


def test_highs_infeasible_farkas_ray_sign_convention() -> None:
    lp = infeasible_problem()
    with create_solver(lp, SolverConfig(backend="highs")) as solver:
        sol = solver.optimize()
        assert sol.status == SolveStatus.INFEASIBLE
        assert sol.x is None
        farkas = solver.get_duals()
        assert farkas.shape == (lp.num_constrs,)
        # Canonical Farkas certificate: f^T A >= 0 (for x >= 0) and f^T b < 0.
        assert np.all(farkas @ lp.A.toarray() >= -1e-9)
        assert float(farkas @ lp.rhs) < -1e-9


def test_highs_unbounded_primal_ray() -> None:
    lp = unbounded_problem()
    with create_solver(lp, SolverConfig(backend="highs")) as solver:
        sol = solver.optimize()
        assert sol.status == SolveStatus.UNBOUNDED
        assert sol.is_ray is True
        assert sol.x is not None
        # Ray must satisfy c^T r < 0, A r <= 0, r >= 0.
        assert float(lp.c @ sol.x) < -1e-9
        assert np.all(lp.A @ sol.x <= 1e-9)
        assert np.all(sol.x >= -1e-9)

        prop = Proposal.from_solution(sol, dw_iter=1, block_id=0)
        assert prop.is_ray is True
        assert prop.objval is None


def test_highs_batch_objective_update_and_column_addition() -> None:
    lp = simple_02()
    with create_solver(lp, SolverConfig(backend="highs")) as solver:
        sol1 = solver.optimize()
        assert sol1.status == SolveStatus.OPTIMAL

        # Flip objective signs so x = 0 becomes optimal.
        solver.set_objective(np.array([1.0, 1.0, 1.0, 1.0]))
        sol2 = solver.optimize()
        assert sol2.objval == pytest.approx(0.0, abs=1e-7)
        np.testing.assert_allclose(sol2.x, [0.0, 0.0, 0.0, 0.0], atol=1e-7)

        # Add a new lucrative variable constrained by row 0 (<= 10).
        col_idx = solver.add_column(
            obj=-10.0,
            row_indices=np.array([0], dtype=np.int32),
            row_values=np.array([1.0]),
            lb=0.0,
            ub=np.inf,
            name="bonus",
        )
        assert col_idx == 4
        assert solver.num_vars == 5
        sol3 = solver.optimize()
        assert sol3.objval == pytest.approx(-100.0, abs=1e-7)
        assert sol3.x[4] == pytest.approx(10.0, abs=1e-7)


def test_highs_zero_column_master_and_add_column() -> None:
    # Mimics a master problem with 2 coupling <= rows + 2 convexity = rows.
    backend = HighsBackend.from_parts(
        c=np.empty(0, dtype=np.float64),
        A=sp.csc_matrix((4, 0), dtype=np.float64),
        rhs=np.array([6.0, 4.0, 1.0, 1.0]),
        senses=np.array(["L", "L", "E", "E"]),
        lb=np.empty(0, dtype=np.float64),
        ub=np.empty(0, dtype=np.float64),
        vtypes=np.empty(0, dtype="<U1"),
        var_names=[],
        constr_names=["m0", "m1", "convex_0", "convex_1"],
    )
    with backend:
        backend.add_column(
            obj=-8.0,
            row_indices=np.array([0, 2], dtype=np.int32),
            row_values=np.array([4.0, 1.0]),
            name="B(0,0)",
        )
        backend.add_column(
            obj=-6.0,
            row_indices=np.array([0, 1, 3], dtype=np.int32),
            row_values=np.array([2.0, 4.0, 1.0]),
            name="B(1,0)",
        )
        sol = backend.optimize()
        assert sol.status == SolveStatus.OPTIMAL
        assert sol.objval == pytest.approx(-14.0, abs=1e-7)


def test_highs_mip_relax_and_fix_vars() -> None:
    # min -3x - 2y s.t. 2x + 2y <= 3, x,y in {0, 1}
    # MIP optimum: x=1, y=0 -> obj=-3. LP relaxation: x=1, y=0.5 -> obj=-4.
    lp = LinearProgram.from_arrays(
        c=[-3.0, -2.0],
        A=np.array([[2.0, 2.0]]),
        rhs=[3.0],
        senses=["L"],
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
        vtypes=["B", "B"],
    )
    with create_solver(lp, SolverConfig(backend="highs")) as solver:
        mip_sol = solver.optimize()
        assert mip_sol.objval == pytest.approx(-3.0, abs=1e-7)

        solver.relax()
        lp_sol = solver.optimize()
        assert lp_sol.objval == pytest.approx(-4.0, abs=1e-7)

        solver.fix_vars(
            np.array([0], dtype=np.int32), np.array([0.0], dtype=np.float64)
        )
        fixed_sol = solver.optimize()
        assert fixed_sol.objval == pytest.approx(-2.0, abs=1e-7)
        assert fixed_sol.dual_bound == pytest.approx(-2.0, abs=1e-7)
        np.testing.assert_allclose(fixed_sol.x, [0.0, 1.0], atol=1e-7)


def test_highs_mip_returns_certified_dual_bound_with_loose_mipgap() -> None:
    # Build a multi-item knapsack MIP and solve with a loose mipgap=0.5.
    # The returned dual_bound must never exceed the true MIP optimum or objval.
    rng = np.random.default_rng(7)
    n = 30
    weights = rng.integers(5, 25, size=n).astype(np.float64)
    values = -(weights + rng.integers(1, 10, size=n).astype(np.float64))
    lp = LinearProgram.from_arrays(
        c=values,
        A=weights.reshape(1, -1),
        rhs=[float(0.5 * np.sum(weights))],
        senses=["L"],
        lb=np.zeros(n),
        ub=np.ones(n),
        vtypes=["B"] * n,
    )
    with create_solver(lp, SolverConfig(backend="highs", mipgap=0.0)) as exact:
        exact_sol = exact.optimize()
        assert exact_sol.status == SolveStatus.OPTIMAL
        assert exact_sol.objval is not None
        assert exact_sol.dual_bound == pytest.approx(exact_sol.objval, abs=1e-6)

    with create_solver(lp, SolverConfig(backend="highs", mipgap=0.5)) as loose:
        loose_sol = loose.optimize()
        assert loose_sol.status == SolveStatus.OPTIMAL
        assert loose_sol.objval is not None
        assert loose_sol.dual_bound is not None
        assert loose_sol.dual_bound <= exact_sol.objval + 1e-6
        assert loose_sol.dual_bound <= loose_sol.objval + 1e-6


def test_highs_add_row_set_var_bounds_and_lp_method() -> None:
    # Start with min -x - 2y on [0, 10]^2, no constraints -> obj = -30.
    backend = HighsBackend.from_parts(
        c=np.array([-1.0, -2.0]),
        A=sp.csc_matrix((0, 2), dtype=np.float64),
        rhs=np.empty(0, dtype=np.float64),
        senses=np.empty(0, dtype="<U1"),
        lb=np.array([0.0, 0.0]),
        ub=np.array([10.0, 10.0]),
        vtypes=np.array(["C", "C"]),
        var_names=["x", "y"],
        constr_names=[],
    )
    with backend:
        # Add constraint x + y <= 4 -> opt x=0, y=4, obj=-8.
        row_idx = backend.add_row(
            col_indices=np.array([0, 1], dtype=np.int32),
            col_values=np.array([1.0, 1.0]),
            lb=-np.inf,
            ub=4.0,
            name="cap",
        )
        assert row_idx == 0
        assert backend.num_constrs == 1
        sol1 = backend.optimize()
        assert sol1.status == SolveStatus.OPTIMAL
        assert sol1.objval == pytest.approx(-8.0, abs=1e-6)

        # Tighten y <= 2 via set_var_bounds -> opt x=2, y=2, obj=-6.
        backend.set_var_bounds(
            col_indices=np.array([0, 1], dtype=np.int32),
            lb=np.array([0.0, 0.0]),
            ub=np.array([10.0, 2.0]),
        )
        backend.set_lp_method("barrier", crossover=False)
        sol2 = backend.optimize()
        assert sol2.status == SolveStatus.OPTIMAL
        assert sol2.objval == pytest.approx(-6.0, abs=1e-5)
        np.testing.assert_allclose(sol2.x, [2.0, 2.0], atol=1e-4)
