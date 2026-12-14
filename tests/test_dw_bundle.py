"""End-to-end tests for Proximal Bundle Dual QP Dantzig-Wolfe master."""

from __future__ import annotations

import numpy as np
import pytest

from splitoptpy import (
    DantzigWolfe,
    DWConfig,
    DWProblem,
    LinearProgram,
    SolverConfig,
    SolveStatus,
    create_solver,
)
from splitoptpy.problems.dantzig_wolfe import (
    generate_random_block_lp,
    problem_01,
    problem_02,
)


def _solve_monolithic(lp: LinearProgram) -> tuple[float, np.ndarray]:
    with create_solver(lp, SolverConfig(backend="highs")) as solver:
        sol = solver.optimize()
        assert sol.status == SolveStatus.OPTIMAL
        assert sol.objval is not None
        assert sol.x is not None
        return sol.objval, sol.x


def _assert_feasible(
    lp: LinearProgram, x: np.ndarray, atol: float = 1e-5
) -> None:
    lhs = lp.A @ x
    for i, sense in enumerate(lp.senses):
        if sense == "L":
            assert lhs[i] <= lp.rhs[i] + atol
        elif sense == "G":
            assert lhs[i] >= lp.rhs[i] - atol
        else:
            assert lhs[i] == pytest.approx(lp.rhs[i], abs=atol)
    assert np.all(x >= lp.lb - atol)
    assert np.all(x <= lp.ub + atol)


def test_dw_bundle_config_validation() -> None:
    cfg = DWConfig(master_method="bundle")
    assert cfg.master_method == "bundle"
    assert cfg.bundle_init_weight == pytest.approx(0.1)

    bad_kwargs: list[dict[str, object]] = [
        {"master_method": "unknown"},
        {"bundle_init_weight": 0.0},
        {"bundle_min_weight": -1e-4},
        {"bundle_min_weight": 10.0, "bundle_max_weight": 1.0},
        {"bundle_serious_tol": 0.0},
        {"bundle_serious_tol": 0.5},
        {"bundle_serious_tol": 0.3, "bundle_reduce_tol": 0.2},
        {"bundle_min_increase": -1e-6},
        {"bundle_max_stalls": 0},
    ]
    for kwargs in bad_kwargs:
        with pytest.raises(ValueError):
            DWConfig(**kwargs)


def test_dw_bundle_problem_01_no_mov() -> None:
    lp, dw_problem = problem_01()
    true_obj, _ = _solve_monolithic(lp)

    cfg = DWConfig(
        master_method="bundle",
        max_iter=50,
        rmp_gap_tol=1e-5,
    )
    with DantzigWolfe(cfg) as dw:
        dw.fit(dw_problem)
        res = dw.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.objval == pytest.approx(-14.0, abs=1e-5)
    assert res.objval == pytest.approx(true_obj, abs=1e-5)
    assert res.dual_bound <= res.objval + 1e-5
    assert res.rmp_gap <= 1e-3
    _assert_feasible(lp, res.x)
    np.testing.assert_allclose(res.x, [4.0, 0.0, 2.0, 0.0], atol=1e-4)


def test_dw_bundle_problem_02_with_mov() -> None:
    lp, dw_problem = problem_02()
    true_obj, _ = _solve_monolithic(lp)

    cfg = DWConfig(
        master_method="bundle",
        max_iter=80,
        rmp_gap_tol=1e-5,
    )
    with DantzigWolfe(cfg) as dw:
        dw.fit(dw_problem)
        res = dw.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.objval == pytest.approx(true_obj, abs=1e-4)
    assert res.dual_bound <= res.objval + 1e-4
    _assert_feasible(lp, res.x)


@pytest.mark.parametrize("n_mov", [0, 5])
@pytest.mark.parametrize("parallel", [False, True])
def test_dw_bundle_random_sparse_lp_matches_monolithic(
    n_mov: int,
    parallel: bool,
) -> None:
    dw_problem = generate_random_block_lp(
        n_blocks=4,
        block_rows=10,
        block_cols=12,
        master_rows=6,
        n_mov=n_mov,
        density=0.25,
        integer=False,
        seed=500 + n_mov,
    )
    lp = dw_problem.to_linear_program()
    true_obj, _ = _solve_monolithic(lp)

    cfg = DWConfig(
        master_method="bundle",
        max_iter=150,
        rmp_gap_tol=1e-4,
        parallel_subproblems=parallel,
        max_workers=2 if parallel else None,
    )
    with DantzigWolfe(cfg) as dw:
        dw.fit(dw_problem)
        res = dw.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.objval == pytest.approx(true_obj, rel=1e-3, abs=1e-3)
    assert res.dual_bound <= res.objval + 1e-4
    _assert_feasible(lp, res.x)


def test_dw_bundle_all_five_mov_bound_cases() -> None:
    # Exercises all 5 MOV dual cases inside ProximalBundleMaster:
    #   y_fixed:  lb == ub == 1.0          (Case 1: fixed)
    #   y_free:   -inf .. +inf             (Case 2: free)
    #   y_lo:     0.5 .. +inf              (Case 3: lower-bounded nonzero)
    #   y_hi:     -inf .. 2.0              (Case 4: upper-bounded nonzero)
    #   y_box:    0.5 .. 3.0               (Case 5: finite box [lo, hi])
    lp = LinearProgram.from_arrays(
        c=[-4.0, -3.0, 2.0, 0.5, 1.5, -1.0, -2.5],
        A=np.array(
            [
                # Master row 0 (<=): x0 + x1 + y_fixed + y_free + y_box <= 6
                [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
                # Master row 1 (>=): x0 + y_lo + y_hi >= 2
                [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
                # Master row 2 (==): x1 - y_free + y_box == 2
                [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0],
                # Block 0 (<=): x0 <= 4
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                # Block 1 (<=): x1 <= 4
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ),
        rhs=[6.0, 2.0, 2.0, 4.0, 4.0],
        senses=["L", "G", "E", "L", "L"],
        lb=[0.0, 0.0, 1.0, -np.inf, 0.5, -np.inf, 0.5],
        ub=[4.0, 4.0, 1.0, np.inf, np.inf, 2.0, 3.0],
        var_names=["x0", "x1", "y_fix", "y_free", "y_lo", "y_hi", "y_box"],
        constr_names=["m0", "m1", "m2", "b0", "b1"],
    )
    dw_problem = DWProblem.from_linear_program(lp, np.array([0, 0, 0, 1, 2]))
    true_obj, _ = _solve_monolithic(lp)

    cfg = DWConfig(master_method="bundle", max_iter=80, rmp_gap_tol=1e-5)
    with DantzigWolfe(cfg) as dw:
        dw.fit(dw_problem)
        res = dw.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.objval == pytest.approx(true_obj, abs=1e-4)
    assert res.dual_bound <= res.objval + 1e-4
    _assert_feasible(lp, res.x)


def test_dw_bundle_handles_unbounded_subproblem_with_extreme_ray() -> None:
    lp = LinearProgram.from_arrays(
        c=[-3.0, -2.0, -1.0],
        A=np.array(
            [
                [1.0, 1.0, 1.0],  # master <= 6
                [1.0, -1.0, 0.0],  # block 0 (unbounded ray (1, 1))
                [0.0, 0.0, 1.0],  # block 1 <= 4
            ]
        ),
        rhs=[6.0, 2.0, 4.0],
        senses=["L", "L", "L"],
    )
    dw_problem = DWProblem.from_linear_program(lp, np.array([0, 1, 2]))
    true_obj, _ = _solve_monolithic(lp)

    cfg = DWConfig(master_method="bundle", max_iter=60, rmp_gap_tol=1e-5)
    with DantzigWolfe(cfg) as dw:
        dw.fit(dw_problem)
        res = dw.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.objval == pytest.approx(true_obj, abs=1e-4)
    assert res.objval == pytest.approx(-16.0, abs=1e-4)
    _assert_feasible(lp, res.x)


def test_dw_bundle_detects_infeasible_problem() -> None:
    lp = LinearProgram.from_arrays(
        c=[-1.0, -1.0],
        A=np.array(
            [
                [1.0, 1.0],  # master >= 10
                [1.0, 0.0],  # block 0 <= 2
                [0.0, 1.0],  # block 1 <= 2
            ]
        ),
        rhs=[10.0, 2.0, 2.0],
        senses=["G", "L", "L"],
    )
    dw_problem = DWProblem.from_linear_program(lp, np.array([0, 1, 2]))

    cfg = DWConfig(master_method="bundle", max_iter=50)
    with DantzigWolfe(cfg) as dw:
        dw.fit(dw_problem)
        with pytest.raises(ValueError, match="infeasible"):
            dw.solve()
        assert dw.dw_iter < 15


def test_dw_bundle_mip_convexification_integer_recovery_and_loose_gap() -> None:
    dw_problem = generate_random_block_lp(
        n_blocks=3,
        block_rows=6,
        block_cols=8,
        master_rows=4,
        n_mov=2,
        density=0.35,
        integer=True,
        seed=99,
    )
    lp = dw_problem.to_linear_program()
    mip_opt, _ = _solve_monolithic(lp)

    # Exact subproblems: bundle DW matches standard simplex DW convexification.
    with DantzigWolfe(DWConfig(max_iter=100, rmp_gap_tol=1e-5)) as dw_simp:
        dw_simp.fit(dw_problem)
        res_simp = dw_simp.solve()

    cfg_bundle = DWConfig(
        master_method="bundle",
        max_iter=100,
        rmp_gap_tol=1e-4,
    )
    with DantzigWolfe(cfg_bundle) as dw_bnd:
        dw_bnd.fit(dw_problem)
        res_bnd = dw_bnd.solve()
        assert res_bnd.status == SolveStatus.OPTIMAL
        assert res_bnd.objval == pytest.approx(
            res_simp.objval, rel=1e-3, abs=1e-3
        )
        assert res_bnd.dual_bound <= mip_opt + 1e-4

        int_obj = dw_bnd.reoptimize_with_binary_weights()
        assert int_obj is not None
        assert int_obj >= mip_opt - 1e-4
        _, int_df = dw_bnd.get_solution()
        block_vals = int_df["value"].to_numpy()[: 3 * 8]
        np.testing.assert_allclose(block_vals, np.round(block_vals), atol=1e-5)

    # Loose subproblem mipgap: certified dual_bound remains strictly <= mip_opt.
    cfg_loose = DWConfig(
        master_method="bundle",
        max_iter=80,
        rmp_gap_tol=1e-4,
        subproblem=SolverConfig(backend="highs", mipgap=0.3),
    )
    with DantzigWolfe(cfg_loose) as dw_loose:
        dw_loose.fit(dw_problem)
        res_loose = dw_loose.solve()
    assert res_loose.dual_bound <= mip_opt + 1e-4
    assert res_loose.dual_bound <= res_loose.objval + 1e-4
