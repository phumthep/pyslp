"""Tests for 2-block Sharing ADMM (ADMMConfig and ADMM)."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from splitoptpy import (
    ADMM,
    ADMMConfig,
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


def _solve_monolithic(lp: LinearProgram, relax: bool = False) -> float:
    with create_solver(
        lp, SolverConfig(backend="highs"), relax=relax
    ) as solver:
        sol = solver.optimize()
        assert sol.status == SolveStatus.OPTIMAL
        assert sol.objval is not None
        return sol.objval


def _assert_feasible(
    lp: LinearProgram, x: np.ndarray, atol: float = 1e-3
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


def test_admm_config_defaults_and_replace() -> None:
    cfg = ADMMConfig()
    assert cfg.max_iter == 500
    assert cfg.rho == 1.0
    assert cfg.adaptive_rho is True
    assert cfg.over_relaxation == 1.5
    assert cfg.relax_subproblems is True

    updated = cfg.replace(rho=5.0, over_relaxation=1.7, max_iter=200)
    assert updated.rho == 5.0
    assert updated.over_relaxation == 1.7
    assert updated.max_iter == 200
    assert cfg.rho == 1.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iter": 0},
        {"rho": 0.0},
        {"rho_mu": 1.0},
        {"rho_tau": 1.0},
        {"over_relaxation": 0.0},
        {"over_relaxation": 2.0},
        {"abs_tol": 0.0},
        {"rel_tol": -1e-4},
        {"max_workers": 0},
    ],
)
def test_admm_config_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ADMMConfig(**kwargs)


def test_highs_backend_set_hessian_qp() -> None:
    # min 0.5 * (2 x0^2 + 2 x0 x1 + 2 x1^2) - 4 x0 - 4 x1 s.t. x0 + x1 <= 3
    lp = LinearProgram.from_arrays(
        c=[-4.0, -4.0],
        A=np.array([[1.0, 1.0]]),
        rhs=[3.0],
        senses=["L"],
    )
    hess = sp.csc_matrix([[2.0, 1.0], [1.0, 2.0]])
    with create_solver(lp, SolverConfig(backend="highs")) as solver:
        solver.set_hessian(hess)
        sol = solver.optimize()
        assert sol.status == SolveStatus.OPTIMAL
        assert sol.objval == pytest.approx(-16.0 / 3.0, abs=1e-6)
        np.testing.assert_allclose(sol.x, [4.0 / 3.0, 4.0 / 3.0], atol=1e-5)


def test_admm_problem_01_closed_form_z_projection() -> None:
    lp, dw_problem = problem_01()
    true_obj = _solve_monolithic(lp)

    cfg = ADMMConfig(max_iter=300, abs_tol=1e-5, rel_tol=1e-5)
    with ADMM(cfg) as admm:
        admm.fit(dw_problem)
        res = admm.solve()

    assert res.converged is True
    assert res.status == SolveStatus.OPTIMAL
    assert res.objval == pytest.approx(true_obj, abs=1e-3)
    assert res.objval == pytest.approx(-14.0, abs=1e-3)
    _assert_feasible(lp, res.x, atol=1e-3)
    np.testing.assert_allclose(res.x, [4.0, 0.0, 2.0, 0.0], atol=1e-2)

    df = res.to_dataframe()
    assert list(df.index) == list(lp.var_names)


def test_admm_problem_02_with_mov_diagonal_z_qp() -> None:
    lp, dw_problem = problem_02()
    true_obj = _solve_monolithic(lp)

    cfg = ADMMConfig(max_iter=400, abs_tol=1e-5, rel_tol=1e-5)
    with ADMM(cfg) as admm:
        admm.fit(dw_problem)
        res = admm.solve()

    assert res.converged is True
    assert res.objval == pytest.approx(true_obj, abs=1e-2)
    _assert_feasible(lp, res.x, atol=1e-2)


def test_admm_mixed_senses_and_pure_mov_constraints() -> None:
    # Block 0: 0 <= x0 <= 4
    # Block 1: 0 <= x1 <= 4
    # MOV:     0 <= y0 <= 5, 0 <= y1 <= 5, pure-MOV row: y0 + y1 <= 3
    # Master coupling:
    #   x0 + x1 + y0 <= 6 ('L')
    #   x0 + x1      >= 2 ('G')
    #   x0 - x1      == 1 ('E')
    lp = LinearProgram.from_arrays(
        c=[-3.0, -2.0, -4.0, -1.0],
        A=np.array(
            [
                [1.0, 1.0, 1.0, 0.0],  # coupling 'L'
                [1.0, 1.0, 0.0, 0.0],  # coupling 'G'
                [1.0, -1.0, 0.0, 0.0],  # coupling 'E'
                [0.0, 0.0, 1.0, 1.0],  # pure-MOV 'L'
                [1.0, 0.0, 0.0, 0.0],  # block 0
                [0.0, 1.0, 0.0, 0.0],  # block 1
            ]
        ),
        rhs=[6.0, 2.0, 1.0, 3.0, 4.0, 4.0],
        senses=["L", "G", "E", "L", "L", "L"],
        ub=[4.0, 4.0, 5.0, 5.0],
        var_names=["x0", "x1", "y0", "y1"],
        constr_names=["m_le", "m_ge", "m_eq", "m_pure", "b0", "b1"],
    )
    dw_problem = DWProblem.from_linear_program(lp, np.array([0, 0, 0, 0, 1, 2]))
    true_obj = _solve_monolithic(lp)

    cfg = ADMMConfig(max_iter=400, abs_tol=1e-5, rel_tol=1e-5)
    with ADMM(cfg) as admm:
        admm.fit(dw_problem)
        assert len(admm._coupling_rows) == 3
        assert len(admm._pure_mov_rows) == 1
        res = admm.solve()

    assert res.converged is True
    assert res.objval == pytest.approx(true_obj, abs=1e-2)
    _assert_feasible(lp, res.x, atol=1e-2)


@pytest.mark.parametrize("n_mov", [0, 4])
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("over_relaxation", [1.0, 1.6])
def test_admm_random_sparse_lp_matches_monolithic(
    n_mov: int,
    parallel: bool,
    over_relaxation: float,
) -> None:
    dw_problem = generate_random_block_lp(
        n_blocks=4,
        block_rows=8,
        block_cols=10,
        master_rows=5,
        n_mov=n_mov,
        density=0.3,
        integer=False,
        seed=77 + n_mov,
    )
    lp = dw_problem.to_linear_program()
    true_obj = _solve_monolithic(lp)

    cfg = ADMMConfig(
        max_iter=600,
        rho=1.0,
        adaptive_rho=True,
        over_relaxation=over_relaxation,
        abs_tol=1e-4,
        rel_tol=1e-4,
        parallel_subproblems=parallel,
        max_workers=2 if parallel else None,
    )
    with ADMM(cfg) as admm:
        admm.fit(dw_problem)
        res = admm.solve()

    assert res.converged is True
    assert res.objval == pytest.approx(true_obj, rel=1e-2, abs=1e-2)
    _assert_feasible(lp, res.x, atol=5e-2)


def test_admm_highs_rejects_unrelaxed_miqp_and_solves_relaxed() -> None:
    dw_problem = generate_random_block_lp(
        n_blocks=2,
        block_rows=4,
        block_cols=5,
        master_rows=3,
        n_mov=0,
        density=0.5,
        integer=True,
        seed=11,
    )
    with (
        ADMM(ADMMConfig(relax_subproblems=False)) as admm_bad,
        pytest.raises(ValueError, match="MIQP"),
    ):
        admm_bad.fit(dw_problem)

    lp = dw_problem.to_linear_program()
    lp_opt = _solve_monolithic(lp, relax=True)
    with ADMM(ADMMConfig(max_iter=400, relax_subproblems=True)) as admm_rel:
        admm_rel.fit(dw_problem)
        res = admm_rel.solve()

    assert res.converged is True
    assert res.objval == pytest.approx(lp_opt, rel=1e-2, abs=1e-2)
