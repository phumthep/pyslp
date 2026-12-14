"""End-to-end tests for Multi-Cut Trust-Region Cutting-Plane LR."""

from __future__ import annotations

import numpy as np
import pytest

from splitoptpy import (
    CuttingPlaneLR,
    CuttingPlaneLRConfig,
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


def _solve_monolithic(lp: LinearProgram, relax: bool = False) -> float:
    with create_solver(lp, SolverConfig(backend="highs"), relax=relax) as s:
        sol = s.optimize()
        assert sol.status == SolveStatus.OPTIMAL
        assert sol.objval is not None
        return sol.objval


def test_cplr_config_validation() -> None:
    cfg = CuttingPlaneLRConfig()
    assert cfg.multicut is True
    assert cfg.trust_region is True
    updated = cfg.replace(max_iter=50, tr_init_radius=10.0)
    assert updated.max_iter == 50
    assert updated.tr_init_radius == 10.0

    bad_kwargs: list[dict[str, object]] = [
        {"max_iter": 0},
        {"tr_init_radius": 0.0},
        {"tr_min_radius": -1.0},
        {"tr_min_radius": 10.0, "tr_max_radius": 5.0},
        {"serious_step_tol": 0.0},
        {"serious_step_tol": 1.0},
        {"serious_step_tol": 0.6, "expand_step_tol": 0.5},
        {"null_step_patience": 0},
        {"dual_gap_tol": -0.1},
        {"primal_gap_tol": -0.1},
        {"cut_tol": -1e-6},
        {"max_stalls": 0},
        {"max_workers": 0},
    ]
    for kwargs in bad_kwargs:
        with pytest.raises(ValueError):
            CuttingPlaneLRConfig(**kwargs)


def test_cplr_problem_01_exact_convergence() -> None:
    lp, dw_problem = problem_01()
    true_obj = _solve_monolithic(lp)

    cfg = CuttingPlaneLRConfig(max_iter=50, dual_gap_tol=1e-6)
    with CuttingPlaneLR(cfg) as cplr:
        cplr.fit(dw_problem)
        res = cplr.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.dual_bound <= true_obj + 1e-6
    assert res.dual_bound == pytest.approx(-14.0, abs=1e-5)
    assert res.master_bound >= res.dual_bound - 1e-6
    assert res.dual_gap is not None
    assert res.dual_gap <= 1e-4
    assert res.cuts_added >= 2
    assert res.iterations < 25
    assert list(res.to_dataframe("best_dual").index) == list(lp.var_names)


def test_cplr_problem_02_with_movs_matches_monolithic() -> None:
    lp, dw_problem = problem_02()
    true_obj = _solve_monolithic(lp)

    cfg = CuttingPlaneLRConfig(max_iter=80, dual_gap_tol=1e-5)
    with CuttingPlaneLR(cfg) as cplr:
        cplr.fit(dw_problem)
        res = cplr.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.dual_bound <= true_obj + 1e-5
    assert res.dual_bound == pytest.approx(true_obj, abs=1e-4)
    assert res.dual_gap is not None
    assert res.dual_gap <= 1e-3


@pytest.mark.parametrize("n_mov", [0, 4])
@pytest.mark.parametrize("multicut", [True, False])
@pytest.mark.parametrize("trust_region", [True, False])
def test_cplr_random_lp_modes_match_monolithic(
    n_mov: int,
    multicut: bool,
    trust_region: bool,
) -> None:
    dw_problem = generate_random_block_lp(
        n_blocks=4,
        block_rows=8,
        block_cols=10,
        master_rows=5,
        n_mov=n_mov,
        density=0.25,
        integer=False,
        seed=401 + n_mov,
    )
    lp = dw_problem.to_linear_program()
    true_obj = _solve_monolithic(lp)

    cfg = CuttingPlaneLRConfig(
        max_iter=150,
        multicut=multicut,
        trust_region=trust_region,
        dual_gap_tol=1e-4,
    )
    with CuttingPlaneLR(cfg) as cplr:
        cplr.fit(dw_problem)
        res = cplr.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.dual_bound <= true_obj + 1e-4
    assert res.dual_bound == pytest.approx(true_obj, rel=1e-3, abs=1e-3)
    assert res.dual_gap is not None
    assert res.dual_gap <= 1e-2


def test_cplr_barrier_master_converges_accurately() -> None:
    dw_problem = generate_random_block_lp(
        n_blocks=4,
        block_rows=8,
        block_cols=10,
        master_rows=5,
        n_mov=3,
        density=0.25,
        integer=False,
        seed=777,
    )
    lp = dw_problem.to_linear_program()
    true_obj = _solve_monolithic(lp)

    cfg = CuttingPlaneLRConfig(
        max_iter=150,
        multicut=True,
        trust_region=True,
        use_barrier=True,
        dual_gap_tol=1e-4,
    )
    with CuttingPlaneLR(cfg) as cplr:
        cplr.fit(dw_problem)
        res = cplr.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.dual_bound <= true_obj + 1e-4
    assert res.dual_bound == pytest.approx(true_obj, rel=1e-3, abs=1e-3)


def test_cplr_mixed_senses_and_pure_mov_separation() -> None:
    # Includes <=, >=, = coupling rows plus a pure-MOV constraint row that
    # should remain primal-enforced inside the MOV subproblem.
    lp = LinearProgram.from_arrays(
        c=[-4.0, -3.0, -2.0, -5.0, -1.0, -1.0],
        A=np.array(
            [
                [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],  # coupling <= 5
                [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],  # coupling >= 2
                [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],  # coupling == 4
                [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],  # pure-MOV <= 3
                [1.0, 2.0, 0.0, 0.0, 0.0, 0.0],  # block 0 <= 5
                [0.0, 0.0, 2.0, 1.0, 0.0, 0.0],  # block 1 <= 5
            ]
        ),
        rhs=[5.0, 2.0, 4.0, 3.0, 5.0, 5.0],
        senses=["L", "G", "E", "L", "L", "L"],
        lb=[0.0] * 6,
        ub=[4.0, 4.0, 4.0, 4.0, 3.0, 3.0],
    )
    dw_problem = DWProblem.from_linear_program(lp, np.array([0, 0, 0, 0, 1, 2]))
    true_obj = _solve_monolithic(lp)

    cfg = CuttingPlaneLRConfig(max_iter=80, dual_gap_tol=1e-5)
    with CuttingPlaneLR(cfg) as cplr:
        cplr.fit(dw_problem)
        # Row 3 is pure-MOV, leaving only 3 dualized coupling rows.
        assert cplr._coupling_rows.size == 3
        assert cplr._pure_mov_rows.size == 1
        res = cplr.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.dual_bound <= true_obj + 1e-5
    assert res.dual_bound == pytest.approx(true_obj, abs=1e-4)


def test_cplr_handles_unbounded_subproblem_with_feasibility_cuts() -> None:
    # Block 0 has an unbounded ray (1, 1) when mu = 0; feasibility cut cuts it.
    lp = LinearProgram.from_arrays(
        c=[-3.0, -2.0, -1.0],
        A=np.array(
            [
                [1.0, 1.0, 1.0],  # master <= 6
                [1.0, -1.0, 0.0],  # block 0 (unbounded!)
                [0.0, 0.0, 1.0],  # block 1 <= 4
            ]
        ),
        rhs=[6.0, 2.0, 4.0],
        senses=["L", "L", "L"],
    )
    dw_problem = DWProblem.from_linear_program(lp, np.array([0, 1, 2]))

    cfg = CuttingPlaneLRConfig(max_iter=60, dual_gap_tol=1e-5)
    with CuttingPlaneLR(cfg) as cplr:
        cplr.fit(dw_problem)
        res = cplr.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.dual_bound <= -16.0 + 1e-5
    assert res.dual_bound == pytest.approx(-16.0, abs=1e-4)


def test_cplr_detects_infeasible_and_truly_unbounded_problems() -> None:
    # Infeasible subproblem.
    lp_infeas = LinearProgram.from_arrays(
        c=[1.0, 1.0],
        A=np.array([[1.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        rhs=[5.0, 1.0, 3.0, 2.0],
        senses=["L", "L", "G", "L"],
    )
    dw_infeas = DWProblem.from_linear_program(lp_infeas, np.array([0, 1, 1, 2]))
    with CuttingPlaneLR() as cplr:
        cplr.fit(dw_infeas)
        with pytest.raises(ValueError, match="infeasible"):
            cplr.solve()

    # Truly unbounded problem (unbounded block variable with zero master col).
    lp_unbd = LinearProgram.from_arrays(
        c=[-1.0, -1.0],
        A=np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]),
        rhs=[5.0, 0.0, 4.0],
        senses=["L", "G", "L"],
    )
    dw_unbd = DWProblem.from_linear_program(lp_unbd, np.array([0, 1, 2]))
    with CuttingPlaneLR() as cplr:
        cplr.fit(dw_unbd)
        with pytest.raises(ValueError, match="unbounded"):
            cplr.solve()


def test_cplr_mip_matches_dw_convexification_and_loose_mipgap_valid() -> None:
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
    mip_opt = _solve_monolithic(lp, relax=False)
    lp_opt = _solve_monolithic(lp, relax=True)

    with DantzigWolfe(DWConfig(max_iter=100, rmp_gap_tol=1e-5)) as dw:
        dw.fit(dw_problem)
        dw_res = dw.solve()

    # Exact subproblems: CuttingPlaneLR matches the DW convexification bound.
    with CuttingPlaneLR(
        CuttingPlaneLRConfig(max_iter=100, dual_gap_tol=1e-4)
    ) as cplr:
        cplr.fit(dw_problem)
        cp_res = cplr.solve()

    assert cp_res.dual_bound <= dw_res.objval + 1e-4
    assert cp_res.dual_bound <= mip_opt + 1e-4
    assert cp_res.dual_bound >= lp_opt - 1e-4
    assert cp_res.dual_bound == pytest.approx(dw_res.objval, rel=1e-3, abs=1e-3)

    # Loose subproblem mipgap: certified dual_bound stays strictly <= mip_opt.
    with CuttingPlaneLR(
        CuttingPlaneLRConfig(
            max_iter=60,
            subproblem=SolverConfig(backend="highs", mipgap=0.3),
        )
    ) as cplr_loose:
        cplr_loose.fit(dw_problem)
        loose_res = cplr_loose.solve()

    assert loose_res.dual_bound <= mip_opt + 1e-4


def test_cplr_parallel_matches_sequential() -> None:
    dw_problem = generate_random_block_lp(
        n_blocks=4,
        block_rows=8,
        block_cols=10,
        master_rows=5,
        n_mov=2,
        density=0.25,
        integer=False,
        seed=88,
    )
    lp = dw_problem.to_linear_program()
    true_obj = _solve_monolithic(lp)

    with CuttingPlaneLR(
        CuttingPlaneLRConfig(max_iter=80, parallel_subproblems=False)
    ) as seq:
        seq.fit(dw_problem)
        res_seq = seq.solve()

    with CuttingPlaneLR(
        CuttingPlaneLRConfig(
            max_iter=80, parallel_subproblems=True, max_workers=2
        )
    ) as par:
        par.fit(dw_problem)
        res_par = par.solve()

    assert res_seq.dual_bound == pytest.approx(true_obj, rel=1e-3, abs=1e-3)
    assert res_par.dual_bound == pytest.approx(res_seq.dual_bound, abs=1e-5)
