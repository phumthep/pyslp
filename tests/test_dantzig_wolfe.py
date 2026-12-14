"""End-to-end tests for Dantzig-Wolfe Decomposition."""

from __future__ import annotations

from pathlib import Path

import highspy as hp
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
    parse_mps_dec,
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


def test_dw_problem_01_no_mov_matches_monolithic() -> None:
    lp, dw_problem = problem_01()
    true_obj, _ = _solve_monolithic(lp)

    with DantzigWolfe(DWConfig(max_iter=50, rmp_gap_tol=1e-6)) as dw:
        dw.fit(dw_problem)
        res = dw.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.objval == pytest.approx(-14.0, abs=1e-6)
    assert res.objval == pytest.approx(true_obj, abs=1e-6)
    assert res.dual_bound <= res.objval + 1e-6
    assert res.rmp_gap <= 1e-4
    _assert_feasible(lp, res.x)
    np.testing.assert_allclose(res.x, [4.0, 0.0, 2.0, 0.0], atol=1e-5)


def test_dw_problem_02_with_mov_matches_monolithic() -> None:
    lp, dw_problem = problem_02()
    true_obj, _ = _solve_monolithic(lp)

    with DantzigWolfe(DWConfig(max_iter=50, rmp_gap_tol=1e-6)) as dw:
        dw.fit(dw_problem)
        res = dw.solve()
        obj_df, sol_df = dw.get_solution()

    assert res.status == SolveStatus.OPTIMAL
    assert res.objval == pytest.approx(true_obj, abs=1e-5)
    assert res.dual_bound <= res.objval + 1e-5
    _assert_feasible(lp, res.x)

    assert obj_df == pytest.approx(res.objval, abs=1e-9)
    assert list(sol_df.index) == list(lp.var_names)
    np.testing.assert_allclose(
        res.to_dataframe()["value"].to_numpy(), res.x, atol=1e-9
    )


@pytest.mark.parametrize("n_mov", [0, 5])
@pytest.mark.parametrize("stabilization_alpha", [0.0, 0.3])
@pytest.mark.parametrize("parallel", [False, True])
def test_dw_random_sparse_lp_matches_monolithic(
    n_mov: int,
    stabilization_alpha: float,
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
        seed=123 + n_mov,
    )
    lp = dw_problem.to_linear_program()
    true_obj, _ = _solve_monolithic(lp)

    cfg = DWConfig(
        max_iter=200,
        rmp_gap_tol=1e-5,
        stabilization_alpha=stabilization_alpha,
        parallel_subproblems=parallel,
        max_workers=2 if parallel else None,
    )
    with DantzigWolfe(cfg) as dw:
        dw.fit(dw_problem)
        res = dw.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.objval == pytest.approx(true_obj, rel=1e-4, abs=1e-4)
    assert res.dual_bound <= res.objval + 1e-4
    _assert_feasible(lp, res.x)
    assert res.master_runtime >= 0.0
    assert res.subproblem_runtime >= 0.0
    assert len(res.primal_objvals) >= 1


def test_dw_handles_unbounded_subproblem_with_extreme_ray() -> None:
    # Block 0: x0 >= 0, x0 - x1 <= 2 (unbounded ray (1, 1) when c < 0)
    # Block 1: x2 >= 0, x2 <= 4
    # Master:  x0 + x1 + x2 <= 6
    # Min -3 x0 - 2 x1 - 1 x2 -> optimal is x0=4, x1=2, x2=0 -> obj = -16.
    lp = LinearProgram.from_arrays(
        c=[-3.0, -2.0, -1.0],
        A=np.array(
            [
                [1.0, 1.0, 1.0],  # master
                [1.0, -1.0, 0.0],  # block 0 (unbounded!)
                [0.0, 0.0, 1.0],  # block 1
            ]
        ),
        rhs=[6.0, 2.0, 4.0],
        senses=["L", "L", "L"],
        var_names=["x0", "x1", "x2"],
        constr_names=["m0", "b0", "b1"],
    )
    dw_problem = DWProblem.from_linear_program(lp, np.array([0, 1, 2]))
    true_obj, _ = _solve_monolithic(lp)

    with DantzigWolfe(DWConfig(max_iter=50, rmp_gap_tol=1e-6)) as dw:
        dw.fit(dw_problem)
        res = dw.solve()

    assert res.objval == pytest.approx(true_obj, abs=1e-5)
    assert res.objval == pytest.approx(-16.0, abs=1e-5)
    _assert_feasible(lp, res.x)


def test_dw_detects_infeasible_problem_in_phase_one() -> None:
    # Master demands x0 + x1 >= 10, while blocks bound x0 <= 2 and x1 <= 2.
    lp = LinearProgram.from_arrays(
        c=[-1.0, -1.0],
        A=np.array(
            [
                [1.0, 1.0],  # master: >= 10
                [1.0, 0.0],  # block 0: <= 2
                [0.0, 1.0],  # block 1: <= 2
            ]
        ),
        rhs=[10.0, 2.0, 2.0],
        senses=["G", "L", "L"],
    )
    dw_problem = DWProblem.from_linear_program(lp, np.array([0, 1, 2]))

    with DantzigWolfe(DWConfig(max_iter=50)) as dw:
        dw.fit(dw_problem)
        with pytest.raises(ValueError, match="infeasible"):
            dw.solve()
        # Should stop promptly rather than burning all 50 iterations.
        assert dw.dw_iter < 10


def test_dw_mip_relaxation_and_integer_recovery() -> None:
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
    mip_opt_obj, _ = _solve_monolithic(lp)

    # DW convexification bound must be <= monolithic MIP optimum.
    with DantzigWolfe(DWConfig(max_iter=100, rmp_gap_tol=1e-5)) as dw:
        dw.fit(dw_problem)
        res_conv = dw.solve()
        assert res_conv.objval <= mip_opt_obj + 1e-4

        # Binary weight recovery gives an integer-feasible upper bound >= opt.
        int_obj = dw.reoptimize_with_binary_weights()
        assert int_obj is not None
        assert int_obj >= mip_opt_obj - 1e-4
        _, int_df = dw.get_solution()
        block_vals = int_df["value"].to_numpy()[: 3 * 8]
        np.testing.assert_allclose(block_vals, np.round(block_vals), atol=1e-5)

    # Relaxed subproblems give standard LP relaxation (<= DW convexified LB).
    with DantzigWolfe(
        DWConfig(max_iter=100, rmp_gap_tol=1e-5, relax_subproblems=True)
    ) as dw_rel:
        dw_rel.fit(dw_problem)
        res_rel = dw_rel.solve()
        assert res_rel.objval <= res_conv.objval + 1e-4


def test_dw_end_to_end_from_mps_dec(tmp_path: Path) -> None:
    dw_orig = generate_random_block_lp(
        n_blocks=3,
        block_rows=5,
        block_cols=6,
        master_rows=3,
        n_mov=2,
        density=0.4,
        seed=17,
    )
    lp_orig = dw_orig.to_linear_program()
    true_obj, _ = _solve_monolithic(lp_orig)

    mps_path = tmp_path / "e2e.mps"
    dec_path = tmp_path / "e2e.dec"

    # Write MPS via HiGHS.
    h = hp.Highs()
    h.setOptionValue("output_flag", False)
    hlp = hp.HighsLp()
    hlp.num_col_ = lp_orig.num_vars
    hlp.num_row_ = lp_orig.num_constrs
    hlp.col_cost_ = lp_orig.c
    hlp.col_lower_ = lp_orig.lb
    hlp.col_upper_ = lp_orig.ub
    hlp.row_lower_ = np.full(lp_orig.num_constrs, -hp.kHighsInf)
    hlp.row_upper_ = lp_orig.rhs
    hlp.a_matrix_.format_ = hp.MatrixFormat.kColwise
    hlp.a_matrix_.start_ = lp_orig.A.indptr.astype(np.int32)
    hlp.a_matrix_.index_ = lp_orig.A.indices.astype(np.int32)
    hlp.a_matrix_.value_ = lp_orig.A.data
    hlp.col_names_ = list(lp_orig.var_names)
    hlp.row_names_ = list(lp_orig.constr_names)
    h.passModel(hlp)
    h.writeModel(str(mps_path))

    dec_lines = [
        "NBLOCKS",
        str(dw_orig.n_subproblems),
        "MASTERCONSS",
        *dw_orig.master.constr_names,
    ]
    for block in dw_orig.blocks:
        dec_lines.append(f"BLOCK {block.block_id + 1}")
        dec_lines.extend(block.constr_names)
    dec_path.write_text("\n".join(dec_lines) + "\n", encoding="utf-8")

    dw_loaded = parse_mps_dec(mps_path, dec_path)
    with DantzigWolfe(DWConfig(max_iter=150, rmp_gap_tol=1e-5)) as dw:
        dw.fit(dw_loaded)
        res = dw.solve()

    assert res.objval == pytest.approx(true_obj, rel=1e-4, abs=1e-4)


def test_dw_handles_integer_master_only_variables() -> None:
    # Master-only binary and integer variables must be relaxed during LP column
    # generation (so LP duals exist) and restored during integer recovery.
    lp = LinearProgram.from_arrays(
        c=[-4.0, -3.0, -5.0, -2.0],
        A=np.array(
            [
                # Master coupling: x0 + x1 + 2*y_bin + y_int <= 5
                [1.0, 1.0, 2.0, 1.0],
                # Block 0: x0 <= 2
                [1.0, 0.0, 0.0, 0.0],
                # Block 1: x1 <= 2
                [0.0, 1.0, 0.0, 0.0],
            ]
        ),
        rhs=[5.0, 2.0, 2.0],
        senses=["L", "L", "L"],
        lb=[0.0, 0.0, 0.0, 0.0],
        ub=[2.0, 2.0, 1.0, 3.0],
        vtypes=["B", "B", "B", "I"],
        var_names=["x0", "x1", "y_bin", "y_int"],
        constr_names=["m0", "b0", "b1"],
    )
    dw_problem = DWProblem.from_linear_program(lp, np.array([0, 1, 2]))
    mip_opt, _ = _solve_monolithic(lp)

    with DantzigWolfe(DWConfig(max_iter=50, rmp_gap_tol=1e-6)) as dw:
        dw.fit(dw_problem)
        res = dw.solve()
        assert res.status == SolveStatus.OPTIMAL
        assert res.dual_bound <= mip_opt + 1e-5
        assert res.objval <= mip_opt + 1e-5

        # Integer recovery must restore integrality on MOVs as well as betas.
        int_obj = dw.reoptimize_with_binary_weights()
        assert int_obj is not None
        assert int_obj >= mip_opt - 1e-5
        _, int_df = dw.get_solution()
        vals = int_df["value"].to_numpy()
        np.testing.assert_allclose(vals, np.round(vals), atol=1e-5)
        _assert_feasible(lp, vals)


def test_dw_wentges_updates_dual_bound_on_stabilized_iterations() -> None:
    dw_problem = generate_random_block_lp(
        n_blocks=4,
        block_rows=10,
        block_cols=12,
        master_rows=6,
        n_mov=4,
        density=0.25,
        integer=False,
        seed=2026,
    )
    lp = dw_problem.to_linear_program()
    true_obj, _ = _solve_monolithic(lp)

    cfg = DWConfig(
        max_iter=150,
        rmp_gap_tol=1e-5,
        stabilization_alpha=0.4,
    )
    with DantzigWolfe(cfg) as dw:
        dw.fit(dw_problem)
        res = dw.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.objval == pytest.approx(true_obj, rel=1e-4, abs=1e-4)
    assert res.dual_bound <= true_obj + 1e-4
    # Dual bounds should be certified throughout stabilized Phase II iterations,
    # not only at misprice fallbacks.
    assert len(res.dual_bounds) >= max(1, len(res.primal_objvals) - 1)
    assert all(b <= true_obj + 1e-4 for b in res.dual_bounds)


def test_dw_mip_dual_bound_remains_valid_with_loose_subproblem_mipgap() -> None:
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
    mip_opt, _ = _solve_monolithic(lp)

    cfg = DWConfig(
        max_iter=80,
        rmp_gap_tol=1e-4,
        stabilization_alpha=0.25,
        subproblem=SolverConfig(backend="highs", mipgap=0.3),
    )
    with DantzigWolfe(cfg) as dw:
        dw.fit(dw_problem)
        res = dw.solve()

    # Even with 30% subproblem mipgap, certified dual_bound must stay <= opt.
    assert res.dual_bound <= mip_opt + 1e-4
    assert res.dual_bound <= res.objval + 1e-4


def test_dw_improve_patience_delays_plateau_termination() -> None:
    dw_problem = generate_random_block_lp(
        n_blocks=3,
        block_rows=8,
        block_cols=10,
        master_rows=5,
        n_mov=2,
        density=0.3,
        seed=55,
    )
    lp = dw_problem.to_linear_program()
    true_obj, _ = _solve_monolithic(lp)

    cfg = DWConfig(
        max_iter=150,
        improve_tol=1e-3,
        improve_patience=5,
        rmp_gap_tol=1e-5,
    )
    with DantzigWolfe(cfg) as dw:
        dw.fit(dw_problem)
        res = dw.solve()

    assert res.status == SolveStatus.OPTIMAL
    assert res.objval == pytest.approx(true_obj, rel=1e-3, abs=1e-3)
