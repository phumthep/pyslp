"""Example entry point comparing Dantzig-Wolfe against monolithic HiGHS."""

from __future__ import annotations

from splitoptpy import DantzigWolfe, DWConfig, SolverConfig, create_solver
from splitoptpy.problems.dantzig_wolfe import problem_02


def main() -> None:
    """Runs Dantzig-Wolfe Decomposition and compares with monolithic solve."""
    lp, dw_problem = problem_02()

    config = DWConfig(
        max_iter=200,
        rmp_gap_tol=1e-4,
        verbose=True,
        master=SolverConfig(backend="highs", warmstart=True),
        subproblem=SolverConfig(backend="highs", warmstart=False),
    )

    with DantzigWolfe(config) as dw:
        dw.fit(dw_problem)
        result = dw.solve()

    with create_solver(lp, SolverConfig(backend="highs")) as base_solver:
        true_sol = base_solver.optimize()

    print("\n============================================")
    print("          Completed Dantzig-Wolfe           ")
    print("\nOptimization time")
    print(f"{'Master Problem:':<20} {result.master_runtime:.4f} s")
    print(f"{'Subproblems:':<20} {result.subproblem_runtime:.4f} s")
    total_dw = result.master_runtime + result.subproblem_runtime
    print(f"{'DW Total:':<20} {total_dw:.4f} s")
    print(f"{'Monolithic HiGHS:':<20} {true_sol.runtime:.4f} s")
    print("\nObjective Value")
    print(f"{'DW:':<20} {result.objval:.6f}")
    print(f"{'Dual Bound:':<20} {result.dual_bound:.6f}")
    print(f"{'Monolithic HiGHS:':<20} {true_sol.objval:.6f}")
    print("============================================")


if __name__ == "__main__":
    main()
