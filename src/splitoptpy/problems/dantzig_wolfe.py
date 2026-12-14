"""Benchmark and textbook problem instances for Dantzig-Wolfe Decomposition."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from splitoptpy.problem_class import (
    BlockData,
    DWProblem,
    LinearProgram,
    MasterData,
)
from splitoptpy.problems.functions import build_dw_pair


def problem_01() -> tuple[LinearProgram, DWProblem]:
    """Textbook 2-block LP without master-only variables.

    Known optimum: ``x* = (4, 0, 2, 0)``, ``z* = -14``.

    Returns:
        Tuple ``(linear_program, dw_problem)``.
    """
    c = np.array([-2.0, -1.0, -3.0, -1.0])
    A = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 1.0, 2.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        ]
    )
    b = np.array([6.0, 4.0, 6.0, 2.0, 3.0, 5.0])

    return build_dw_pair(
        c=c,
        A=A,
        b=b,
        row_slices=[(2, 4), (4, 6)],
        col_slices=[(0, 2), (2, 4)],
        master_size=2,
        name="problem_01",
    )


def problem_02() -> tuple[LinearProgram, DWProblem]:
    """2-block LP with three master-only variables.

    Returns:
        Tuple ``(linear_program, dw_problem)``.
    """
    c = np.array([-1.0, -8.0, -5.0, -6.0, -1.0, -3.0, -1.0])
    A = np.array(
        [
            [1.0, 4.0, 5.0, 2.0, 1.0, 2.0, 1.0],
            [2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [5.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -3.0, -4.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        ]
    )
    b = np.array([15.0, 6.0, 5.0, -12.0, 4.0, 3.0])

    return build_dw_pair(
        c=c,
        A=A,
        b=b,
        row_slices=[(1, 3), (3, 6), (None, None)],
        col_slices=[(0, 2), (2, 4), (4, 7)],
        master_size=1,
        name="problem_02",
    )


def generate_random_block_lp(
    n_blocks: int = 5,
    block_rows: int = 20,
    block_cols: int = 30,
    master_rows: int = 10,
    n_mov: int = 0,
    density: float = 0.15,
    integer: bool = False,
    seed: int = 42,
) -> DWProblem:
    """Generates a feasible, bounded sparse block-diagonal LP or MILP.

    Constructs blocks directly in sparse format without materializing a dense
    monolithic matrix, making it suitable for scaling and algorithm benchmarks.

    Args:
        n_blocks: Number of independent subproblem blocks.
        block_rows: Number of local constraints per block.
        block_cols: Number of variables per block.
        master_rows: Number of master coupling constraints.
        n_mov: Number of master-only variables (``>= 0``).
        density: Nonzero density for sparse submatrices in ``(0, 1]``.
        integer: If True, mark block variables as binary (``0 <= x <= 1``).
        seed: Random number generator seed.

    Returns:
        A feasible, bounded sparse ``DWProblem``.
    """
    rng = np.random.default_rng(seed)
    vtype_code = "B" if integer else "C"
    var_ub = 1.0 if integer else 10.0

    blocks: list[BlockData] = []
    master_rhs = np.zeros(master_rows, dtype=np.float64)

    for k in range(n_blocks):
        c_k = -rng.uniform(0.5, 10.0, size=block_cols)

        # Positive sparse constraints ensure x = 0 is feasible and bounded.
        a_block = sp.random(
            block_rows,
            block_cols,
            density=density,
            format="csc",
            random_state=rng,
            data_rvs=lambda s: rng.uniform(0.5, 5.0, size=s),
        )
        a_master = sp.random(
            master_rows,
            block_cols,
            density=density,
            format="csc",
            random_state=rng,
            data_rvs=lambda s: rng.uniform(0.5, 3.0, size=s),
        )

        # Generate a strictly feasible anchor point so constraints are active.
        x_feas = (
            rng.integers(0, 2, size=block_cols).astype(np.float64)
            if integer
            else rng.uniform(0.2, 2.0, size=block_cols)
        )
        rhs_k = np.asarray(a_block @ x_feas, dtype=np.float64) + rng.uniform(
            1.0, 5.0, size=block_rows
        )
        master_rhs += np.asarray(a_master @ x_feas, dtype=np.float64)

        blocks.append(
            BlockData(
                block_id=k,
                c=c_k,
                A_block=a_block,
                A_master=a_master,
                rhs=rhs_k,
                senses=np.full(block_rows, "L", dtype="<U1"),
                lb=np.zeros(block_cols, dtype=np.float64),
                ub=np.full(block_cols, var_ub, dtype=np.float64),
                vtypes=np.full(block_cols, vtype_code, dtype="<U1"),
                var_names=tuple(f"x_{k}_{j}" for j in range(block_cols)),
                constr_names=tuple(f"b_{k}_{i}" for i in range(block_rows)),
            )
        )

    if n_mov > 0:
        c_mov = -rng.uniform(0.5, 5.0, size=n_mov)
        a_mov = sp.random(
            master_rows,
            n_mov,
            density=density,
            format="csc",
            random_state=rng,
            data_rvs=lambda s: rng.uniform(0.5, 3.0, size=s),
        )
        x_mov_feas = rng.uniform(0.2, 1.5, size=n_mov)
        master_rhs += np.asarray(a_mov @ x_mov_feas, dtype=np.float64)
    else:
        c_mov = np.empty(0, dtype=np.float64)
        a_mov = sp.csc_matrix((master_rows, 0), dtype=np.float64)

    master_rhs += rng.uniform(1.0, 5.0, size=master_rows)

    master = MasterData(
        rhs=master_rhs,
        senses=np.full(master_rows, "L", dtype="<U1"),
        constr_names=tuple(f"m_{i}" for i in range(master_rows)),
        c_mov=c_mov,
        A_mov=a_mov,
        lb_mov=np.zeros(n_mov, dtype=np.float64),
        ub_mov=np.full(n_mov, 10.0, dtype=np.float64),
        vtypes_mov=np.full(n_mov, "C", dtype="<U1"),
        var_names_mov=tuple(f"y_{j}" for j in range(n_mov)),
    )

    return DWProblem(
        master=master,
        blocks=tuple(blocks),
        name=f"random_block_{n_blocks}x{block_cols}",
    )


def generate_coupled_knapsack_milp(
    n_blocks: int = 12,
    block_vars: int = 8,
    master_rows: int = 4,
    seed: int = 42,
) -> DWProblem:
    """Generates a strongly correlated coupled binary knapsack MILP.

    Each block is a 0-1 knapsack subproblem whose item profits are strongly
    correlated with local and global resource weights—a classic combinatorial
    structure that produces hard monolithic branch-and-bound trees while
    decomposing into fast independent subproblems under Lagrangian Relaxation.

    Args:
        n_blocks: Number of independent 0-1 knapsack subproblem blocks.
        block_vars: Number of binary decision variables per block.
        master_rows: Number of shared global resource capacity constraints.
        seed: Random number generator seed.

    Returns:
        A feasible, bounded binary ``DWProblem``.
    """
    rng = np.random.default_rng(seed)
    blocks: list[BlockData] = []
    master_rhs = np.zeros(master_rows, dtype=np.float64)

    for k in range(n_blocks):
        w_blk = rng.integers(10, 50, size=(1, block_vars)).astype(np.float64)
        w_mst = rng.integers(5, 30, size=(master_rows, block_vars)).astype(
            np.float64
        )
        c_k = -(
            w_blk[0]
            + 0.5 * w_mst.mean(axis=0)
            + rng.uniform(-1.0, 1.0, size=block_vars)
        )
        rhs_k = np.array([0.48 * float(w_blk.sum())], dtype=np.float64)
        master_rhs += 0.44 * w_mst.sum(axis=1)

        blocks.append(
            BlockData(
                block_id=k,
                c=c_k,
                A_block=sp.csc_matrix(w_blk),
                A_master=sp.csc_matrix(w_mst),
                rhs=rhs_k,
                senses=np.array(["L"], dtype="<U1"),
                lb=np.zeros(block_vars, dtype=np.float64),
                ub=np.ones(block_vars, dtype=np.float64),
                vtypes=np.full(block_vars, "B", dtype="<U1"),
                var_names=tuple(f"x_{k}_{j}" for j in range(block_vars)),
                constr_names=(f"knap_{k}",),
            )
        )

    master = MasterData(
        rhs=master_rhs,
        senses=np.full(master_rows, "L", dtype="<U1"),
        constr_names=tuple(f"res_{i}" for i in range(master_rows)),
        c_mov=np.empty(0, dtype=np.float64),
        A_mov=sp.csc_matrix((master_rows, 0), dtype=np.float64),
        lb_mov=np.empty(0, dtype=np.float64),
        ub_mov=np.empty(0, dtype=np.float64),
        vtypes_mov=np.empty(0, dtype="<U1"),
        var_names_mov=(),
    )

    return DWProblem(
        master=master,
        blocks=tuple(blocks),
        name=f"coupled_knapsack_{n_blocks}x{block_vars}",
    )
