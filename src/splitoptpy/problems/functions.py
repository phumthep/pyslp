"""Helper builders for creating LinearProgram and DWProblem instances."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from splitoptpy.problem_class import DWProblem, LinearProgram


def build_default_dataframes(
    c: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """Builds the 5-DataFrame problem representation with default <= / >=0.

    Provided for researchers who prefer inspecting or manipulating small
    problems as Pandas DataFrames.

    Args:
        c: Objective coefficient vector of shape ``(n,)``.
        A: 2D constraint matrix of shape ``(m, n)``.
        b: Right-hand side vector of shape ``(m,)``.

    Returns:
        Tuple ``(c_df, A_df, b_df, ineq_df, col_df)``.
    """
    m, n = A.shape
    row_names = [f"constr_{i}" for i in range(m)]
    col_names = [f"var_{j}" for j in range(n)]

    c_df = pd.DataFrame(c, index=col_names, columns=["value"])
    A_df = pd.DataFrame(A, index=row_names, columns=col_names)
    b_df = pd.DataFrame(b, index=row_names, columns=["value"])
    ineq_df = pd.DataFrame(["L"] * m, index=row_names, columns=["value"])
    col_df = pd.DataFrame(
        {
            "type": ["C"] * n,
            "lower": [0.0] * n,
            "upper": [np.inf] * n,
        },
        index=col_names,
    )
    return c_df, A_df, b_df, ineq_df, col_df


def build_dw_pair(
    c: Sequence[float] | np.ndarray,
    A: np.ndarray,
    b: Sequence[float] | np.ndarray,
    row_slices: Sequence[tuple[int | None, int | None]],
    col_slices: Sequence[tuple[int, int]],
    master_size: int,
    senses: Sequence[str] | None = None,
    lb: Sequence[float] | None = None,
    ub: Sequence[float] | None = None,
    vtypes: Sequence[str] | None = None,
    name: str = "problem",
) -> tuple[LinearProgram, DWProblem]:
    """Constructs both a monolithic LinearProgram and its decomposed DWProblem.

    Args:
        c: Objective coefficients.
        A: 2D constraint matrix.
        b: Right-hand side vector.
        row_slices: Per-block ``(start, end)`` row ranges (with trailing
            ``(None, None)`` if master-only variables exist).
        col_slices: Matching ``(start, end)`` column ranges.
        master_size: Number of leading rows belonging to the master.
        senses: Optional constraint senses (defaults to all ``'L'``).
        lb: Optional lower bounds (defaults to ``0.0``).
        ub: Optional upper bounds (defaults to ``np.inf``).
        vtypes: Optional variable types (defaults to all ``'C'``).
        name: Problem name.

    Returns:
        Tuple ``(linear_program, dw_problem)``.
    """
    lp = LinearProgram.from_arrays(
        c=c,
        A=A,
        rhs=b,
        senses=senses,
        lb=lb,
        ub=ub,
        vtypes=vtypes,
        name=name,
    )
    dw = DWProblem.from_block_slices(
        lp=lp,
        row_slices=row_slices,
        col_slices=col_slices,
        master_size=master_size,
    )
    return lp, dw
