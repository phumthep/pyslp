"""Simple LP instances for testing solver backends (optimal, unbounded, inf)."""

from __future__ import annotations

import numpy as np

from splitoptpy.problem_class import LinearProgram


def problem_01() -> LinearProgram:
    """Simple 4-variable LP with mixed constraint senses and free variables."""
    return LinearProgram.from_arrays(
        c=[5.0, 2.0, -4.0, -1.0],
        A=np.array(
            [
                [2.0, 2.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 2.0],
            ]
        ),
        rhs=[15.0, -3.0, 5.0, 10.0],
        senses=["L", "G", "L", "E"],
        lb=[0.0, -np.inf, -np.inf, -np.inf],
        ub=[np.inf, np.inf, np.inf, np.inf],
        var_names=["w", "x", "y", "z"],
        constr_names=["c1", "c2", "c3", "c4"],
        name="simple_01",
    )


def problem_02() -> LinearProgram:
    """Bounded 4-variable LP with non-negative variables."""
    return LinearProgram.from_arrays(
        c=[-2.0, -3.0, -4.0, -5.0],
        A=np.array(
            [
                [1.0, 1.0, 1.0, 1.0],
                [0.0, 0.0, 3.0, 4.0],
                [2.0, 2.0, 0.0, 0.0],
            ]
        ),
        rhs=[10.0, 12.0, 24.0],
        senses=["L", "L", "L"],
        var_names=["var1", "var2", "var3", "var4"],
        constr_names=["foo", "bar", "baz"],
        name="simple_02",
    )


def unbounded_problem() -> LinearProgram:
    """Unbounded LP (var5 has negative cost and no upper bound)."""
    return LinearProgram.from_arrays(
        c=[-2.0, -3.0, -4.0, -5.0, -10.0],
        A=np.array(
            [
                [1.0, 1.0, 1.0, 1.0, 0.0],
                [0.0, 0.0, 3.0, 0.0, 0.0],
                [2.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ),
        rhs=[10.0, 12.0, 24.0],
        senses=["L", "L", "L"],
        var_names=["var1", "var2", "var3", "var4", "var5"],
        constr_names=["foo", "bar", "baz"],
        name="unbounded",
    )


def infeasible_problem() -> LinearProgram:
    """Infeasible equality-constrained LP (Farkas ray exists)."""
    return LinearProgram.from_arrays(
        c=[-1.0, -1.0, -1.0],
        A=np.array(
            [
                [1.0, 1.0, 1.0],
                [2.0, 3.0, 1.0],
                [2.0, 1.0, 3.0],
            ]
        ),
        rhs=[6.0, 8.0, 0.0],
        senses=["E", "E", "E"],
        var_names=["var1", "var2", "var3"],
        constr_names=["foo", "bar", "baz"],
        name="infeasible",
    )
