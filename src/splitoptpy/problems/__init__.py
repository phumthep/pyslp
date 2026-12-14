"""Built-in textbook and benchmark optimization problem generators."""

from splitoptpy.problems.dantzig_wolfe import (
    bragin_example_1,
    generate_coupled_knapsack_milp,
    generate_gap_milp,
    generate_random_block_lp,
    problem_01,
    problem_02,
)

__all__ = [
    "bragin_example_1",
    "generate_coupled_knapsack_milp",
    "generate_gap_milp",
    "generate_random_block_lp",
    "problem_01",
    "problem_02",
]
