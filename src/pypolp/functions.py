"""General utility functions for pypolp."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from pypolp.config import get_project_root


def get_pypolp_dir() -> Path:
    """Returns the root directory of the pypolp repository."""
    return get_project_root()


def get_temp_dir() -> Path:
    """Returns the temporary directory path under the repository root."""
    return get_project_root() / "temp"


def generate_convex_names(n_subproblems: int) -> list[str]:
    """Generates standard convexity constraint names for each subproblem block.

    Args:
      n_subproblems: Number of subproblem blocks.

    Returns:
      List of constraint names in the form ``convex_<block_id>``.
    """
    return [f"convex_{j}" for j in range(n_subproblems)]


def get_non_binary_from_df(
    df: pd.DataFrame,
    target_varnames: Sequence[str],
    atol: float = 1e-5,
) -> pd.DataFrame:
    """Finds target variables whose values are not within tolerance of 0 or 1.

    Args:
      df: Solution DataFrame with ``name`` and ``value`` columns (or variable
        names in the index and a ``value`` column).
      target_varnames: Variable prefixes (before ``[``) expected to be binary.
      atol: Absolute tolerance for snapping values near 0 or 1.

    Returns:
      Subset of rows from ``df`` whose values lie strictly between 0 and 1
      after tolerance snapping.
    """
    target_set = set(target_varnames)
    work = df.reset_index() if "name" not in df.columns else df.copy()
    prefixes = work["name"].astype(str).str.split("[", n=1).str[0]
    filtered = work.loc[prefixes.isin(target_set)].copy()

    vals = filtered["value"].to_numpy(dtype=float, copy=True)
    near_zero = np.isclose(vals, 0.0, atol=atol)
    near_one = np.isclose(vals, 1.0, atol=atol)
    vals[near_zero] = 0.0
    vals[near_one] = 1.0
    filtered["value"] = vals

    non_binary_mask = (vals > 0.0) & (vals < 1.0)
    return filtered.loc[non_binary_mask]
