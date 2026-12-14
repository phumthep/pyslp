"""Tests for SplitOptPy configuration dataclasses."""

from __future__ import annotations

import pytest

from splitoptpy.config import DWConfig, SolverConfig


def test_solver_config_defaults_and_replace() -> None:
    cfg = SolverConfig()
    assert cfg.backend == "highs"
    assert cfg.warmstart is False
    assert cfg.mipgap == 0.0
    assert cfg.timelimit is None

    updated = cfg.replace(backend="gurobi", mipgap=1e-3, threads=4)
    assert updated.backend == "gurobi"
    assert updated.mipgap == 1e-3
    assert updated.threads == 4
    assert cfg.backend == "highs"


def test_dw_config_defaults_and_replace() -> None:
    cfg = DWConfig()
    assert cfg.max_iter == 200
    assert cfg.master.backend == "highs"
    assert cfg.master.warmstart is True
    assert cfg.master.timelimit == 600.0
    assert cfg.subproblem.backend == "highs"
    assert cfg.subproblem.warmstart is False

    updated = cfg.replace(
        max_iter=50,
        stabilization_alpha=0.25,
        master=cfg.master.replace(backend="gurobi"),
    )
    assert updated.max_iter == 50
    assert updated.stabilization_alpha == 0.25
    assert updated.master.backend == "gurobi"
    assert cfg.max_iter == 200


@pytest.mark.parametrize(
    "kwargs",
    [
        {"backend": "cplex"},
        {"mipgap": -0.1},
        {"timelimit": 0.0},
        {"threads": 0},
    ],
)
def test_solver_config_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SolverConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iter": 0},
        {"improve_patience": 0},
        {"rmp_gap_tol": -1e-4},
        {"rc_tol": -1e-6},
        {"stabilization_alpha": -0.1},
        {"stabilization_alpha": 1.0},
        {"max_workers": 0},
    ],
)
def test_dw_config_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        DWConfig(**kwargs)
