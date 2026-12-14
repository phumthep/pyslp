"""Tests for sparse problem structures, MPS/DEC parsing, and decomposition."""

from __future__ import annotations

from pathlib import Path

import highspy as hp
import numpy as np
import pytest
import scipy.sparse as sp

from splitoptpy.parser import parse_dec, parse_mps, parse_mps_dec
from splitoptpy.problem_class import DWProblem, LinearProgram, infer_col_blocks
from splitoptpy.problems.dantzig_wolfe import (
    generate_random_block_lp,
    problem_01,
    problem_02,
)
from splitoptpy.problems.functions import build_default_dataframes


def _write_lp_to_mps(lp: LinearProgram, path: Path) -> None:
    """Writes a LinearProgram to an MPS file via HiGHS for roundtrip tests."""
    h = hp.Highs()
    h.setOptionValue("output_flag", False)
    hlp = hp.HighsLp()
    hlp.num_col_ = lp.num_vars
    hlp.num_row_ = lp.num_constrs
    hlp.col_cost_ = lp.c
    hlp.col_lower_ = np.where(np.isfinite(lp.lb), lp.lb, -hp.kHighsInf)
    hlp.col_upper_ = np.where(np.isfinite(lp.ub), lp.ub, hp.kHighsInf)

    row_lo = np.full(lp.num_constrs, -hp.kHighsInf, dtype=np.float64)
    row_hi = np.full(lp.num_constrs, hp.kHighsInf, dtype=np.float64)
    for i, sense in enumerate(lp.senses):
        if sense == "L":
            row_hi[i] = lp.rhs[i]
        elif sense == "G":
            row_lo[i] = lp.rhs[i]
        else:
            row_lo[i] = lp.rhs[i]
            row_hi[i] = lp.rhs[i]
    hlp.row_lower_ = row_lo
    hlp.row_upper_ = row_hi

    hlp.a_matrix_.format_ = hp.MatrixFormat.kColwise
    hlp.a_matrix_.start_ = lp.A.indptr.astype(np.int32)
    hlp.a_matrix_.index_ = lp.A.indices.astype(np.int32)
    hlp.a_matrix_.value_ = lp.A.data
    hlp.col_names_ = list(lp.var_names)
    hlp.row_names_ = list(lp.constr_names)
    hlp.integrality_ = [
        hp.HighsVarType.kContinuous if vt == "C" else hp.HighsVarType.kInteger
        for vt in lp.vtypes
    ]
    h.passModel(hlp)
    assert h.writeModel(str(path)) != hp.HighsStatus.kError


def test_linear_program_from_dataframes_matches_arrays() -> None:
    c = np.array([-2.0, -1.0, -3.0])
    A = np.array([[1.0, 0.0, 2.0], [0.0, 4.0, 1.0]])
    b = np.array([5.0, 8.0])

    dfs = build_default_dataframes(c, A, b)
    lp = LinearProgram.from_dataframes(*dfs)
    assert sp.isspmatrix_csc(lp.A)
    assert lp.nnz == 4
    np.testing.assert_allclose(lp.A.toarray(), A)
    np.testing.assert_allclose(lp.c, c)
    np.testing.assert_allclose(lp.rhs, b)


def test_infer_col_blocks_detects_blocks_mov_and_linking_vars() -> None:
    A = sp.csc_matrix(
        [
            [1.0, 1.0, 1.0],  # master (0)
            [2.0, 0.0, 0.0],  # block 1
            [0.0, 3.0, 0.0],  # block 2
        ]
    )
    row_blocks = np.array([0, 1, 2], dtype=np.int32)
    col_blocks = infer_col_blocks(A, row_blocks, ["x1", "x2", "y_mov"])
    np.testing.assert_array_equal(col_blocks, [1, 2, 0])

    # Column 0 now touches both block 1 and block 2 -> linking variable error.
    A_bad = sp.csc_matrix(
        [
            [1.0, 1.0],
            [2.0, 0.0],
            [5.0, 3.0],
        ]
    )
    with pytest.raises(ValueError, match="multiple subproblem blocks"):
        infer_col_blocks(A_bad, row_blocks, ["x_link", "x2"])


def test_problem_01_and_02_decompose_and_reconstruct() -> None:
    for builder, expected_mov in [(problem_01, False), (problem_02, True)]:
        lp, dw = builder()
        assert dw.has_master_only_vars is expected_mov
        assert dw.n_subproblems == 2

        reconstructed = dw.to_linear_program()
        np.testing.assert_allclose(reconstructed.A.toarray(), lp.A.toarray())
        np.testing.assert_allclose(reconstructed.c, lp.c)
        np.testing.assert_allclose(reconstructed.rhs, lp.rhs)
        np.testing.assert_array_equal(reconstructed.senses, lp.senses)
        assert reconstructed.var_names == lp.var_names
        assert reconstructed.constr_names == lp.constr_names


def test_parse_mps_and_dec_roundtrip(tmp_path: Path) -> None:
    dw_orig = generate_random_block_lp(
        n_blocks=3,
        block_rows=6,
        block_cols=8,
        master_rows=4,
        n_mov=3,
        density=0.5,
        integer=True,
        seed=7,
    )
    lp_orig = dw_orig.to_linear_program()

    mps_path = tmp_path / "sample.mps"
    dec_path = tmp_path / "sample.dec"
    _write_lp_to_mps(lp_orig, mps_path)

    dec_lines = [
        "\\ Test DEC file",
        "PRESOLVED",
        "0",
        "NBLOCKS",
        str(dw_orig.n_subproblems),
        "MASTERCONSS",
        *dw_orig.master.constr_names,
    ]
    for block in dw_orig.blocks:
        dec_lines.append(f"BLOCK {block.block_id + 1}")
        dec_lines.extend(block.constr_names)
    dec_path.write_text("\n".join(dec_lines) + "\n", encoding="utf-8")

    # Verify parse_mps independently
    lp_parsed = parse_mps(mps_path)
    assert lp_parsed.num_vars == lp_orig.num_vars
    assert lp_parsed.num_constrs == lp_orig.num_constrs
    assert sp.isspmatrix_csc(lp_parsed.A)
    np.testing.assert_allclose(lp_parsed.c, lp_orig.c)
    np.testing.assert_allclose(lp_parsed.A.toarray(), lp_orig.A.toarray())
    np.testing.assert_array_equal(lp_parsed.vtypes, lp_orig.vtypes)

    # Verify parse_dec independently
    dec_map = parse_dec(dec_path)
    assert len(dec_map) == lp_orig.num_constrs

    # Verify parse_mps_dec directly builds DWProblem matching original
    dw_parsed = parse_mps_dec(mps_path, dec_path)
    assert dw_parsed.n_subproblems == dw_orig.n_subproblems
    assert dw_parsed.master_size == dw_orig.master_size
    assert dw_parsed.has_master_only_vars is True
    assert dw_parsed.master.num_mov == 3

    # Reconstruct and check matrix equality (columns/rows match original order)
    lp_roundtrip = dw_parsed.to_linear_program()
    np.testing.assert_allclose(
        lp_roundtrip.A.toarray(), lp_orig.A.toarray(), atol=1e-9
    )
    np.testing.assert_allclose(lp_roundtrip.c, lp_orig.c, atol=1e-9)
    np.testing.assert_allclose(lp_roundtrip.rhs, lp_orig.rhs, atol=1e-9)


def test_parse_dec_duplicate_constraint_raises(tmp_path: Path) -> None:
    dec_path = tmp_path / "dup.dec"
    dec_path.write_text(
        "MASTERCONSS\nc1\nBLOCK 1\nc1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="multiple blocks"):
        parse_dec(dec_path)


def test_from_linear_program_handles_non_contiguous_rows() -> None:
    # Interleaved rows and columns (not pre-sorted by block).
    A = np.array(
        [
            [0.0, 2.0, 0.0, 0.0],  # block 2
            [1.0, 1.0, 1.0, 1.0],  # master
            [3.0, 0.0, 0.0, 0.0],  # block 1
            [0.0, 0.0, 4.0, 0.0],  # block 1
        ]
    )
    lp = LinearProgram.from_arrays(
        c=[-1.0, -2.0, -3.0, -4.0],
        A=A,
        rhs=[5.0, 10.0, 6.0, 7.0],
        var_names=["x_b1_a", "x_b2", "x_b1_b", "y_mov"],
        constr_names=["r_b2", "r_m", "r_b1_a", "r_b1_b"],
    )
    row_blocks = np.array([2, 0, 1, 1], dtype=np.int32)
    dw = DWProblem.from_linear_program(lp, row_blocks)

    assert dw.n_subproblems == 2
    assert dw.master.constr_names == ("r_m",)
    assert dw.master.var_names_mov == ("y_mov",)
    assert dw.blocks[0].var_names == ("x_b1_a", "x_b1_b")
    assert dw.blocks[0].constr_names == ("r_b1_a", "r_b1_b")
    assert dw.blocks[1].var_names == ("x_b2",)
    assert dw.blocks[1].constr_names == ("r_b2",)
