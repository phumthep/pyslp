"""Memory-efficient MPS and DEC parsers for block-diagonal optimization."""

from __future__ import annotations

import gc
from pathlib import Path
import re

import highspy as hp
import numpy as np
import scipy.sparse as sp

from splitoptpy.config import SolverBackendName
from splitoptpy.problem_class import DWProblem, LinearProgram

_BLOCK_HEADER_RE = re.compile(r"^BLOCK\s+(\d+)$")


def _parse_mps_with_highs(path: Path) -> LinearProgram:
    """Reads an MPS file into a sparse LinearProgram using HiGHS."""
    highs = hp.Highs()
    highs.setOptionValue("output_flag", False)
    status = highs.readModel(str(path))
    if status == hp.HighsStatus.kError:
        highs.clearModel()
        raise ValueError(f"HiGHS failed to read MPS file: {path}")

    lp = highs.getLp()
    n_rows = int(lp.num_row_)
    n_cols = int(lp.num_col_)

    c = np.asarray(lp.col_cost_, dtype=np.float64).copy()
    obj_offset = float(lp.offset_)
    if lp.sense_ == hp.ObjSense.kMaximize:
        c = -c
        obj_offset = -obj_offset

    lb = np.asarray(lp.col_lower_, dtype=np.float64).copy()
    ub = np.asarray(lp.col_upper_, dtype=np.float64).copy()
    lb[lb <= -hp.kHighsInf] = -np.inf
    ub[ub >= hp.kHighsInf] = np.inf

    row_lower = np.asarray(lp.row_lower_, dtype=np.float64)
    row_upper = np.asarray(lp.row_upper_, dtype=np.float64)

    rhs = np.empty(n_rows, dtype=np.float64)
    senses = np.empty(n_rows, dtype="<U1")
    keep_rows: list[int] = []

    for i in range(n_rows):
        lo = row_lower[i]
        hi = row_upper[i]
        lo_inf = not np.isfinite(lo) or lo <= -hp.kHighsInf
        hi_inf = not np.isfinite(hi) or hi >= hp.kHighsInf
        if lo_inf and hi_inf:
            # Free row (not a binding constraint); drop it.
            continue
        if not lo_inf and not hi_inf:
            if np.isclose(lo, hi, rtol=0.0, atol=1e-12):
                rhs[i] = lo
                senses[i] = "E"
            else:
                highs.clearModel()
                raise ValueError(
                    f"Ranged constraint at row {i} ({lo} <= a^T x <= {hi}) "
                    "is not supported."
                )
        elif hi_inf:
            rhs[i] = lo
            senses[i] = "G"
        else:
            rhs[i] = hi
            senses[i] = "L"
        keep_rows.append(i)

    amat = lp.a_matrix_
    starts = np.asarray(amat.start_, dtype=np.int32).copy()
    indices = np.asarray(amat.index_, dtype=np.int32).copy()
    values = np.asarray(amat.value_, dtype=np.float64).copy()

    if amat.format_ == hp.MatrixFormat.kRowwise:
        a_mat = sp.csr_matrix(
            (values, indices, starts), shape=(n_rows, n_cols), dtype=np.float64
        ).tocsc()
    else:
        a_mat = sp.csc_matrix(
            (values, indices, starts), shape=(n_rows, n_cols), dtype=np.float64
        )

    integrality = lp.integrality_
    if len(integrality) == n_cols:
        vtypes = np.empty(n_cols, dtype="<U1")
        for j, vtype in enumerate(integrality):
            if vtype == hp.HighsVarType.kContinuous:
                vtypes[j] = "C"
            elif lb[j] == 0.0 and ub[j] == 1.0:
                vtypes[j] = "B"
            else:
                vtypes[j] = "I"
    else:
        vtypes = np.full(n_cols, "C", dtype="<U1")

    var_names = (
        tuple(lp.col_names_)
        if len(lp.col_names_) == n_cols
        else tuple(f"var_{j}" for j in range(n_cols))
    )
    all_constr_names = (
        tuple(lp.row_names_)
        if len(lp.row_names_) == n_rows
        else tuple(f"constr_{i}" for i in range(n_rows))
    )

    # Free HiGHS C++ memory immediately after extracting NumPy/SciPy buffers.
    highs.clearModel()
    del lp
    del highs

    if len(keep_rows) < n_rows:
        keep_idx = np.asarray(keep_rows, dtype=np.int32)
        a_mat = a_mat[keep_idx, :].tocsc()
        rhs = rhs[keep_idx]
        senses = senses[keep_idx]
        constr_names = tuple(all_constr_names[i] for i in keep_rows)
    else:
        constr_names = all_constr_names

    return LinearProgram(
        c=c,
        A=a_mat,
        rhs=rhs,
        senses=senses,
        lb=lb,
        ub=ub,
        vtypes=vtypes,
        var_names=var_names,
        constr_names=constr_names,
        obj_offset=obj_offset,
        name=path.stem,
    )


def _parse_mps_with_gurobi(path: Path) -> LinearProgram:
    """Reads an MPS file into a sparse LinearProgram using Gurobi."""
    try:
        import gurobipy as gp
    except ImportError as exc:
        raise ImportError(
            "gurobipy is required when backend='gurobi'. "
            "Install it with `uv sync --extra gurobi` or use backend='highs'."
        ) from exc

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    try:
        model = gp.read(str(path), env=env)
        try:
            a_csc = sp.csc_matrix(model.getA(), dtype=np.float64)
            c = np.asarray(model.getAttr("Obj"), dtype=np.float64)
            obj_offset = float(model.ObjCon)
            if model.ModelSense == gp.GRB.MAXIMIZE:
                c = -c
                obj_offset = -obj_offset

            lb = np.asarray(model.getAttr("LB"), dtype=np.float64)
            ub = np.asarray(model.getAttr("UB"), dtype=np.float64)
            vtypes = np.asarray(model.getAttr("VType"), dtype="<U1")
            rhs = np.asarray(model.getAttr("RHS"), dtype=np.float64)
            senses = np.asarray(model.getAttr("Sense"), dtype="<U1")
            var_names = tuple(model.getAttr("VarName"))
            constr_names = tuple(model.getAttr("ConstrName"))
        finally:
            model.dispose()
    finally:
        env.dispose()

    return LinearProgram(
        c=c,
        A=a_csc,
        rhs=rhs,
        senses=senses,
        lb=lb,
        ub=ub,
        vtypes=vtypes,
        var_names=var_names,
        constr_names=constr_names,
        obj_offset=obj_offset,
        name=path.stem,
    )


def parse_mps(
    path: str | Path,
    backend: SolverBackendName = "highs",
) -> LinearProgram:
    """Parses an MPS file into a sparse LinearProgram.

    Args:
        path: Path to the ``.mps`` (or ``.mps.gz``) file.
        backend: Reader backend (``"highs"`` by default, or ``"gurobi"``).

    Returns:
        Sparse ``LinearProgram`` with solver reader memory already released.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If ``backend`` is unsupported or file parsing fails.
    """
    mps_path = Path(path)
    if not mps_path.exists():
        raise FileNotFoundError(f"MPS file not found: {mps_path}")

    if backend == "highs":
        return _parse_mps_with_highs(mps_path)
    if backend == "gurobi":
        return _parse_mps_with_gurobi(mps_path)
    raise ValueError(
        f"Unsupported MPS reader backend {backend!r}. "
        "Expected 'highs' or 'gurobi'."
    )


def parse_dec(path: str | Path) -> dict[str, int]:
    """Parses a GCG DEC file mapping constraint names to block IDs.

    Master constraints under ``MASTERCONSS`` receive block ID ``0``. Block
    constraints under ``BLOCK <k>`` receive integer block ID ``k >= 1``.

    Args:
        path: Path to the ``.dec`` file.

    Returns:
        Dictionary mapping each constraint name to its block ID.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If a constraint appears more than once or no blocks are
            found.
    """
    dec_path = Path(path)
    if not dec_path.exists():
        raise FileNotFoundError(f"DEC file not found: {dec_path}")

    constr_to_block: dict[str, int] = {}
    cur_section: int | None = None
    skip_next_value = False

    with dec_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("\\") or line.startswith("#"):
                continue

            if line in ("PRESOLVED", "NBLOCKS"):
                cur_section = None
                skip_next_value = True
                continue

            if line == "MASTERCONSS":
                cur_section = 0
                skip_next_value = False
                continue

            block_match = _BLOCK_HEADER_RE.fullmatch(line)
            if block_match is not None:
                block_id = int(block_match.group(1))
                if block_id < 1:
                    raise ValueError(
                        f"Block IDs in DEC file must be >= 1, got {block_id}."
                    )
                cur_section = block_id
                skip_next_value = False
                continue

            if skip_next_value:
                skip_next_value = False
                continue

            if cur_section is not None:
                if line in constr_to_block:
                    raise ValueError(
                        f"Constraint {line!r} is assigned to multiple blocks "
                        f"in {dec_path}."
                    )
                constr_to_block[line] = cur_section

    if not any(bid > 0 for bid in constr_to_block.values()):
        raise ValueError(f"No subproblem blocks found in DEC file: {dec_path}")

    return constr_to_block


def parse_mps_dec(
    path_mps: str | Path,
    path_dec: str | Path,
    backend: SolverBackendName = "highs",
) -> DWProblem:
    """Parses MPS and DEC files directly into a sparse DWProblem.

    Immediately drops the intermediate monolithic ``LinearProgram`` once
    decomposed to minimize peak memory footprint.

    Args:
        path_mps: Path to the MPS optimization instance.
        path_dec: Path to the GCG DEC decomposition file.
        backend: Reader backend for the MPS file (``"highs"`` or ``"gurobi"``).

    Returns:
        Memory-efficient ``DWProblem`` containing only sparse master and block
        matrices.

    Raises:
        ValueError: If any MPS constraint is missing from the DEC file or if
            variables link multiple subproblem blocks.
    """
    lp = parse_mps(path_mps, backend=backend)
    constr_to_block = parse_dec(path_dec)

    missing = [name for name in lp.constr_names if name not in constr_to_block]
    if missing:
        sample = ", ".join(repr(n) for n in missing[:5])
        raise ValueError(
            f"{len(missing)} constraint(s) from {path_mps} are missing in "
            f"{path_dec} (e.g., {sample})."
        )

    row_block_ids = np.fromiter(
        (constr_to_block[name] for name in lp.constr_names),
        dtype=np.int32,
        count=lp.num_constrs,
    )

    dw_problem = DWProblem.from_linear_program(lp, row_block_ids)

    # Release the monolithic matrix before returning.
    del lp
    del constr_to_block
    gc.collect()
    return dw_problem
