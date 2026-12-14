"""Sparse optimization problem and Dantzig-Wolfe data structures."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

_SENSE_MAP: dict[str, str] = {
    "L": "L",
    "<": "L",
    "<=": "L",
    "G": "G",
    ">": "G",
    ">=": "G",
    "E": "E",
    "=": "E",
    "==": "E",
}

_VTYPE_MAP: dict[str, str] = {
    "C": "C",
    "CONTINUOUS": "C",
    "B": "B",
    "BINARY": "B",
    "I": "I",
    "INTEGER": "I",
}


def normalize_senses(senses: Sequence[str] | np.ndarray) -> np.ndarray:
    """Normalizes constraint sense strings to canonical codes ('L', 'G', 'E').

    Args:
        senses: Sequence of constraint inequality indicators.

    Returns:
        1D NumPy array of single-character sense codes.

    Raises:
        ValueError: If any sense string is unrecognized.
    """
    normalized: list[str] = []
    for raw in senses:
        key = str(raw).strip().upper()
        if key not in _SENSE_MAP:
            raise ValueError(
                f"Unsupported constraint sense {raw!r}. "
                "Expected '<', '<=', 'L', '>', '>=', 'G', '=', '==', or 'E'."
            )
        normalized.append(_SENSE_MAP[key])
    return np.asarray(normalized, dtype="<U1")


def normalize_vtypes(vtypes: Sequence[str] | np.ndarray) -> np.ndarray:
    """Normalizes variable type strings to canonical codes ('C', 'B', 'I').

    Args:
        vtypes: Sequence of variable type indicators.

    Returns:
        1D NumPy array of single-character variable type codes.

    Raises:
        ValueError: If any variable type string is unrecognized.
    """
    normalized: list[str] = []
    for raw in vtypes:
        key = str(raw).strip().upper()
        if key not in _VTYPE_MAP:
            raise ValueError(
                f"Unsupported variable type {raw!r}. "
                "Expected 'C', 'Continuous', 'B', 'Binary', 'I', or 'Integer'."
            )
        normalized.append(_VTYPE_MAP[key])
    return np.asarray(normalized, dtype="<U1")


def _to_csc(matrix: sp.spmatrix | np.ndarray) -> sp.csc_matrix:
    """Converts a dense or sparse 2D matrix into a float64 CSC sparse matrix."""
    if sp.issparse(matrix):
        csc = sp.csc_matrix(matrix, dtype=np.float64)
    else:
        arr = np.asarray(matrix, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(
                f"Expected 2D constraint matrix, got ndim={arr.ndim}."
            )
        csc = sp.csc_matrix(arr, dtype=np.float64)
    csc.eliminate_zeros()
    csc.sort_indices()
    return csc


def infer_col_blocks(
    A: sp.csc_matrix,
    row_block_ids: np.ndarray,
    var_names: Sequence[str] | None = None,
) -> np.ndarray:
    """Infers variable block memberships from constraint block memberships.

    Runs in O(nnz) using vectorized NumPy operations over CSC sparse storage.
    Row block ID ``0`` denotes master (linking) constraints, and IDs ``>= 1``
    denote subproblem blocks. Variables appearing only in master constraints
    (or in no constraints) receive block ID ``0`` (master-only variables).

    Args:
        A: Sparse constraint matrix in CSC format of shape ``(m, n)``.
        row_block_ids: 1D integer array of length ``m`` assigning each row to
            ``0`` (master) or ``1..K`` (subproblem block).
        var_names: Optional variable names used for clearer error messages.

    Returns:
        1D int32 array of length ``n`` assigning each column to ``0``
        (master-only) or ``1..K`` (unique subproblem block).

    Raises:
        ValueError: If any variable has nonzeros in more than one subproblem
            block (i.e., a linking variable across blocks).
    """
    n_rows, n_cols = A.shape
    row_blocks = np.asarray(row_block_ids, dtype=np.int32)
    if row_blocks.shape != (n_rows,):
        raise ValueError(
            f"row_block_ids length {len(row_blocks)} does not match "
            f"number of rows {n_rows}."
        )
    if np.any(row_blocks < 0):
        raise ValueError("row_block_ids must be non-negative integers.")

    if n_cols == 0 or A.nnz == 0:
        return np.zeros(n_cols, dtype=np.int32)

    col_indices = np.repeat(
        np.arange(n_cols, dtype=np.int32), np.diff(A.indptr)
    )
    nz_row_blocks = row_blocks[A.indices]
    block_mask = nz_row_blocks > 0

    col_min = np.full(n_cols, np.iinfo(np.int32).max, dtype=np.int32)
    col_max = np.zeros(n_cols, dtype=np.int32)

    if np.any(block_mask):
        cols_in_blocks = col_indices[block_mask]
        blocks_hit = nz_row_blocks[block_mask]
        np.minimum.at(col_min, cols_in_blocks, blocks_hit)
        np.maximum.at(col_max, cols_in_blocks, blocks_hit)

    multi_block_cols = np.flatnonzero((col_max > 0) & (col_min != col_max))
    if multi_block_cols.size > 0:
        first_col = int(multi_block_cols[0])
        name = (
            var_names[first_col]
            if var_names is not None
            else f"col_{first_col}"
        )
        raise ValueError(
            f"Variable {name!r} appears in multiple subproblem blocks "
            f"(at least blocks {int(col_min[first_col])} and "
            f"{int(col_max[first_col])})."
        )

    return col_max


@dataclass(slots=True)
class LinearProgram:
    """Sparse representation of a minimization linear or mixed-integer program.

    Formulation:
        min  c^T x + obj_offset
        s.t. A x {<=, >=, =} rhs
             lb <= x <= ub
             x_j in {Continuous, Binary, Integer}

    Attributes:
        c: 1D float64 objective coefficients of shape ``(n,)``.
        A: Sparse CSC constraint matrix of shape ``(m, n)``.
        rhs: 1D float64 right-hand side vector of shape ``(m,)``.
        senses: 1D array of canonical sense codes ('L', 'G', 'E'), shape
            ``(m,)``.
        lb: 1D float64 variable lower bounds of shape ``(n,)``.
        ub: 1D float64 variable upper bounds of shape ``(n,)``.
        vtypes: 1D array of canonical variable types ('C', 'B', 'I'), shape
            ``(n,)``.
        var_names: Tuple of ``n`` variable names.
        constr_names: Tuple of ``m`` constraint names.
        obj_offset: Constant objective offset.
        name: Human-readable problem name.
    """

    c: np.ndarray
    A: sp.csc_matrix
    rhs: np.ndarray
    senses: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    vtypes: np.ndarray
    var_names: tuple[str, ...]
    constr_names: tuple[str, ...]
    obj_offset: float = 0.0
    name: str = "problem"

    def __post_init__(self) -> None:
        self.A = _to_csc(self.A)
        m, n = self.A.shape
        self.c = np.asarray(self.c, dtype=np.float64).reshape(-1)
        self.rhs = np.asarray(self.rhs, dtype=np.float64).reshape(-1)
        self.senses = normalize_senses(self.senses)
        self.lb = np.asarray(self.lb, dtype=np.float64).reshape(-1)
        self.ub = np.asarray(self.ub, dtype=np.float64).reshape(-1)
        self.vtypes = normalize_vtypes(self.vtypes)
        self.var_names = tuple(str(v) for v in self.var_names)
        self.constr_names = tuple(str(r) for r in self.constr_names)

        if self.c.shape != (n,):
            raise ValueError(f"c length {len(self.c)} != num_vars {n}.")
        if self.rhs.shape != (m,):
            raise ValueError(f"rhs length {len(self.rhs)} != num_constrs {m}.")
        if self.senses.shape != (m,):
            raise ValueError(
                f"senses length {len(self.senses)} != num_constrs {m}."
            )
        if self.lb.shape != (n,) or self.ub.shape != (n,):
            raise ValueError("lb and ub lengths must match num_vars.")
        if self.vtypes.shape != (n,):
            raise ValueError(
                f"vtypes length {len(self.vtypes)} != num_vars {n}."
            )
        if len(self.var_names) != n:
            raise ValueError(
                f"var_names length {len(self.var_names)} != num_vars {n}."
            )
        if len(self.constr_names) != m:
            raise ValueError(
                f"constr_names length {len(self.constr_names)} != "
                f"num_constrs {m}."
            )

    @property
    def num_vars(self) -> int:
        """Number of decision variables."""
        return int(self.A.shape[1])

    @property
    def num_constrs(self) -> int:
        """Number of linear constraints."""
        return int(self.A.shape[0])

    @property
    def nnz(self) -> int:
        """Number of stored nonzeros in the constraint matrix."""
        return int(self.A.nnz)

    @classmethod
    def from_arrays(
        cls,
        c: Sequence[float] | np.ndarray,
        A: sp.spmatrix | np.ndarray,
        rhs: Sequence[float] | np.ndarray,
        senses: Sequence[str] | np.ndarray | None = None,
        lb: Sequence[float] | np.ndarray | None = None,
        ub: Sequence[float] | np.ndarray | None = None,
        vtypes: Sequence[str] | np.ndarray | None = None,
        var_names: Sequence[str] | None = None,
        constr_names: Sequence[str] | None = None,
        obj_offset: float = 0.0,
        name: str = "problem",
    ) -> LinearProgram:
        """Constructs a LinearProgram from arrays with sensible defaults.

        Defaults assume non-negative continuous variables (``0 <= x < inf``)
        and less-than-or-equal constraints (``A x <= rhs``).

        Args:
            c: Objective coefficients.
            A: Dense or sparse 2D constraint matrix.
            rhs: Right-hand side values.
            senses: Constraint senses; defaults to all ``'L'``.
            lb: Variable lower bounds; defaults to all ``0.0``.
            ub: Variable upper bounds; defaults to all ``np.inf``.
            vtypes: Variable types; defaults to all ``'C'``.
            var_names: Optional variable names.
            constr_names: Optional constraint names.
            obj_offset: Optional constant objective offset.
            name: Problem name.

        Returns:
            A validated LinearProgram with CSC sparse matrix storage.
        """
        a_csc = _to_csc(A)
        m, n = a_csc.shape
        return cls(
            c=np.asarray(c, dtype=np.float64),
            A=a_csc,
            rhs=np.asarray(rhs, dtype=np.float64),
            senses=(
                np.full(m, "L", dtype="<U1")
                if senses is None
                else normalize_senses(senses)
            ),
            lb=np.zeros(n, dtype=np.float64) if lb is None else np.asarray(lb),
            ub=(
                np.full(n, np.inf, dtype=np.float64)
                if ub is None
                else np.asarray(ub)
            ),
            vtypes=(
                np.full(n, "C", dtype="<U1")
                if vtypes is None
                else normalize_vtypes(vtypes)
            ),
            var_names=(
                tuple(f"var_{j}" for j in range(n))
                if var_names is None
                else tuple(var_names)
            ),
            constr_names=(
                tuple(f"constr_{i}" for i in range(m))
                if constr_names is None
                else tuple(constr_names)
            ),
            obj_offset=float(obj_offset),
            name=name,
        )

    @classmethod
    def from_dataframes(
        cls,
        obj_coeffs: pd.DataFrame,
        A: pd.DataFrame,
        rhs: pd.DataFrame,
        inequalities: pd.DataFrame,
        var_info: pd.DataFrame,
        name: str = "problem",
    ) -> LinearProgram:
        """Constructs a sparse LinearProgram from the legacy 5-DataFrame format.

        Args:
            obj_coeffs: Single-column DataFrame indexed by variable names.
            A: Constraint matrix DataFrame (rows=constraints, cols=variables).
            rhs: Single-column DataFrame indexed by constraint names.
            inequalities: Single-column DataFrame of senses indexed by
                constraint names.
            var_info: DataFrame indexed by variable names with ``type``,
                ``lower``, and ``upper`` columns.
            name: Problem name.

        Returns:
            A sparse LinearProgram aligned to ``A.index`` and ``A.columns``.
        """
        row_names = list(A.index)
        col_names = list(A.columns)
        c_aligned = obj_coeffs.loc[col_names].iloc[:, 0].to_numpy(dtype=float)
        rhs_aligned = rhs.loc[row_names].iloc[:, 0].to_numpy(dtype=float)
        senses_aligned = inequalities.loc[row_names].iloc[:, 0].to_numpy()
        vinfo_aligned = var_info.loc[col_names]

        return cls.from_arrays(
            c=c_aligned,
            A=sp.csc_matrix(A.to_numpy(dtype=np.float64)),
            rhs=rhs_aligned,
            senses=senses_aligned,
            lb=vinfo_aligned["lower"].to_numpy(dtype=np.float64),
            ub=vinfo_aligned["upper"].to_numpy(dtype=np.float64),
            vtypes=vinfo_aligned["type"].to_numpy(),
            var_names=col_names,
            constr_names=row_names,
            name=name,
        )


OptProblem = LinearProgram


@dataclass(slots=True)
class BlockData:
    """Sparse data for a single Dantzig-Wolfe pricing subproblem block.

    Attributes:
        block_id: Zero-based index of this subproblem block.
        c: Original objective coefficients for block variables, shape
            ``(n_j,)``.
        A_block: Sparse CSC matrix for block-local constraints, shape
            ``(m_j, n_j)``.
        A_master: Sparse CSC matrix for this block's contribution to master
            constraints, shape ``(m_0, n_j)``.
        rhs: Right-hand side vector for block-local constraints, shape
            ``(m_j,)``.
        senses: Canonical sense codes for block-local constraints, shape
            ``(m_j,)``.
        lb: Lower bounds for block variables, shape ``(n_j,)``.
        ub: Upper bounds for block variables, shape ``(n_j,)``.
        vtypes: Canonical variable types for block variables, shape ``(n_j,)``.
        var_names: Tuple of ``n_j`` variable names.
        constr_names: Tuple of ``m_j`` block-local constraint names.
    """

    block_id: int
    c: np.ndarray
    A_block: sp.csc_matrix
    A_master: sp.csc_matrix
    rhs: np.ndarray
    senses: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    vtypes: np.ndarray
    var_names: tuple[str, ...]
    constr_names: tuple[str, ...]

    @property
    def num_vars(self) -> int:
        """Number of variables in this subproblem block."""
        return int(self.A_block.shape[1])

    @property
    def num_constrs(self) -> int:
        """Number of local constraints in this subproblem block."""
        return int(self.A_block.shape[0])


@dataclass(slots=True)
class MasterData:
    """Sparse data for the master constraints and optional master-only vars.

    When no master-only variables exist, the ``*_mov`` arrays have length 0 and
    ``A_mov`` has shape ``(m_0, 0)``.

    Attributes:
        rhs: Right-hand side of master coupling constraints, shape ``(m_0,)``.
        senses: Canonical sense codes of master coupling constraints, shape
            ``(m_0,)``.
        constr_names: Tuple of ``m_0`` master constraint names.
        c_mov: Objective coefficients of master-only variables, shape
            ``(n_mov,)``.
        A_mov: Sparse CSC constraint matrix for master-only variables, shape
            ``(m_0, n_mov)``.
        lb_mov: Lower bounds of master-only variables, shape ``(n_mov,)``.
        ub_mov: Upper bounds of master-only variables, shape ``(n_mov,)``.
        vtypes_mov: Canonical variable types of master-only variables, shape
            ``(n_mov,)``.
        var_names_mov: Tuple of ``n_mov`` master-only variable names.
    """

    rhs: np.ndarray
    senses: np.ndarray
    constr_names: tuple[str, ...]
    c_mov: np.ndarray
    A_mov: sp.csc_matrix
    lb_mov: np.ndarray
    ub_mov: np.ndarray
    vtypes_mov: np.ndarray
    var_names_mov: tuple[str, ...]

    @property
    def num_constrs(self) -> int:
        """Number of master (coupling) constraints."""
        return int(len(self.rhs))

    @property
    def num_mov(self) -> int:
        """Number of master-only variables."""
        return int(len(self.c_mov))

    @property
    def has_mov(self) -> bool:
        """Whether this problem has master-only variables."""
        return self.num_mov > 0


@dataclass(slots=True)
class DWProblem:
    """Memory-efficient decomposed problem ready for Dantzig-Wolfe.

    Unlike holding a full monolithic matrix, ``DWProblem`` stores only the
    sparse master slice and per-block sparse matrices. Once constructed, the
    original ``LinearProgram`` can be discarded to free memory.

    Attributes:
        master: Master coupling constraints and optional master-only variables.
        blocks: Tuple of ``K`` independent ``BlockData`` subproblems.
        obj_offset: Constant objective offset from the original model.
        name: Human-readable problem name.
    """

    master: MasterData
    blocks: tuple[BlockData, ...]
    obj_offset: float = 0.0
    name: str = "dw_problem"

    @property
    def n_subproblems(self) -> int:
        """Number of subproblem blocks."""
        return len(self.blocks)

    @property
    def master_size(self) -> int:
        """Number of master (coupling) constraints."""
        return self.master.num_constrs

    @property
    def has_master_only_vars(self) -> bool:
        """Whether the master problem includes master-only variables."""
        return self.master.has_mov

    @property
    def num_vars(self) -> int:
        """Total number of original variables across all blocks and master."""
        return sum(b.num_vars for b in self.blocks) + self.master.num_mov

    @property
    def var_names(self) -> tuple[str, ...]:
        """All original variable names in canonical block-then-MOV order."""
        names: list[str] = []
        for block in self.blocks:
            names.extend(block.var_names)
        names.extend(self.master.var_names_mov)
        return tuple(names)

    @classmethod
    def from_linear_program(
        cls,
        lp: LinearProgram,
        row_block_ids: Sequence[int] | np.ndarray,
        col_block_ids: Sequence[int] | np.ndarray | None = None,
    ) -> DWProblem:
        """Decomposes a sparse LinearProgram directly into sparse blocks.

        Executes in O(m + n + nnz) without forming any dense arrays or full
        permuted matrix copies.

        Args:
            lp: Source sparse LinearProgram.
            row_block_ids: Integer block ID for each row (``0`` = master,
                ``1..K`` = subproblem block).
            col_block_ids: Optional integer block ID for each column (``0`` =
                master-only, ``1..K`` = subproblem block). If omitted, inferred
                automatically in O(nnz) from ``lp.A`` and ``row_block_ids``.

        Returns:
            A self-contained ``DWProblem`` that does not reference ``lp``.

        Raises:
            ValueError: If no subproblem blocks are defined or if a column
                has nonzeros outside its assigned block and master rows.
        """
        row_blocks = np.asarray(row_block_ids, dtype=np.int32)
        if row_blocks.shape != (lp.num_constrs,):
            raise ValueError(
                f"row_block_ids length {len(row_blocks)} != "
                f"lp.num_constrs {lp.num_constrs}."
            )

        if col_block_ids is None:
            col_blocks = infer_col_blocks(lp.A, row_blocks, lp.var_names)
        else:
            col_blocks = np.asarray(col_block_ids, dtype=np.int32)
            if col_blocks.shape != (lp.num_vars,):
                raise ValueError(
                    f"col_block_ids length {len(col_blocks)} != "
                    f"lp.num_vars {lp.num_vars}."
                )

        unique_block_ids = sorted(
            int(b) for b in np.unique(row_blocks) if b > 0
        )
        if not unique_block_ids:
            raise ValueError(
                "At least one subproblem block (block_id > 0) is required."
            )

        # Map each global row index to its local row position inside its
        # assigned partition (master or block k).
        row_local_idx = np.empty(lp.num_constrs, dtype=np.int32)
        master_rows = np.flatnonzero(row_blocks == 0)
        row_local_idx[master_rows] = np.arange(master_rows.size, dtype=np.int32)
        m_master = int(master_rows.size)

        block_rows_map: dict[int, np.ndarray] = {}
        for bid in unique_block_ids:
            b_rows = np.flatnonzero(row_blocks == bid)
            row_local_idx[b_rows] = np.arange(b_rows.size, dtype=np.int32)
            block_rows_map[bid] = b_rows

        A = lp.A

        # Extract master-only variables (col_block_id == 0).
        mov_cols = np.flatnonzero(col_blocks == 0)
        if mov_cols.size > 0:
            mov_slice = A[:, mov_cols]
            if mov_slice.nnz > 0:
                mov_rblocks = row_blocks[mov_slice.indices]
                if not np.all(mov_rblocks == 0):
                    raise ValueError(
                        "Master-only variables cannot have nonzeros in "
                        "subproblem constraints."
                    )
                mov_col_ids = np.repeat(
                    np.arange(mov_cols.size, dtype=np.int32),
                    np.diff(mov_slice.indptr),
                )
                A_mov = sp.csc_matrix(
                    (
                        mov_slice.data.copy(),
                        (row_local_idx[mov_slice.indices], mov_col_ids),
                    ),
                    shape=(m_master, mov_cols.size),
                    dtype=np.float64,
                )
            else:
                A_mov = sp.csc_matrix(
                    (m_master, mov_cols.size), dtype=np.float64
                )
        else:
            A_mov = sp.csc_matrix((m_master, 0), dtype=np.float64)

        master = MasterData(
            rhs=lp.rhs[master_rows].copy(),
            senses=lp.senses[master_rows].copy(),
            constr_names=tuple(lp.constr_names[int(i)] for i in master_rows),
            c_mov=lp.c[mov_cols].copy(),
            A_mov=A_mov,
            lb_mov=lp.lb[mov_cols].copy(),
            ub_mov=lp.ub[mov_cols].copy(),
            vtypes_mov=lp.vtypes[mov_cols].copy(),
            var_names_mov=tuple(lp.var_names[int(j)] for j in mov_cols),
        )

        # Extract each subproblem block in O(nnz_k).
        blocks: list[BlockData] = []
        for local_bid, orig_bid in enumerate(unique_block_ids):
            b_rows = block_rows_map[orig_bid]
            b_cols = np.flatnonzero(col_blocks == orig_bid)
            m_k = int(b_rows.size)
            n_k = int(b_cols.size)

            col_slice = A[:, b_cols]
            if col_slice.nnz > 0:
                nz_rows = col_slice.indices
                nz_vals = col_slice.data
                nz_cols = np.repeat(
                    np.arange(n_k, dtype=np.int32),
                    np.diff(col_slice.indptr),
                )
                nz_rblocks = row_blocks[nz_rows]
                is_master = nz_rblocks == 0
                is_block = nz_rblocks == orig_bid

                if not np.all(is_master | is_block):
                    raise ValueError(
                        f"Columns in block {orig_bid} have nonzeros outside "
                        "master and their own block constraints."
                    )

                A_master_k = sp.csc_matrix(
                    (
                        nz_vals[is_master].copy(),
                        (
                            row_local_idx[nz_rows[is_master]],
                            nz_cols[is_master],
                        ),
                    ),
                    shape=(m_master, n_k),
                    dtype=np.float64,
                )
                A_block_k = sp.csc_matrix(
                    (
                        nz_vals[is_block].copy(),
                        (
                            row_local_idx[nz_rows[is_block]],
                            nz_cols[is_block],
                        ),
                    ),
                    shape=(m_k, n_k),
                    dtype=np.float64,
                )
            else:
                A_master_k = sp.csc_matrix((m_master, n_k), dtype=np.float64)
                A_block_k = sp.csc_matrix((m_k, n_k), dtype=np.float64)

            blocks.append(
                BlockData(
                    block_id=local_bid,
                    c=lp.c[b_cols].copy(),
                    A_block=A_block_k,
                    A_master=A_master_k,
                    rhs=lp.rhs[b_rows].copy(),
                    senses=lp.senses[b_rows].copy(),
                    lb=lp.lb[b_cols].copy(),
                    ub=lp.ub[b_cols].copy(),
                    vtypes=lp.vtypes[b_cols].copy(),
                    var_names=tuple(lp.var_names[int(j)] for j in b_cols),
                    constr_names=tuple(lp.constr_names[int(i)] for i in b_rows),
                )
            )

        return cls(
            master=master,
            blocks=tuple(blocks),
            obj_offset=lp.obj_offset,
            name=lp.name,
        )

    @classmethod
    def from_block_slices(
        cls,
        lp: LinearProgram,
        row_slices: Sequence[tuple[int | None, int | None]],
        col_slices: Sequence[tuple[int, int]],
        master_size: int,
    ) -> DWProblem:
        """Decomposes a pre-permuted LinearProgram using (start, end) slices.

        Rows ``0..master_size-1`` form the master constraints. Each
        ``(row_start, row_end)`` and ``(col_start, col_end)`` pair specifies a
        subproblem block. A trailing ``(None, None)`` entry in ``row_slices``
        marks master-only variables.

        Args:
            lp: Pre-permuted LinearProgram.
            row_slices: Sequence of ``(start, end)`` row ranges per block,
                optionally ending with ``(None, None)`` for master-only vars.
            col_slices: Matching sequence of ``(start, end)`` column ranges.
            master_size: Number of leading rows belonging to the master.

        Returns:
            A decomposed ``DWProblem``.
        """
        if len(row_slices) != len(col_slices):
            raise ValueError(
                "row_slices and col_slices must have the same length."
            )

        row_blocks = np.zeros(lp.num_constrs, dtype=np.int32)
        col_blocks = np.zeros(lp.num_vars, dtype=np.int32)

        block_counter = 0
        for (r_start, r_end), (c_start, c_end) in zip(
            row_slices, col_slices, strict=True
        ):
            if r_start is None and r_end is None:
                col_blocks[c_start:c_end] = 0
            else:
                if r_start is None or r_end is None:
                    raise ValueError(
                        "row_slice bounds must both be int or both be None."
                    )
                if r_start < master_size:
                    raise ValueError(
                        f"Block row_start ({r_start}) overlaps master_size "
                        f"({master_size})."
                    )
                block_counter += 1
                row_blocks[r_start:r_end] = block_counter
                col_blocks[c_start:c_end] = block_counter

        return cls.from_linear_program(lp, row_blocks, col_blocks)

    def to_linear_program(self) -> LinearProgram:
        """Reconstructs the equivalent monolithic sparse LinearProgram.

        Useful for verifying Dantzig-Wolfe results against a monolithic solver
        without storing a permanent duplicate copy of the full matrix.

        Returns:
            Monolithic ``LinearProgram`` with variables ordered by blocks
            followed by master-only variables.
        """
        master_blocks = [b.A_master for b in self.blocks]
        if self.has_master_only_vars:
            master_blocks.append(self.master.A_mov)
        top_row = sp.hstack(master_blocks, format="csc")

        diag_blocks = sp.block_diag(
            [b.A_block for b in self.blocks], format="csc"
        )
        if self.has_master_only_vars:
            zero_mov = sp.csc_matrix(
                (diag_blocks.shape[0], self.master.num_mov), dtype=np.float64
            )
            bottom_rows = sp.hstack([diag_blocks, zero_mov], format="csc")
        else:
            bottom_rows = diag_blocks

        full_A = sp.vstack([top_row, bottom_rows], format="csc")

        c_parts = [b.c for b in self.blocks]
        lb_parts = [b.lb for b in self.blocks]
        ub_parts = [b.ub for b in self.blocks]
        vtype_parts = [b.vtypes for b in self.blocks]
        if self.has_master_only_vars:
            c_parts.append(self.master.c_mov)
            lb_parts.append(self.master.lb_mov)
            ub_parts.append(self.master.ub_mov)
            vtype_parts.append(self.master.vtypes_mov)

        rhs_parts = [self.master.rhs, *(b.rhs for b in self.blocks)]
        sense_parts = [self.master.senses, *(b.senses for b in self.blocks)]
        constr_names = list(self.master.constr_names)
        for block in self.blocks:
            constr_names.extend(block.constr_names)

        return LinearProgram(
            c=np.concatenate(c_parts),
            A=full_A,
            rhs=np.concatenate(rhs_parts),
            senses=np.concatenate(sense_parts),
            lb=np.concatenate(lb_parts),
            ub=np.concatenate(ub_parts),
            vtypes=np.concatenate(vtype_parts),
            var_names=self.var_names,
            constr_names=tuple(constr_names),
            obj_offset=self.obj_offset,
            name=self.name,
        )
