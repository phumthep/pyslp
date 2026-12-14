"""Proposal tracking and sparse column staging for Dantzig-Wolfe."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from splitoptpy.optim import Proposal


@dataclass(slots=True)
class ProposalPQ:
    """Sparse master-problem column derived from a subproblem proposal.

    Attributes:
        obj_coeff: Scalar master objective coefficient ``c_j^T x``.
        row_indices: 1D int32 array of nonzero row indices in the RMP
            (master coupling rows plus optional convexity row).
        row_values: 1D float64 array of matching nonzero coefficients.
        dw_iter: Dantzig-Wolfe iteration when the proposal was generated.
        block_id: Zero-based subproblem block index.
        is_ray: True when derived from an unbounded subproblem ray.
    """

    obj_coeff: float
    row_indices: np.ndarray
    row_values: np.ndarray
    dw_iter: int
    block_id: int
    is_ray: bool


class DWRecord:
    """Tracks unique subproblem proposals and Dantzig-Wolfe convergence history.

    Uses O(1) dictionary storage for proposal lookup and rounded-vector hashing
    for O(1) deduplication, without duplicating problem constraint matrices.
    """

    def __init__(
        self,
        n_subproblems: int,
        master_size: int,
        verbose: bool = False,
        dedup_decimals: int = 8,
        zero_tol: float = 1e-12,
    ) -> None:
        """Initializes an empty DWRecord for a decomposed problem.

        Args:
            n_subproblems: Number of subproblem blocks.
            master_size: Number of master coupling constraints.
            verbose: Whether to print log messages when columns are staged.
            dedup_decimals: Decimal places used when hashing proposals for
                O(1) duplicate detection.
            zero_tol: Entries with ``|val| <= zero_tol`` are omitted from
                sparse master columns.
        """
        self.n_subproblems = int(n_subproblems)
        self.master_size = int(master_size)
        self.verbose = bool(verbose)
        self._dedup_decimals = int(dedup_decimals)
        self._zero_tol = float(zero_tol)

        self.proposals: dict[tuple[int, int], Proposal] = {}
        self.pending_pqs: list[ProposalPQ] = []
        self.primal_objvals: list[float] = []
        self.dual_bounds: list[float] = []

        self._seen_keys: list[set[tuple[bool, bytes]]] = [
            set() for _ in range(self.n_subproblems)
        ]

    def _proposal_key(self, proposal: Proposal) -> tuple[bool, bytes]:
        """Builds a hashable O(1) deduplication key for a proposal vector."""
        rounded = np.round(proposal.x, decimals=self._dedup_decimals)
        # Normalize -0.0 to +0.0 so byte representations match.
        rounded[rounded == 0.0] = 0.0
        return (proposal.is_ray, rounded.tobytes())

    def _build_sparse_pq(
        self,
        proposal: Proposal,
        obj_coeff: float,
        q_master: np.ndarray,
    ) -> ProposalPQ:
        """Converts a proposal and master projection into a sparse column."""
        q_arr = np.asarray(q_master, dtype=np.float64).reshape(-1)
        nz_idx = np.flatnonzero(np.abs(q_arr) > self._zero_tol).astype(np.int32)
        nz_vals = q_arr[nz_idx]

        if not proposal.is_ray:
            convex_row = np.array(
                [self.master_size + proposal.block_id], dtype=np.int32
            )
            convex_val = np.array([1.0], dtype=np.float64)
            row_indices = np.concatenate((nz_idx, convex_row))
            row_values = np.concatenate((nz_vals, convex_val))
        else:
            row_indices = nz_idx
            row_values = nz_vals

        return ProposalPQ(
            obj_coeff=float(obj_coeff),
            row_indices=row_indices,
            row_values=row_values,
            dw_iter=proposal.dw_iter,
            block_id=proposal.block_id,
            is_ray=proposal.is_ray,
        )

    def add_proposal(
        self,
        proposal: Proposal,
        obj_coeff: float,
        q_master: np.ndarray,
        force: bool = False,
    ) -> bool:
        """Records a proposal and stages its sparse master column if unique.

        Args:
            proposal: Subproblem extreme point or ray.
            obj_coeff: Scalar ``c_j^T x`` objective coefficient.
            q_master: 1D array ``A_j x`` of length ``master_size``.
            force: If True, skip duplicate checking (e.g., initial iteration).

        Returns:
            True if the proposal was added, False if it was a duplicate.
        """
        key = self._proposal_key(proposal)
        seen = self._seen_keys[proposal.block_id]
        if not force and key in seen:
            return False

        seen.add(key)
        self.proposals[(proposal.block_id, proposal.dw_iter)] = proposal
        pq = self._build_sparse_pq(proposal, obj_coeff, q_master)
        self.pending_pqs.append(pq)
        if self.verbose:
            kind = "ray" if proposal.is_ray else "point"
            print(
                f"DW Solve: Staged {kind} "
                f"B({proposal.block_id}, {proposal.dw_iter})"
            )
        return True

    def add_seeded_proposal(
        self,
        proposal: Proposal,
        pq: ProposalPQ,
    ) -> bool:
        """Stages a pre-projected proposal and sparse column without recompute.

        Used by Branch-and-Price child nodes to inject valid columns from a
        shared global pool directly into the node's RMP.

        Args:
            proposal: Pre-existing subproblem extreme point or ray whose
                ``dw_iter`` tag is unique within this ``DWRecord``.
            pq: Matching sparse ``ProposalPQ`` with identical ``block_id``,
                ``dw_iter``, and ``is_ray``.

        Returns:
            True if added, False if an identical proposal was already staged.
        """
        key = self._proposal_key(proposal)
        seen = self._seen_keys[proposal.block_id]
        if key in seen:
            return False
        seen.add(key)
        self.proposals[(proposal.block_id, proposal.dw_iter)] = proposal
        self.pending_pqs.append(pq)
        return True

    def get_proposal(self, block_id: int, dw_iter: int) -> Proposal:
        """Retrieves a stored proposal in O(1) time.

        Args:
            block_id: Zero-based subproblem block index.
            dw_iter: Iteration at which the proposal was generated.

        Returns:
            The stored ``Proposal``.
        """
        return self.proposals[(block_id, dw_iter)]

    def add_primal_objval(self, objval: float) -> None:
        """Appends a Phase II RMP objective value."""
        self.primal_objvals.append(float(objval))

    def add_dual_bound(self, dual_bound: float) -> None:
        """Appends a Phase II Lagrangian dual lower bound."""
        self.dual_bounds.append(float(dual_bound))
