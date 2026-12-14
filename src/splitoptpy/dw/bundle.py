"""Proximal Bundle Dual QP master for Dantzig-Wolfe Decomposition.

Solves the dual of the Dantzig-Wolfe Restricted Master Problem with a quadratic
proximal stabilization term around the best dual center ``pi_hat`` (Kiwiel,
1990):

    min_{alpha, pi, z}  -sum_s alpha_s + c_pi^T pi + c_z^T z
                        + (u_k / 2) * ||pi - pi_hat||_2^2
    s.t.  alpha_s + (q_s^r)^T pi <= p_s^r       (extreme-point cuts)
          (q_s^r)^T pi           <= p_s^r       (extreme-ray cuts)
          MOV dual feasibility rows             (exact LP dual of MOVs)
          pi sign-restricted by master row senses

Maintaining this proximal dual QP alongside the primal RMP eliminates the need
for a separate Phase I (the quadratic penalty keeps the dual bounded even when
the primal RMP is initially infeasible) and dramatically dampens dual
oscillation on degenerate or ill-conditioned problems.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from splitoptpy.config import DWConfig
from splitoptpy.dw.record import ProposalPQ
from splitoptpy.optim import (
    SolverBackend,
    SolveStatus,
    create_solver_from_parts,
)
from splitoptpy.problem_class import DWProblem

# Finite box cap centered around ``center_pi`` so active-set QP solvers never
# report spurious unboundedness during linear crash steps on free duals.
_DUAL_BOX_HALFWIDTH: float = 1e6


@dataclass(slots=True)
class BundleMasterSolution:
    """Result of one proximal bundle dual QP solve.

    Attributes:
        status: Canonical termination status of the dual QP.
        alphas: Convexity dual vector ``alpha`` of length ``n_subproblems``.
        lambdas: Trial master dual vector ``pi`` of length ``master_size``.
        model_val: Exact cutting-plane model upper bound ``m_hat(pi)`` on the
            Lagrangian dual (without the quadratic proximal term).
        predicted_ascent: Predicted dual improvement ``m_hat(pi) - best_dual``
            (or ``np.inf`` before an initial finite dual bound is known).
        step_norm_sq: Squared Euclidean step size ``||pi - pi_hat||_2^2``.
        agg_grad_l1: L1 norm of the aggregate subgradient ``u_k * (pi - hat)``.
        agg_linerr: Aggregate linearization error ``v_k - u_k * ||d||_2^2``.
        hit_dual_cap: True if any trial dual hit the artificial box cap.
        runtime: Wall-clock time of the dual QP solve (seconds).
    """

    status: SolveStatus
    alphas: np.ndarray
    lambdas: np.ndarray
    model_val: float
    predicted_ascent: float
    step_norm_sq: float
    agg_grad_l1: float
    agg_linerr: float
    hit_dual_cap: bool
    runtime: float


class ProximalBundleMaster:
    """Kiwiel proximal bundle dual QP master with exact MOV dual embedding.

    Variables in the underlying minimization QP are ordered as:

    1. ``alpha[0 .. K-1]``: convexity duals (one per subproblem block).
    2. ``pi[0 .. m_0-1]``: master-constraint duals (quadratically regularized).
    3. ``z[0 .. n_box-1]``: auxiliary dual slacks ``>= 0`` for box-bounded MOVs
       with ``-inf < lb_k < ub_k < +inf``.

    Master-only variables (MOVs) are represented exactly in dual form at
    initialization time, so large pure-MOV subnetworks (such as power-grid
    DC-OPF constraints) require zero cutting-plane iterations to approximate.
    """

    def __init__(
        self,
        solver: SolverBackend,
        n_subproblems: int,
        master_size: int,
        obj_offset: float,
        mov_const_offset: float,
        base_pi_lin_min: np.ndarray,
        z_lin_min: np.ndarray,
        pi_sign_lb: np.ndarray,
        pi_sign_ub: np.ndarray,
        config: DWConfig,
    ) -> None:
        """Initializes the proximal bundle dual master wrapper."""
        self.solver = solver
        self.n_subproblems = int(n_subproblems)
        self.master_size = int(master_size)
        self.obj_offset = float(obj_offset)
        self.mov_const_offset = float(mov_const_offset)
        self._base_pi_lin_min = base_pi_lin_min.copy()
        self._z_lin_min = z_lin_min.copy()
        self._pi_sign_lb = pi_sign_lb.copy()
        self._pi_sign_ub = pi_sign_ub.copy()
        self.config = config

        self._num_z = int(z_lin_min.size)
        self._num_vars = self.n_subproblems + self.master_size + self._num_z
        self._pi_cols = np.arange(
            self.n_subproblems,
            self.n_subproblems + self.master_size,
            dtype=np.int32,
        )

        # Kiwiel bundle state.
        self.weight: float = float(config.bundle_init_weight)
        self.center_pi: np.ndarray = np.zeros(
            self.master_size, dtype=np.float64
        )
        self.best_dual: float = -np.inf
        self.prev_dual: float = -np.inf
        self.counter: int = 0
        self.var_est: float = np.inf
        self.nstalls: int = 0
        self.serious_steps: int = 0
        self.null_steps: int = 0
        self.runtimes: list[float] = []
        self.itercounts: list[int] = []

        self._apply_proximal_term()

    @classmethod
    def from_dw_problem(
        cls,
        dw_problem: DWProblem,
        config: DWConfig,
    ) -> ProximalBundleMaster:
        """Constructs the dual QP master with exact MOV dual constraints.

        Args:
            dw_problem: Decomposed optimization problem.
            config: ``DWConfig`` containing bundle and master solver settings.

        Returns:
            An initialized ``ProximalBundleMaster`` ready for cut additions.
        """
        m_data = dw_problem.master
        k_blocks = dw_problem.n_subproblems
        m0 = m_data.num_constrs

        # Natural LP dual sign restrictions for minimization master constraints:
        #   '<=' -> pi <= 0,  '>=' -> pi >= 0,  '=' -> pi free.
        pi_sign_lb = np.full(m0, -np.inf, dtype=np.float64)
        pi_sign_ub = np.full(m0, np.inf, dtype=np.float64)
        pi_sign_ub[m_data.senses == "L"] = 0.0
        pi_sign_lb[m_data.senses == "G"] = 0.0

        # Base linear objective for minimizing -L_model(pi) starts at -b.
        # Fixed / shifted MOV lower or upper bounds fold cleanly into this
        # linear vector and mov_const_offset via exact LP duality.
        base_pi_lin_min = -m_data.rhs.astype(np.float64).copy()
        mov_const_offset = 0.0

        # Inspect each MOV column to build exact dual feasibility constraints:
        #   Case 1 (lb == ub finite): eliminated directly into objective.
        #   Case 2 (-inf, +inf):      a_k^T pi == c_k
        #   Case 3 (lb finite, +inf): a_k^T pi <= c_k (+ lb_k*(c_k - a_k^T pi))
        #   Case 4 (-inf, ub finite): a_k^T pi >= c_k (+ ub_k*(c_k - a_k^T pi))
        #   Case 5 (lb < ub finite):  a_k^T pi - z_k <= c_k, z_k >= 0,
        #                             min-QP cost +(ub_k - lb_k) * z_k
        mov_row_pi_idx: list[np.ndarray] = []
        mov_row_pi_val: list[np.ndarray] = []
        mov_row_z_slot: list[int] = []  # -1 if no z variable in this row
        mov_row_lb: list[float] = []
        mov_row_ub: list[float] = []
        z_lin_costs: list[float] = []

        if m_data.has_mov:
            a_mov = m_data.A_mov.tocsc()
            indptr = a_mov.indptr
            indices = a_mov.indices
            data = a_mov.data

            for j in range(m_data.num_mov):
                start, end = int(indptr[j]), int(indptr[j + 1])
                col_rows = indices[start:end].astype(np.int32)
                col_vals = data[start:end].astype(np.float64)

                cj = float(m_data.c_mov[j])
                lo = float(m_data.lb_mov[j])
                hi = float(m_data.ub_mov[j])
                has_lo = bool(np.isfinite(lo))
                has_hi = bool(np.isfinite(hi))

                if has_lo and has_hi and abs(hi - lo) <= 1e-12:
                    # Case 1: fixed MOV y_j = lo.
                    mov_const_offset += lo * cj
                    if col_rows.size > 0:
                        base_pi_lin_min[col_rows] += lo * col_vals
                    continue

                if not has_lo and not has_hi:
                    # Case 2: free MOV -> exact equality a_j^T pi = c_j.
                    mov_row_pi_idx.append(col_rows)
                    mov_row_pi_val.append(col_vals)
                    mov_row_z_slot.append(-1)
                    mov_row_lb.append(cj)
                    mov_row_ub.append(cj)
                elif has_lo and not has_hi:
                    # Case 3: y_j >= lo -> a_j^T pi <= c_j.
                    if lo != 0.0:
                        mov_const_offset += lo * cj
                        if col_rows.size > 0:
                            base_pi_lin_min[col_rows] += lo * col_vals
                    mov_row_pi_idx.append(col_rows)
                    mov_row_pi_val.append(col_vals)
                    mov_row_z_slot.append(-1)
                    mov_row_lb.append(-np.inf)
                    mov_row_ub.append(cj)
                elif not has_lo and has_hi:
                    # Case 4: y_j <= hi -> a_j^T pi >= c_j.
                    if hi != 0.0:
                        mov_const_offset += hi * cj
                        if col_rows.size > 0:
                            base_pi_lin_min[col_rows] += hi * col_vals
                    mov_row_pi_idx.append(col_rows)
                    mov_row_pi_val.append(col_vals)
                    mov_row_z_slot.append(-1)
                    mov_row_lb.append(cj)
                    mov_row_ub.append(np.inf)
                else:
                    # Case 5: lo < hi finite -> shift y_j = lo + y_tilde_j.
                    if lo != 0.0:
                        mov_const_offset += lo * cj
                        if col_rows.size > 0:
                            base_pi_lin_min[col_rows] += lo * col_vals
                    z_slot = len(z_lin_costs)
                    z_lin_costs.append(hi - lo)
                    mov_row_pi_idx.append(col_rows)
                    mov_row_pi_val.append(col_vals)
                    mov_row_z_slot.append(z_slot)
                    mov_row_lb.append(-np.inf)
                    mov_row_ub.append(cj)

        z_lin_arr = np.asarray(z_lin_costs, dtype=np.float64)
        n_z = int(z_lin_arr.size)
        n_cols = k_blocks + m0 + n_z

        c_init = np.empty(n_cols, dtype=np.float64)
        c_init[:k_blocks] = -1.0
        c_init[k_blocks : k_blocks + m0] = base_pi_lin_min
        if n_z > 0:
            c_init[k_blocks + m0 :] = z_lin_arr

        # Initial variable bounds: alpha free, pi capped within +/- halfwidth
        # intersected with sign bounds, z >= 0.
        lb_init = np.empty(n_cols, dtype=np.float64)
        ub_init = np.empty(n_cols, dtype=np.float64)
        lb_init[:k_blocks] = -np.inf
        ub_init[:k_blocks] = np.inf
        lb_init[k_blocks : k_blocks + m0] = np.maximum(
            pi_sign_lb, -_DUAL_BOX_HALFWIDTH
        )
        ub_init[k_blocks : k_blocks + m0] = np.minimum(
            pi_sign_ub, _DUAL_BOX_HALFWIDTH
        )
        if n_z > 0:
            lb_init[k_blocks + m0 :] = 0.0
            ub_init[k_blocks + m0 :] = np.inf

        var_names = tuple(
            [f"alpha_{s}" for s in range(k_blocks)]
            + [f"pi_{i}" for i in range(m0)]
            + [f"z_mov_{k}" for k in range(n_z)]
        )

        # Build initial MOV dual constraint matrix in sparse CSC format.
        n_mov_rows = len(mov_row_lb)
        if n_mov_rows > 0:
            coo_rows: list[np.ndarray] = []
            coo_cols: list[np.ndarray] = []
            coo_vals: list[np.ndarray] = []
            senses = np.empty(n_mov_rows, dtype="<U1")
            rhs = np.empty(n_mov_rows, dtype=np.float64)

            for r_idx in range(n_mov_rows):
                p_idx = mov_row_pi_idx[r_idx]
                p_val = mov_row_pi_val[r_idx]
                z_slot = mov_row_z_slot[r_idx]
                r_lo = mov_row_lb[r_idx]
                r_hi = mov_row_ub[r_idx]

                if p_idx.size > 0:
                    coo_rows.append(np.full(p_idx.size, r_idx, dtype=np.int32))
                    coo_cols.append(k_blocks + p_idx)
                    coo_vals.append(p_val)
                if z_slot >= 0:
                    coo_rows.append(np.array([r_idx], dtype=np.int32))
                    coo_cols.append(
                        np.array([k_blocks + m0 + z_slot], dtype=np.int32)
                    )
                    coo_vals.append(np.array([-1.0], dtype=np.float64))

                if np.isfinite(r_lo) and np.isfinite(r_hi):
                    senses[r_idx] = "E"
                    rhs[r_idx] = r_hi
                elif np.isfinite(r_hi):
                    senses[r_idx] = "L"
                    rhs[r_idx] = r_hi
                else:
                    senses[r_idx] = "G"
                    rhs[r_idx] = r_lo

            if coo_rows:
                a_init = sp.coo_matrix(
                    (
                        np.concatenate(coo_vals),
                        (np.concatenate(coo_rows), np.concatenate(coo_cols)),
                    ),
                    shape=(n_mov_rows, n_cols),
                    dtype=np.float64,
                ).tocsc()
            else:
                a_init = sp.csc_matrix((n_mov_rows, n_cols), dtype=np.float64)
            constr_names = tuple(f"mov_dual_{r}" for r in range(n_mov_rows))
        else:
            a_init = sp.csc_matrix((0, n_cols), dtype=np.float64)
            rhs = np.empty(0, dtype=np.float64)
            senses = np.empty(0, dtype="<U1")
            constr_names = ()

        solver = create_solver_from_parts(
            c=c_init,
            A=a_init,
            rhs=rhs,
            senses=senses,
            lb=lb_init,
            ub=ub_init,
            vtypes=np.full(n_cols, "C", dtype="<U1"),
            var_names=var_names,
            constr_names=constr_names,
            config=config.master,
            relax=True,
            obj_offset=0.0,
            name="dw_bundle_dual",
        )

        return cls(
            solver=solver,
            n_subproblems=k_blocks,
            master_size=m0,
            obj_offset=dw_problem.obj_offset,
            mov_const_offset=mov_const_offset,
            base_pi_lin_min=base_pi_lin_min,
            z_lin_min=z_lin_arr,
            pi_sign_lb=pi_sign_lb,
            pi_sign_ub=pi_sign_ub,
            config=config,
        )

    def _apply_proximal_term(self) -> None:
        """Refreshes linear cost, diagonal Hessian, and dual box for QP."""
        c_full = np.empty(self._num_vars, dtype=np.float64)
        c_full[: self.n_subproblems] = -1.0
        c_full[self.n_subproblems : self.n_subproblems + self.master_size] = (
            self._base_pi_lin_min - self.weight * self.center_pi
        )
        if self._num_z > 0:
            c_full[self.n_subproblems + self.master_size :] = self._z_lin_min
        self.solver.set_objective(c_full)

        # Purely diagonal PSD Hessian: u_k on pi variables, 0 on alpha and z.
        diag = np.zeros(self._num_vars, dtype=np.float64)
        diag[self.n_subproblems : self.n_subproblems + self.master_size] = (
            self.weight
        )
        self.solver.set_hessian(sp.diags(diag, format="csc"))

        # Center the wide finite safeguard box on center_pi so large duals
        # never get artificially clipped while keeping QP crash well-posed.
        if self.master_size > 0:
            eff_lb = np.maximum(
                self._pi_sign_lb, self.center_pi - _DUAL_BOX_HALFWIDTH
            )
            eff_ub = np.minimum(
                self._pi_sign_ub, self.center_pi + _DUAL_BOX_HALFWIDTH
            )
            self.solver.set_var_bounds(self._pi_cols, eff_lb, eff_ub)

    def set_center(self, center_pi: np.ndarray) -> None:
        """Sets the proximal stability center (projected to LP dual signs)."""
        pi = np.asarray(center_pi, dtype=np.float64).reshape(-1)
        if pi.shape != (self.master_size,):
            raise ValueError(
                f"Expected center_pi of shape ({self.master_size},), "
                f"got {pi.shape}."
            )
        clipped = np.clip(pi, self._pi_sign_lb, self._pi_sign_ub)
        self.center_pi = clipped.copy()
        self._apply_proximal_term()

    def add_cuts(self, pqs: list[ProposalPQ]) -> int:
        """Adds dual cut rows corresponding to staged primal RMP columns.

        For each proposal ``pq`` with master column ``q`` and cost ``p``:
          - Extreme point: ``alpha_s + q^T pi <= p``
          - Extreme ray:   ``q^T pi <= p``

        Args:
            pqs: Staged ``ProposalPQ`` list (not mutated; caller manages
                clearing after adding to the primal RMP as well).

        Returns:
            Number of dual cut rows added.
        """
        added = 0
        k_blocks = self.n_subproblems
        m0 = self.master_size

        for pq in pqs:
            # ProposalPQ encodes master coupling rows in [0, m0) and (for
            # extreme points) the convexity row at m0 + block_id. Map them to
            # dual QP variable indices: alpha in [0, K), pi in [K, K + m0).
            is_master_row = pq.row_indices < m0
            master_rows = pq.row_indices[is_master_row]
            master_vals = pq.row_values[is_master_row]

            if not pq.is_ray:
                col_indices = np.empty(master_rows.size + 1, dtype=np.int32)
                col_values = np.empty(master_rows.size + 1, dtype=np.float64)
                col_indices[0] = pq.block_id
                col_values[0] = 1.0
                if master_rows.size > 0:
                    col_indices[1:] = k_blocks + master_rows
                    col_values[1:] = master_vals
            else:
                if master_rows.size == 0:
                    continue
                col_indices = (k_blocks + master_rows).astype(np.int32)
                col_values = master_vals

            self.solver.add_row(
                col_indices=col_indices,
                col_values=col_values,
                lb=-np.inf,
                ub=float(pq.obj_coeff),
                name=f"cut_{pq.block_id}_{pq.dw_iter}",
            )
            added += 1

        return added

    def solve(self) -> BundleMasterSolution:
        """Solves the proximal bundle dual QP and extracts trial duals."""
        sol = self.solver.optimize()
        if self.solver.config.record:
            self.runtimes.append(sol.runtime)
            self.itercounts.append(sol.itercount)

        if sol.status == SolveStatus.INFEASIBLE:
            raise ValueError(
                "Proximal bundle dual QP is infeasible; the original problem "
                "is unbounded."
            )

        if sol.status != SolveStatus.OPTIMAL or sol.x is None:
            return BundleMasterSolution(
                status=sol.status,
                alphas=np.zeros(self.n_subproblems, dtype=np.float64),
                lambdas=self.center_pi.copy(),
                model_val=np.inf,
                predicted_ascent=np.inf,
                step_norm_sq=0.0,
                agg_grad_l1=0.0,
                agg_linerr=0.0,
                hit_dual_cap=False,
                runtime=sol.runtime,
            )

        k_blocks = self.n_subproblems
        m0 = self.master_size

        alphas = sol.x[:k_blocks].copy()
        lambdas = sol.x[k_blocks : k_blocks + m0].copy()
        # Clamp tiny floating-point noise to exact sign feasibility.
        lambdas = np.clip(lambdas, self._pi_sign_lb, self._pi_sign_ub)
        z_vals = (
            sol.x[k_blocks + m0 :]
            if self._num_z > 0
            else np.empty(0, dtype=np.float64)
        )

        # Exact cutting-plane model value m_hat(pi) without proximal penalty:
        #   m_hat = c_0 + mov_const + sum(alpha) - base_pi_lin_min^T pi - c_z z
        model_val = (
            self.obj_offset
            + self.mov_const_offset
            + float(np.sum(alphas))
            - float(self._base_pi_lin_min @ lambdas)
            - (float(self._z_lin_min @ z_vals) if self._num_z > 0 else 0.0)
        )

        step = lambdas - self.center_pi
        step_norm_sq = float(step @ step)
        agg_grad_l1 = float(np.sum(np.abs(self.weight * step)))

        if np.isfinite(self.best_dual):
            pred_ascent = max(0.0, model_val - self.best_dual)
            agg_linerr = max(0.0, pred_ascent - self.weight * step_norm_sq)
        else:
            pred_ascent = np.inf
            agg_linerr = 0.0

        # Detect whether any trial dual touched the artificial +/- halfwidth cap
        # (ignoring natural 0 sign bounds).
        hit_cap = False
        if m0 > 0:
            cap_lo = self.center_pi - _DUAL_BOX_HALFWIDTH
            cap_hi = self.center_pi + _DUAL_BOX_HALFWIDTH
            hit_lo = (cap_lo > self._pi_sign_lb + 1.0) & (
                lambdas - cap_lo <= 1.0
            )
            hit_hi = (cap_hi < self._pi_sign_ub - 1.0) & (
                cap_hi - lambdas <= 1.0
            )
            hit_cap = bool(np.any(hit_lo | hit_hi))

        return BundleMasterSolution(
            status=SolveStatus.OPTIMAL,
            alphas=alphas,
            lambdas=lambdas,
            model_val=model_val,
            predicted_ascent=pred_ascent,
            step_norm_sq=step_norm_sq,
            agg_grad_l1=agg_grad_l1,
            agg_linerr=agg_linerr,
            hit_dual_cap=hit_cap,
            runtime=sol.runtime,
        )

    def update_model(
        self,
        bundle_sol: BundleMasterSolution,
        dual_cert: float | None,
        lin_err: float,
        primal_feasible: bool,
    ) -> bool:
        """Performs Kiwiel serious/null step test and adapts proximal weight.

        Args:
            bundle_sol: Latest dual QP solution ``(pi_k, m_hat(pi_k), ...)``.
            dual_cert: Certified Lagrangian lower bound ``L_cert(pi_k)`` at the
                trial dual, or ``None`` if a subproblem was unbounded.
            lin_err: Non-negative linearization error at ``center_pi``.
            primal_feasible: True when the primal RMP is currently feasible.

        Returns:
            True if a serious step was accepted, False for a null step.
        """
        cfg = self.config
        u_cur = self.weight
        u_cand = u_cur

        # Serious step test: L_cert(pi_k) >= best_dual + m_L * v_k.
        is_serious = False
        if dual_cert is not None and np.isfinite(dual_cert):
            is_serious = (
                not np.isfinite(self.best_dual)
                or (
                    bundle_sol.predicted_ascent > 0.0
                    and dual_cert
                    >= self.best_dual
                    + cfg.bundle_serious_tol * bundle_sol.predicted_ascent
                )
                or (
                    bundle_sol.predicted_ascent == 0.0
                    and dual_cert > self.best_dual + 1e-10
                )
            )

        if is_serious:
            assert dual_cert is not None
            self.serious_steps += 1
            prev_best = self.best_dual

            if (
                np.isfinite(prev_best)
                and np.isfinite(bundle_sol.predicted_ascent)
                and bundle_sol.predicted_ascent > 1e-12
            ):
                actual_ascent = dual_cert - prev_best
                if (
                    actual_ascent
                    >= cfg.bundle_reduce_tol * bundle_sol.predicted_ascent
                    and self.counter > 0
                ):
                    # Quadratic interpolation weight update: shrink u_k when
                    # actual ascent matches or exceeds model prediction.
                    u_cand = (
                        2.0
                        * u_cur
                        * (1.0 - actual_ascent / bundle_sol.predicted_ascent)
                    )
                elif self.counter > 3:
                    u_cand = 0.5 * u_cur
                self.var_est = max(
                    self.var_est if np.isfinite(self.var_est) else 0.0,
                    2.0 * bundle_sol.predicted_ascent,
                )

            new_u = float(
                np.clip(
                    max(u_cand, 0.1 * u_cur),
                    cfg.bundle_min_weight,
                    cfg.bundle_max_weight,
                )
            )
            if abs(u_cur - new_u) > 1e-8:
                self.counter = 1
            else:
                self.counter = max(self.counter + 1, 1)

            self.best_dual = dual_cert
            self.center_pi = bundle_sol.lambdas.copy()
            self.nstalls = 0
        else:
            self.null_steps += 1
            if (
                dual_cert is not None
                and np.isfinite(dual_cert)
                and dual_cert > self.best_dual + 1e-10
            ):
                self.best_dual = dual_cert

            self.var_est = min(
                self.var_est,
                bundle_sol.agg_grad_l1 + bundle_sol.agg_linerr,
            )

            # Increase proximal penalty if linearization error is large after
            # consecutive null steps, pulling iterates closer to center_pi.
            if (
                dual_cert is not None
                and np.isfinite(dual_cert)
                and np.isfinite(self.best_dual)
                and np.isfinite(bundle_sol.predicted_ascent)
                and bundle_sol.predicted_ascent > 1e-12
                and lin_err
                > max(self.var_est, 10.0 * bundle_sol.predicted_ascent)
                and self.counter < -3
            ):
                actual_ascent = dual_cert - self.best_dual
                u_cand = (
                    2.0
                    * u_cur
                    * (1.0 - actual_ascent / bundle_sol.predicted_ascent)
                )

            new_u = min(u_cand, 10.0 * u_cur, cfg.bundle_max_weight)

            # Stall protection: if dual objective stopped moving (or primal RMP
            # is still infeasible with tiny predicted ascent), relax u_k so the
            # dual can step further away from center_pi.
            if (
                dual_cert is not None
                and np.isfinite(dual_cert)
                and np.isfinite(self.prev_dual)
                and abs(dual_cert - self.prev_dual) < 1e-6
            ):
                self.nstalls += 1
            else:
                self.nstalls = 0

            if self.nstalls > 3:
                new_u = max(cfg.bundle_min_weight, 0.1 * u_cur)
            elif (
                not primal_feasible
                and bundle_sol.predicted_ascent <= cfg.bundle_min_increase
            ) or self.nstalls > 0:
                new_u = max(cfg.bundle_min_weight, 0.5 * u_cur)

            new_u = float(
                np.clip(new_u, cfg.bundle_min_weight, cfg.bundle_max_weight)
            )
            if abs(u_cur - new_u) > 1e-8:
                self.counter = -1
            else:
                self.counter = min(self.counter - 1, -1)

        if dual_cert is not None and np.isfinite(dual_cert):
            self.prev_dual = dual_cert

        self.weight = new_u
        self._apply_proximal_term()
        return is_serious

    def close(self) -> None:
        """Releases native dual QP solver resources."""
        self.solver.close()
