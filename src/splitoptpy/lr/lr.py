"""Lagrangian Relaxation with subgradient ascent for block-diagonal problems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from splitoptpy.config import LRConfig
from splitoptpy.dw.subproblems import Subproblems
from splitoptpy.optim import SolveStatus
from splitoptpy.problem_class import DWProblem, MasterData


@dataclass(slots=True)
class LRResult:
    """Summary returned by ``LagrangianRelaxation.solve()``.

    Attributes:
        status: Final optimization status.
        dual_bound: Best Lagrangian lower bound achieved across iterations.
        upper_bound: Best known primal upper bound (user-provided or discovered
            from a feasible iterate), or ``None`` if unavailable.
        gap: Relative gap (%) between ``upper_bound`` and ``dual_bound``, or
            ``None`` if ``upper_bound`` is unavailable.
        iterations: Number of dual iterations executed.
        multipliers: Dual multiplier vector ``mu`` achieving ``dual_bound``.
        x_best_dual: Subproblem + MOV primal solution at ``multipliers``.
        x_ergodic: Running ergodic average of bounded primal iterates (converges
            to a primal-optimal feasible solution on LPs).
        x_feasible: Best primal-feasible solution discovered during iterations,
            or ``None`` if no iterate satisfied all master constraints.
        var_names: Original variable names aligned with ``x_*`` vectors.
        dual_bounds: Per-iteration Lagrangian dual values ``L(mu_k)``.
        best_dual_bounds: Per-iteration monotone best lower bound trajectory.
        subgradient_norms: Per-iteration Euclidean subgradient norms.
        subproblem_runtime: Cumulative solver time across subproblems (seconds).
    """

    status: SolveStatus
    dual_bound: float
    upper_bound: float | None
    gap: float | None
    iterations: int
    multipliers: np.ndarray
    x_best_dual: np.ndarray
    x_ergodic: np.ndarray
    x_feasible: np.ndarray | None
    var_names: tuple[str, ...]
    dual_bounds: list[float]
    best_dual_bounds: list[float]
    subgradient_norms: list[float]
    subproblem_runtime: float

    def to_dataframe(
        self,
        which: Literal["ergodic", "best_dual", "feasible"] = "ergodic",
    ) -> pd.DataFrame:
        """Returns a selected primal vector as a Pandas DataFrame.

        Args:
            which: One of ``"ergodic"``, ``"best_dual"``, or ``"feasible"``.

        Returns:
            DataFrame indexed by variable name with a ``value`` column.

        Raises:
            ValueError: If ``which`` is invalid or ``"feasible"`` was requested
                when no feasible iterate was found.
        """
        if which == "ergodic":
            vec = self.x_ergodic
        elif which == "best_dual":
            vec = self.x_best_dual
        elif which == "feasible":
            if self.x_feasible is None:
                raise ValueError(
                    "No primal-feasible iterate was discovered during LR."
                )
            vec = self.x_feasible
        else:
            raise ValueError(
                f"Unsupported selection {which!r}. "
                "Expected 'ergodic', 'best_dual', or 'feasible'."
            )
        df = pd.DataFrame({"value": vec}, index=pd.Index(self.var_names))
        df.index.name = "name"
        return df


def _project_multipliers(mu: np.ndarray, senses: np.ndarray) -> np.ndarray:
    """Projects multipliers onto the dual-feasible orthant for each sense.

    In the Lagrangian ``c^T x + mu^T (A x - b)``:
        * ``'L'`` (A x <= b): ``mu >= 0``
        * ``'G'`` (A x >= b): ``mu <= 0``
        * ``'E'`` (A x == b): ``mu`` unconstrained

    Args:
        mu: Candidate multiplier vector.
        senses: Canonical sense array ('L', 'G', 'E').

    Returns:
        Projected multiplier array.
    """
    projected = mu.copy()
    is_le = senses == "L"
    is_ge = senses == "G"
    projected[is_le] = np.maximum(0.0, projected[is_le])
    projected[is_ge] = np.minimum(0.0, projected[is_ge])
    return projected


def _is_master_feasible(
    violation: np.ndarray,
    senses: np.ndarray,
    tol: float = 1e-6,
) -> bool:
    """Checks whether ``violation = A x - b`` satisfies all master senses."""
    is_le = senses == "L"
    is_ge = senses == "G"
    is_eq = senses == "E"
    ok_le = bool(np.all(violation[is_le] <= tol)) if np.any(is_le) else True
    ok_ge = bool(np.all(violation[is_ge] >= -tol)) if np.any(is_ge) else True
    ok_eq = (
        bool(np.all(np.abs(violation[is_eq]) <= tol)) if np.any(is_eq) else True
    )
    return ok_le and ok_ge and ok_eq


class LagrangianRelaxation:
    """Lagrangian Relaxation solver using projected subgradient ascent.

    Dualizes the master coupling constraints of a ``DWProblem`` with
    multipliers ``mu``:

        L(mu) = -mu^T b + c_0
                + min_{y in Y} (c_mov + A_mov^T mu)^T y
                + sum_j min_{x_j in X_j} (c_j + A_j^T mu)^T x_j

    and maximizes the concave dual function ``L(mu)`` subject to sign
    constraints ``mu_L >= 0``, ``mu_G <= 0``, and ``mu_E`` free.
    """

    def __init__(self, config: LRConfig | None = None) -> None:
        """Initializes the Lagrangian Relaxation solver.

        Args:
            config: Algorithm and solver configuration. Defaults to
                ``LRConfig()`` (HiGHS backend, Polyak step rule).
        """
        self.config: LRConfig = config if config is not None else LRConfig()
        self.subproblems: Subproblems | None = None

        self._dw_problem: DWProblem | None = None
        self._master: MasterData | None = None
        self._a_mov_t = None
        self._block_var_offsets: list[tuple[int, int]] = []
        self._var_names: tuple[str, ...] = ()
        self._init_mu: np.ndarray | None = None

    def fit(
        self,
        dw_problem: DWProblem,
        init_multipliers: np.ndarray | None = None,
    ) -> LagrangianRelaxation:
        """Builds subproblem solvers for Lagrangian Relaxation.

        Args:
            dw_problem: Sparse decomposed optimization problem.
            init_multipliers: Optional initial multiplier vector of length
                ``dw_problem.master_size``. Defaults to zeros.

        Returns:
            ``self`` for method chaining.
        """
        self.close()
        self._dw_problem = dw_problem
        self._master = dw_problem.master
        self._var_names = dw_problem.var_names
        self._a_mov_t = (
            dw_problem.master.A_mov.T.tocsr()
            if dw_problem.has_master_only_vars
            else None
        )

        offsets: list[tuple[int, int]] = []
        cursor = 0
        for block in dw_problem.blocks:
            offsets.append((cursor, cursor + block.num_vars))
            cursor += block.num_vars
        self._block_var_offsets = offsets

        m0 = dw_problem.master_size
        if init_multipliers is None:
            self._init_mu = np.zeros(m0, dtype=np.float64)
        else:
            arr = np.asarray(init_multipliers, dtype=np.float64).reshape(-1)
            if arr.shape != (m0,):
                raise ValueError(
                    f"init_multipliers length {len(arr)} != master_size {m0}."
                )
            self._init_mu = _project_multipliers(arr, dw_problem.master.senses)

        self.subproblems = Subproblems.from_dw_problem(
            dw_problem,
            config=self.config.subproblem,
            relax=self.config.relax_subproblems,
            parallel=self.config.parallel_subproblems,
            max_workers=self.config.max_workers,
        )
        return self

    def _require_fitted(self) -> tuple[DWProblem, MasterData, Subproblems]:
        if (
            self._dw_problem is None
            or self._master is None
            or self.subproblems is None
        ):
            raise RuntimeError("Call fit(dw_problem) before solve().")
        return self._dw_problem, self._master, self.subproblems

    def _solve_mov_subproblem(
        self, mu: np.ndarray
    ) -> (
        tuple[np.ndarray, float, float, np.ndarray]
        | tuple[None, None, float, np.ndarray]
    ):
        """Solves the closed-form box-constrained master-only subproblem.

        Minimizes ``(c_mov + A_mov^T mu)^T y`` over ``lb_mov <= y <= ub_mov``.

        Returns:
            When bounded: ``(y, reduced_obj, orig_obj, a_mov @ y)``.
            When unbounded: ``(None, None, ray_rc, ray_master_col)`` where
            ``ray_rc < 0`` and ``ray_master_col = A_mov @ ray``.
        """
        assert self._master is not None
        master = self._master
        n_mov = master.num_mov
        if n_mov == 0:
            return (
                np.empty(0, dtype=np.float64),
                0.0,
                0.0,
                np.zeros(master.num_constrs, dtype=np.float64),
            )

        assert self._a_mov_t is not None
        eff_c = master.c_mov + np.asarray(self._a_mov_t @ mu, dtype=np.float64)
        y = np.empty(n_mov, dtype=np.float64)

        for j in range(n_mov):
            cj = float(eff_c[j])
            lo = float(master.lb_mov[j])
            hi = float(master.ub_mov[j])
            if cj < -1e-12:
                if not np.isfinite(hi):
                    ray = np.zeros(n_mov, dtype=np.float64)
                    ray[j] = 1.0
                    ray_col = np.asarray(master.A_mov @ ray, dtype=np.float64)
                    return None, None, cj, ray_col
                y[j] = hi
            elif cj > 1e-12:
                if not np.isfinite(lo):
                    ray = np.zeros(n_mov, dtype=np.float64)
                    ray[j] = -1.0
                    ray_col = np.asarray(master.A_mov @ ray, dtype=np.float64)
                    return None, None, -cj, ray_col
                y[j] = lo
            else:
                if np.isfinite(lo):
                    y[j] = lo
                elif np.isfinite(hi):
                    y[j] = hi
                else:
                    y[j] = 0.0

        reduced_obj = float(eff_c @ y)
        orig_obj = float(master.c_mov @ y)
        q_mov = np.asarray(master.A_mov @ y, dtype=np.float64)
        return y, reduced_obj, orig_obj, q_mov

    def _compute_step_size(
        self,
        iteration: int,
        dual_val: float,
        best_dual: float,
        best_ub: float | None,
        polyak_scale: float,
        dir_norm_sq: float,
    ) -> float:
        """Computes the dual ascent step size for the configured step rule."""
        cfg = self.config
        if cfg.step_rule == "polyak":
            if best_ub is not None and np.isfinite(best_ub):
                target = best_ub
            else:
                # Adaptive target strictly above the best dual value when no
                # primal upper bound is known yet.
                margin = max(0.05 * abs(best_dual), 1.0) * min(
                    1.0, polyak_scale
                )
                target = best_dual + margin
            gap_est = max(target - dual_val, 1e-9)
            return polyak_scale * gap_est / dir_norm_sq

        denom = cfg.step_decay_offset + cfg.step_decay_rate * iteration
        if cfg.step_rule == "diminishing":
            return cfg.step_scale / denom

        # Normalized diminishing step: a / ((b + c*k) * ||d||)
        return cfg.step_scale / (denom * float(np.sqrt(dir_norm_sq)))

    def solve(self) -> LRResult:
        """Runs projected subgradient ascent to maximize the Lagrangian dual.

        Returns:
            ``LRResult`` containing the best dual bound, multipliers, primal
            solutions, and convergence trajectories.

        Raises:
            ValueError: If any subproblem is infeasible or if an unbounded
                Lagrangian direction cannot be repaired by adjusting ``mu``.
        """
        dw_problem, master, subproblems = self._require_fitted()
        cfg = self.config
        assert self._init_mu is not None

        mu = self._init_mu.copy()
        senses = master.senses
        rhs = master.rhs
        total_block_vars = (
            self._block_var_offsets[-1][1] if self._block_var_offsets else 0
        )
        total_vars = total_block_vars + master.num_mov

        best_dual = -np.inf
        best_mu = mu.copy()
        best_dual_x = np.zeros(total_vars, dtype=np.float64)

        best_ub: float | None = (
            float(cfg.upper_bound) if cfg.upper_bound is not None else None
        )
        best_feasible_x: np.ndarray | None = None

        ergodic_sum = np.zeros(total_vars, dtype=np.float64)
        ergodic_count = 0

        dual_history: list[float] = []
        best_dual_history: list[float] = []
        grad_norm_history: list[float] = []

        polyak_scale = cfg.step_scale
        no_improve_count = 0
        prev_dir: np.ndarray | None = None
        final_iter = 0
        final_status = SolveStatus.OPTIMAL

        for lr_iter in range(1, cfg.max_iter + 1):
            final_iter = lr_iter

            # Step 1: Solve master-only variable subproblem (closed form).
            y_mov, mov_red_obj, mov_orig_or_rc, q_mov = (
                self._solve_mov_subproblem(mu)
            )
            if y_mov is None:
                # Repair dual infeasibility along the unbounded MOV ray.
                ray_norm_sq = float(q_mov @ q_mov)
                if ray_norm_sq <= 1e-18:
                    raise ValueError(
                        "Original problem is unbounded (unbounded master-only "
                        "variable with zero master constraint column)."
                    )
                step = (-mov_orig_or_rc + 1e-4) / ray_norm_sq
                mu = _project_multipliers(mu + step * q_mov, senses)
                prev_dir = None
                continue

            # Step 2: Solve all block subproblems with c_j + A_j^T mu.
            # Subproblem.update_objective(phase=2, lambs) computes c - A^T lam,
            # so passing lambs = -mu yields c + A^T mu.
            solutions = subproblems.update_and_solve(2, -mu)

            # Check for infeasibility or unbounded subproblem rays.
            repaired_ray = False
            ray_direction = np.zeros(master.num_constrs, dtype=np.float64)
            ray_violation = 0.0

            x_iter = np.zeros(total_vars, dtype=np.float64)
            q_total = q_mov.copy()
            dual_val = (
                -float(mu @ rhs) + dw_problem.obj_offset + float(mov_red_obj)
            )
            primal_orig_obj = dw_problem.obj_offset + float(mov_orig_or_rc)

            for subp, sol in zip(subproblems.items, solutions, strict=True):
                if sol.status == SolveStatus.INFEASIBLE:
                    raise ValueError(
                        f"Subproblem {subp.block_id} is infeasible; original "
                        "problem is infeasible."
                    )
                if sol.status == SolveStatus.TIME_LIMIT:
                    final_status = SolveStatus.TIME_LIMIT
                    break
                assert sol.x is not None

                obj_orig_j, q_j = subp.project_to_master(sol.x)
                if sol.is_ray:
                    ray_rc = obj_orig_j + float(mu @ q_j)
                    if ray_rc < -1e-12:
                        ray_direction += q_j
                        ray_violation += -ray_rc
                        repaired_ray = True
                    continue

                assert sol.objval is not None
                start, end = self._block_var_offsets[subp.block_id]
                x_iter[start:end] = sol.x
                q_total += q_j
                dual_val += sol.objval
                primal_orig_obj += obj_orig_j

            if final_status == SolveStatus.TIME_LIMIT:
                break

            if repaired_ray:
                ray_norm_sq = float(ray_direction @ ray_direction)
                if ray_norm_sq <= 1e-18:
                    raise ValueError(
                        "Subproblem is unbounded with zero coupling column; "
                        "original problem is unbounded."
                    )
                step = (ray_violation + 1e-4) / ray_norm_sq
                mu = _project_multipliers(mu + step * ray_direction, senses)
                prev_dir = None
                continue

            if master.num_mov > 0:
                x_iter[total_block_vars:] = y_mov

            # Subgradient g = A x - b.
            subgrad = q_total - rhs
            grad_norm = float(np.linalg.norm(subgrad))

            ergodic_sum += x_iter
            ergodic_count += 1

            # Check if this iterate happens to be primal-feasible.
            if _is_master_feasible(subgrad, senses) and (
                best_ub is None or primal_orig_obj < best_ub
            ):
                best_ub = primal_orig_obj
                best_feasible_x = x_iter.copy()

            # Update best Lagrangian lower bound.
            if dual_val > best_dual + 1e-10:
                best_dual = dual_val
                best_mu = mu.copy()
                best_dual_x = x_iter.copy()
                no_improve_count = 0
            else:
                no_improve_count += 1
                if (
                    cfg.step_rule == "polyak"
                    and no_improve_count >= cfg.halve_patience
                ):
                    polyak_scale *= 0.5
                    no_improve_count = 0

            dual_history.append(dual_val)
            best_dual_history.append(best_dual)
            grad_norm_history.append(grad_norm)

            if cfg.verbose:
                ub_str = f"{best_ub:.6f}" if best_ub is not None else "n/a"
                print(
                    f"LR Iter {lr_iter:4d}: L(mu)={dual_val:.6f}, "
                    f"BestLB={best_dual:.6f}, UB={ub_str}, "
                    f"||g||={grad_norm:.4e}"
                )

            # Check stopping criteria.
            if grad_norm <= cfg.grad_tol:
                break

            if best_ub is not None and np.isfinite(best_ub):
                denom = max(abs(best_ub), abs(best_dual), 1e-10)
                rel_gap = max(0.0, best_ub - best_dual) / denom * 100.0
                if rel_gap <= cfg.gap_tol:
                    break

            if cfg.step_rule == "polyak" and polyak_scale < cfg.min_step_scale:
                break

            # Compute ascent direction (standard or CFM deflected subgradient).
            if cfg.deflection and prev_dir is not None:
                prev_norm_sq = float(prev_dir @ prev_dir)
                dot_val = float(subgrad @ prev_dir)
                if prev_norm_sq > 1e-18 and dot_val < 0.0:
                    beta = -1.5 * dot_val / prev_norm_sq
                    direction = subgrad + beta * prev_dir
                else:
                    direction = subgrad
            else:
                direction = subgrad

            dir_norm_sq = float(direction @ direction)
            if dir_norm_sq <= 1e-18:
                break

            step = self._compute_step_size(
                iteration=lr_iter,
                dual_val=dual_val,
                best_dual=best_dual,
                best_ub=best_ub,
                polyak_scale=polyak_scale,
                dir_norm_sq=dir_norm_sq,
            )
            mu = _project_multipliers(mu + step * direction, senses)
            prev_dir = direction

        if ergodic_count == 0:
            raise ValueError(
                "Lagrangian Relaxation could not find a bounded dual point "
                f"within {cfg.max_iter} iterations."
            )

        x_ergodic = ergodic_sum / float(ergodic_count)

        # Also check whether the ergodic average is primal-feasible.
        ergodic_violation = self._compute_master_violation(x_ergodic)
        if _is_master_feasible(ergodic_violation, senses):
            ergodic_obj = self._compute_original_obj(x_ergodic)
            if best_ub is None or ergodic_obj < best_ub:
                best_ub = ergodic_obj
                best_feasible_x = x_ergodic.copy()

        gap: float | None = None
        if best_ub is not None and np.isfinite(best_ub):
            denom = max(abs(best_ub), abs(best_dual), 1e-10)
            gap = max(0.0, best_ub - best_dual) / denom * 100.0

        subp_time = float(sum(sum(v) for v in subproblems.runtimes.values()))

        return LRResult(
            status=final_status,
            dual_bound=best_dual,
            upper_bound=best_ub,
            gap=gap,
            iterations=final_iter,
            multipliers=best_mu,
            x_best_dual=best_dual_x,
            x_ergodic=x_ergodic,
            x_feasible=best_feasible_x,
            var_names=self._var_names,
            dual_bounds=dual_history,
            best_dual_bounds=best_dual_history,
            subgradient_norms=grad_norm_history,
            subproblem_runtime=subp_time,
        )

    def _compute_master_violation(self, x_full: np.ndarray) -> np.ndarray:
        """Computes ``A_master x - rhs`` for a full primal vector."""
        dw_problem, master, _ = self._require_fitted()
        lhs = np.zeros(master.num_constrs, dtype=np.float64)
        for block, (start, end) in zip(
            dw_problem.blocks, self._block_var_offsets, strict=True
        ):
            lhs += np.asarray(
                block.A_master @ x_full[start:end], dtype=np.float64
            )
        if master.num_mov > 0:
            total_block_vars = (
                self._block_var_offsets[-1][1] if self._block_var_offsets else 0
            )
            lhs += np.asarray(
                master.A_mov @ x_full[total_block_vars:], dtype=np.float64
            )
        return lhs - master.rhs

    def _compute_original_obj(self, x_full: np.ndarray) -> float:
        """Evaluates the original objective ``c^T x + obj_offset``."""
        dw_problem, master, _ = self._require_fitted()
        obj = dw_problem.obj_offset
        for block, (start, end) in zip(
            dw_problem.blocks, self._block_var_offsets, strict=True
        ):
            obj += float(block.c @ x_full[start:end])
        if master.num_mov > 0:
            total_block_vars = (
                self._block_var_offsets[-1][1] if self._block_var_offsets else 0
            )
            obj += float(master.c_mov @ x_full[total_block_vars:])
        return obj

    def get_runtimes_dict(self) -> dict[int, list[float]]:
        """Returns per-iteration solver runtimes keyed by block ID."""
        _, _, subproblems = self._require_fitted()
        return {k: list(v) for k, v in subproblems.runtimes.items()}

    def get_itercounts_dict(self) -> dict[int, list[int]]:
        """Returns per-iteration simplex counts keyed by block ID."""
        _, _, subproblems = self._require_fitted()
        return {k: list(v) for k, v in subproblems.itercounts.items()}

    def close(self) -> None:
        """Releases all subproblem solver resources."""
        if self.subproblems is not None:
            self.subproblems.close()
            self.subproblems = None

    def __enter__(self) -> LagrangianRelaxation:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
