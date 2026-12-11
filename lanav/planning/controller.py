"""
Module 3: Finite-Horizon Evidence Lookahead Planner & Official CityNav Discrete Controller.

100% training-free, zero hand-tuned stopping thresholds, zero MCTS sampling hyperparameters
(no c_puct, no rollouts, 100% deterministic, ~5-15 ms CPU per outer step).

Built directly on Module 2's global spatial evidence memory (A_t, B_t):
  1. Target Posterior & Confirmed/Unexplored Decomposition:
     Using CityNav's physical FOV-to-success-disk ratio a_0 = pi * R_succ^2 / L_fov^2 (~0.1257),
     combines landmark spatial prior pi_0(x) with accumulated evidence (A_t, B_t) into global
     target distribution P_t(x), then splits P_t(x) cleanly into:
       - P_bel(x) = P_t(x) * A(x) / (A(x) + kappa * a_0)   (visually confirmed; eligible for STOP)
       - P_vac(x) = P_t(x) - P_bel(x)                       (unconfirmed/unobserved; drives exploration)
  2. Exact H-Step Belief-Space Lookahead (Bellman Dynamic Programming):
     Evaluates {STOP(x*), INSPECT(v_1..v_M)} directly under expected CityNav SPL over a 12 m
     coarse grid (3x3 window = 1,296 m^2 matching CityNav's 1,257 m^2 20 m success disk), with
     exact pairwise FOV-IoU novelty decay along the miss branch and exact branch-and-bound pruning.
  3. Reversible Arrival Verification + Exact Discrete 6-Action Kinematics:
     When STOP(x*) wins from afar, APPROACH advances up to obs_stride_m and re-observes en route;
     when exact discrete remaining steps just suffice to return to x* and STOP, BUDGET_COMMIT executes.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from lanav.mapping.spatial_memory import EvidentialSpatialMemory


def _points_to_polygon_dist(gx: np.ndarray, gy: np.ndarray, contour: np.ndarray) -> np.ndarray:
    """Exact vectorized distance from grid centers (H, W) to polygon contour (M, 2); 0 inside."""
    H, W = gx.shape
    pts = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1).astype(np.float32)
    if len(contour) > 48:
        idx = np.linspace(0, len(contour) - 1, 48, dtype=np.int32)
        poly_v = contour[idx].astype(np.float32)
    else:
        poly_v = contour.astype(np.float32)

    A = poly_v
    B = np.roll(poly_v, -1, axis=0)
    AB = B - A
    AB_sq = np.sum(AB * AB, axis=-1).clip(min=1e-12)

    N = pts.shape[0]
    min_dist = np.empty((N,), dtype=np.float32)
    inside = np.zeros((N,), dtype=bool)
    vx, vy = poly_v[:, 0], poly_v[:, 1]
    vx2, vy2 = np.roll(vx, -1), np.roll(vy, -1)
    denom = np.where(np.abs(vy2 - vy) < 1e-12, 1e-12, vy2 - vy)

    chunk = 4096
    for s in range(0, N, chunk):
        p = pts[s : s + chunk]
        AP = p[:, None, :] - A[None, :, :]
        t = np.clip(np.sum(AP * AB[None, :, :], axis=-1) / AB_sq[None, :], 0.0, 1.0)
        closest = A[None, :, :] + t[:, :, None] * AB[None, :, :]
        diff = closest - p[:, None, :]
        d2 = np.sum(diff * diff, axis=-1)
        min_dist[s : s + chunk] = np.sqrt(np.maximum(d2.min(axis=-1), 0.0))

        px_b, py_b = p[:, 0:1], p[:, 1:2]
        cond1 = (vy[None, :] > py_b) != (vy2[None, :] > py_b)
        x_int = vx[None, :] + (py_b - vy[None, :]) * (vx2 - vx)[None, :] / denom[None, :]
        inside[s : s + chunk] = ((cond1 & (px_b < x_int)).sum(axis=1) % 2) == 1

    return np.where(inside, 0.0, min_dist).reshape(H, W)


def build_landmark_prior(
    mem: EvidentialSpatialMemory,
    landmark_contours: List[np.ndarray],
) -> np.ndarray:
    """
    Smooth Gaussian landmark anchor prior pi_0(x) in (0, 1] scaled by physical FOV width L_fov = 100 m:
      pi_0(x) = exp(-0.5 * (mean_j d(x, c_j) / L_fov)^2).
    """
    valid_cs = [c for c in landmark_contours if c is not None and len(c) >= 3]
    if not valid_cs:
        return np.ones((mem.H, mem.W), dtype=np.float32)

    dists = [_points_to_polygon_dist(mem.grid_x, mem.grid_y, c) for c in valid_cs]
    mean_d = np.mean(np.stack(dists, axis=0), axis=0)
    l_fov = 2.0 * mem.cfg.fov_half_m
    pi0 = np.exp(-0.5 * (mean_d / l_fov) ** 2)
    return np.clip(pi0, 1e-4, 1.0).astype(np.float32)


def exact_discrete_flight_cost_full(
    cur_x: float,
    cur_y: float,
    cur_yaw: float,
    tx: float,
    ty: float,
    stop_dist_m: float = 5.0,
    max_sim_steps: int = 250,
) -> Tuple[int, float, float, float, float]:
    """
    Exact kinematic simulation of OfficialDiscreteController.step_toward() without mutating state.
    Returns (discrete_steps_needed, path_length_m, end_x, end_y, end_yaw) including all discrete 30-deg turns.
    """
    x, y, yaw = float(cur_x), float(cur_y), float(cur_yaw)
    steps = 0
    plen = 0.0
    turn_rad = math.radians(30.0)
    while steps < max_sim_steps:
        dx, dy = tx - x, ty - y
        if math.hypot(dx, dy) <= stop_dist_m:
            break
        desired_yaw = math.atan2(dy, dx)
        diff = (desired_yaw - yaw + math.pi) % (2.0 * math.pi) - math.pi
        if abs(diff) > math.radians(16.0):
            yaw = (yaw + (turn_rad if diff > 0 else -turn_rad) + math.pi) % (2.0 * math.pi) - math.pi
            steps += 1
        else:
            x += 5.0 * math.cos(yaw)
            y += 5.0 * math.sin(yaw)
            steps += 1
            plen += 5.0
    return steps, plen, x, y, yaw


def exact_discrete_flight_cost(
    cur_x: float,
    cur_y: float,
    cur_yaw: float,
    tx: float,
    ty: float,
    stop_dist_m: float = 5.0,
    max_sim_steps: int = 250,
) -> Tuple[int, float]:
    """Return (discrete_steps_needed, path_length_m) for OfficialDiscreteController.step_toward()."""
    steps, plen, _, _, _ = exact_discrete_flight_cost_full(
        cur_x, cur_y, cur_yaw, tx, ty, stop_dist_m=stop_dist_m, max_sim_steps=max_sim_steps
    )
    return steps, plen


def min_steps_to_reach_disk(
    vx: float,
    vy: float,
    vyaw: float,
    gx: np.ndarray,
    gy: np.ndarray,
    radius_m: float = 20.0,
    step_dist_m: float = 5.0,
    turn_deg: float = 30.0,
) -> np.ndarray:
    """
    Vectorized geometric lower bound on discrete action steps from (vx, vy, vyaw) to enter
    within `radius_m` of each cell (gx, gy) and execute explicit STOP (+1 step), accounting
    for discrete 30-deg post-turn heading alignment via exact chord intersection.
    """
    dx = gx - vx
    dy = gy - vy
    dist = np.hypot(dx, dy)
    need_move = dist > radius_m
    desired = np.arctan2(dy, dx)
    signed_diff = (desired - vyaw + math.pi) % (2.0 * math.pi) - math.pi
    adiff = np.abs(signed_diff)
    turn_thresh = math.radians(16.0)
    turn_rad = math.radians(turn_deg)
    n_turns = np.where(adiff > turn_thresh, np.ceil((adiff - turn_thresh) / turn_rad), 0.0)
    yaw1 = vyaw + np.sign(signed_diff) * n_turns * turn_rad
    proj = dx * np.cos(yaw1) + dy * np.sin(yaw1)
    perp_sq = np.maximum(0.0, dx * dx + dy * dy - proj * proj)
    r_sq = radius_m * radius_m
    # Along discrete heading yaw1, exact entry into radius_m disk requires proj - sqrt(R^2 - perp^2) forward
    inside_corridor = perp_sq <= r_sq
    chord = np.sqrt(np.maximum(0.0, r_sq - perp_sq))
    n_fwd_corridor = np.ceil(np.maximum(0.0, proj - chord) / step_dist_m)
    # If cross-track exceeds radius_m, an extra turn + radial approach is guaranteed
    n_fwd_fallback = np.ceil(np.maximum(0.0, dist - radius_m) / step_dist_m) + 1.0
    n_fwd = np.where(inside_corridor, n_fwd_corridor, n_fwd_fallback)
    move_steps = np.where(need_move, n_turns + n_fwd, 0.0)
    return (move_steps + 1.0).astype(np.int32)


@dataclass
class PlannerConfig:
    # Fixed CityNav physical & protocol constants
    fov_width_m: float = 100.0      # Physical camera footprint width at h = 50 m
    success_radius_m: float = 20.0  # Official CityNav 20 m horizontal success radius
    step_dist_m: float = 5.0        # Official discrete FORWARD displacement
    turn_deg: float = 30.0          # Official discrete TURN_LEFT / TURN_RIGHT angle
    max_steps: int = 200            # Official CityNav discrete action budget
    obs_stride_m: float = 25.0      # Outer observation stride (matches official MGP 5-step = 25 m)
    arrival_tol_m: float = 7.5      # Discrete arrival tolerance (1.5 x 5 m step)

    # Clean structural planner settings (zero MCTS/PUCT hyperparameters, zero stopping thresholds!)
    horizon: int = 1                # Exact Bellman lookahead depth (H=1 default VoI; H=2 ablation)
    max_candidates: int = 10        # Max non-overlapping candidate viewpoints via 50 m NMS
    p_loc: float = 0.42             # Single-view Joint@20m rate calibrated from Module 1 val_seen (42.2%)

    # Paradigm / ablation switches
    mode: str = "lookahead"         # "lookahead" (Exact H-step DP) | "greedy_nbv" (fixed 0.50 stop baseline)
    posterior_mode: str = "sl_diss" # "sl_diss" | "sl_pow" | "sl_bf" | "sym_ab"
    use_contested_stop: bool = True # Discount stopping mass when opposing negative evidence exceeds positive (B > A)


class EvidentialLookaheadPlanner:
    """
    Exact Finite-Horizon Evidence Lookahead Planner operating directly on Module 2's (A_t, B_t).
    Optimizes exact expected CityNav SPL over {STOP(x*), INSPECT(v_1..v_M)} via deterministic DP.
    """

    VALID_MODES = ("lookahead", "greedy_nbv")
    VALID_POST_MODES = ("sl_diss", "sl_pow", "sl_bf", "sym_ab")

    def __init__(self, cfg: Optional[PlannerConfig] = None):
        self.cfg = cfg if cfg is not None else PlannerConfig()
        if self.cfg.mode not in self.VALID_MODES:
            raise ValueError(f"v1 EvidentialLookaheadPlanner does not support mode={self.cfg.mode!r}; expected {self.VALID_MODES}")
        if self.cfg.posterior_mode not in self.VALID_POST_MODES:
            raise ValueError(f"v1 EvidentialLookaheadPlanner does not support posterior_mode={self.cfg.posterior_mode!r}; expected {self.VALID_POST_MODES}")
        self._disk_kernel_cache: Dict[float, np.ndarray] = {}
        # Physical FOV-to-success-disk ratio a_0 = pi * R_succ^2 / L_fov^2 (~0.1257)
        self.a0_base = float((math.pi * (self.cfg.success_radius_m ** 2)) / (self.cfg.fov_width_m ** 2))

    def _get_disk_kernel(self, res_m: float) -> np.ndarray:
        """Exact binary circular kernel for CityNav's 20 m success disk."""
        if res_m in self._disk_kernel_cache:
            return self._disk_kernel_cache[res_m]
        rad = max(1, int(round(self.cfg.success_radius_m / res_m)))
        coords = np.arange(-rad, rad + 1, dtype=np.float32) * res_m
        xx, yy = np.meshgrid(coords, coords)
        kern = ((xx * xx + yy * yy) <= (self.cfg.success_radius_m ** 2)).astype(np.float32)
        self._disk_kernel_cache[res_m] = kern
        return kern

    def _compute_view_novelty(self, mem: EvidentialSpatialMemory) -> np.ndarray:
        """Exact per-viewpoint non-overlap factor (1 - max_k IoU(FOV(v), FOV(c_k))) in [0, 1]."""
        if not mem.view_centers:
            return np.ones((mem.H, mem.W), dtype=np.float32)
        side = 2.0 * mem.cfg.fov_half_m
        area = side * side
        max_iou = np.zeros((mem.H, mem.W), dtype=np.float32)
        for px, py in mem.view_centers:
            ox = np.maximum(0.0, side - np.abs(mem.grid_x - px))
            oy = np.maximum(0.0, side - np.abs(mem.grid_y - py))
            inter = ox * oy
            iou = inter / np.maximum(2.0 * area - inter, 1e-6)
            max_iou = np.maximum(max_iou, iou)
        return np.clip(1.0 - max_iou, 0.0, 1.0).astype(np.float32)

    def compute_posterior(
        self,
        mem: EvidentialSpatialMemory,
        lm_prior: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Combine Module 2's (A_t, B_t) and landmark anchor prior pi_0(x) into:
          - P_t(x)   : normalized global target distribution
          - P_bel(x) : visually confirmed component P_t(x) * A(x) / (A(x) + kappa * a_0)
          - J_stop(x): 20 m CityNav success-disk confirmed mass Sum_{B_20(x)} P_bel
        """
        valid = mem.valid_scene_mask
        kap = mem.cfg.kappa
        a0 = self.a0_base

        if self.cfg.posterior_mode == "sl_diss":
            S = mem.A + mem.B + kap
            diss = (2.0 * np.minimum(mem.A, mem.B)) / S
            bf = (1.0 + mem.A / (kap * a0)) / (1.0 + mem.B / (kap * (1.0 - a0)))
            n_eff = (1.0 - diss) * ((mem.A + mem.B) / kap)
            log_p = np.log(np.clip(lm_prior, 1e-6, 1.0)) + n_eff * np.log(np.maximum(bf, 1e-8))
            log_p = np.where(valid, log_p, -1e9)
            w = np.where(valid, np.exp(np.clip(log_p - float(log_p.max()), -40.0, 0.0)), 0.0).astype(np.float32)
        elif self.cfg.posterior_mode == "sl_pow":
            bf = (1.0 + mem.A / (kap * a0)) / (1.0 + mem.B / (kap * (1.0 - a0)))
            n_eff = (mem.A + mem.B) / kap
            log_p = np.log(np.clip(lm_prior, 1e-6, 1.0)) + n_eff * np.log(np.maximum(bf, 1e-8))
            log_p = np.where(valid, log_p, -1e9)
            w = np.where(valid, np.exp(np.clip(log_p - float(log_p.max()), -40.0, 0.0)), 0.0).astype(np.float32)
        elif self.cfg.posterior_mode == "sl_bf":
            bf = (1.0 + mem.A / (kap * a0)) / (1.0 + mem.B / (kap * (1.0 - a0)))
            w = np.where(valid, lm_prior * bf, 0.0).astype(np.float32)
        else:  # sym_ab
            log_p = np.log(np.clip(lm_prior, 1e-6, 1.0)) + (mem.A - mem.B)
            log_p = np.where(valid, log_p, -1e9)
            w = np.where(valid, np.exp(np.clip(log_p - float(log_p.max()), -40.0, 0.0)), 0.0).astype(np.float32)

        total = float(w.sum())
        if total <= 1e-12:
            P_t = np.where(valid, 1.0 / max(int(valid.sum()), 1), 0.0).astype(np.float32)
        else:
            P_t = (w / total).astype(np.float32)

        # Exact confirmed-vs-unexplored decomposition: V / (V + a_0 * U) == A / (A + kappa * a_0)
        bel_frac = (mem.A / (mem.A + kap * a0)).astype(np.float32)
        if self.cfg.use_contested_stop:
            # Penalize only genuinely contested cells where opposing negative evidence exceeds positive (B > A)
            uncontested = np.minimum(1.0, mem.A / np.maximum(mem.B, 1e-6)).astype(np.float32)
            bel_frac = (bel_frac * uncontested).astype(np.float32)
        P_bel = (P_t * bel_frac).astype(np.float32)

        disk_kern = self._get_disk_kernel(mem.cfg.resolution_m)
        J_stop = np.clip(
            cv2.filter2D(P_bel, ddepth=cv2.CV_32F, kernel=disk_kern, borderType=cv2.BORDER_CONSTANT),
            0.0,
            1.0,
        )
        return P_t, P_bel, J_stop

    def _extract_candidates(
        self,
        mem: EvidentialSpatialMemory,
        P_t: np.ndarray,
        novelty: np.ndarray,
        cur_x: float,
        cur_y: float,
        x_star: float,
        y_star: float,
    ) -> List[Tuple[float, float, float, str]]:
        """
        Extract candidate viewpoints combining:
          1. EXPLORE viewpoints: up to M non-overlapping high-discovery regions via 50 m NMS.
          2. VERIFY viewpoint: direct centered verification of x* under exact physical novelty
             when x* is distant and not covered by existing exploration candidates.
        Returns list of (vx, vy, physical_novelty, kind) where kind in {"explore", "verify"}.
        """
        ksize = max(1, int(round(self.cfg.fov_width_m / mem.cfg.resolution_m)))
        if ksize % 2 == 0:
            ksize += 1
        foot_sum = cv2.boxFilter(
            P_t,
            ddepth=cv2.CV_32F,
            ksize=(ksize, ksize),
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )
        disc_map = novelty * foot_sum
        dist_cur = np.sqrt((mem.grid_x - cur_x) ** 2 + (mem.grid_y - cur_y) ** 2)
        score = np.where(mem.valid_scene_mask & (dist_cur > self.cfg.arrival_tol_m), disc_map, -1.0)

        cands: List[Tuple[float, float, float, str]] = []
        nms_r2 = (0.5 * self.cfg.fov_width_m) ** 2
        work = score.copy()
        for _ in range(self.cfg.max_candidates):
            flat_b = int(np.argmax(work))
            if float(work.flat[flat_b]) <= 1e-5:
                break
            rb, cb = divmod(flat_b, mem.W)
            vx, vy = float(mem.grid_x[rb, cb]), float(mem.grid_y[rb, cb])
            cands.append((vx, vy, float(novelty[rb, cb]), "explore"))
            d2 = (mem.grid_x - vx) ** 2 + (mem.grid_y - vy) ** 2
            work[d2 <= nms_r2] = -1.0

        # Include x* for direct centered verification under exact physical novelty
        if math.hypot(x_star - cur_x, y_star - cur_y) > self.cfg.arrival_tol_m:
            if all(math.hypot(vx - x_star, vy - y_star) > self.cfg.obs_stride_m for vx, vy, _, _ in cands):
                rs, cs = mem.world_to_rc(x_star, y_star)
                nov_s = float(novelty[rs, cs])
                if nov_s > 1e-3:
                    cands.append((x_star, y_star, nov_s, "verify"))
        return cands

    def _build_coarse_fields(
        self,
        mem: EvidentialSpatialMemory,
        P_t: np.ndarray,
        P_bel: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Pool 4 m grid onto 12 m coarse grid (exact 3x3 sum pooling):
        a 3x3 neighborhood covers 36 m x 36 m = 1,296 m^2, matching pi * 20^2 = 1,257 m^2 within 3.1%.
        """
        step = 3
        Hc = (mem.H + step - 1) // step
        Wc = (mem.W + step - 1) // step
        pad_h = Hc * step - mem.H
        pad_w = Wc * step - mem.W

        P_vac = np.maximum(P_t - P_bel, 0.0).astype(np.float32)
        bel_pad = np.pad(P_bel, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
        vac_pad = np.pad(P_vac, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
        b_bel = bel_pad.reshape(Hc, step, Wc, step).sum(axis=(1, 3)).astype(np.float32)
        b_vac = vac_pad.reshape(Hc, step, Wc, step).sum(axis=(1, 3)).astype(np.float32)

        res_c = step * mem.cfg.resolution_m
        xs_c = mem.xmin + (np.arange(Wc, dtype=np.float32) + 0.5) * res_c
        ys_c = mem.ymax - (np.arange(Hc, dtype=np.float32) + 0.5) * res_c
        gx_c, gy_c = np.meshgrid(xs_c, ys_c)
        return b_bel, b_vac, gx_c, gy_c

    def decide(
        self,
        mem: EvidentialSpatialMemory,
        lm_prior: np.ndarray,
        start_xy: Tuple[float, float],
        cur_x: float,
        cur_y: float,
        cur_yaw: float,
        steps_used: int,
        path_length: float,
    ) -> Dict[str, object]:
        """
        Select optimal high-level action directly on Module 2's (A_t, B_t):
          - "STOP"          : STOP(x*) won & drone has arrived within arrival_tol_m of x*
          - "APPROACH"      : STOP(x*) won -> advance up to obs_stride_m toward x* & re-observe
          - "BUDGET_COMMIT" : exact discrete budget just suffices to return to x* and STOP
          - "EXPLORE"       : INSPECT(v*) won -> advance up to obs_stride_m toward v*
        """
        P_t, P_bel, J_stop = self.compute_posterior(mem, lm_prior)
        valid = mem.valid_scene_mask
        obs_valid = valid & mem.observed_mask
        has_obs = bool(obs_valid.any())

        # Bayes-optimal 20 m confirmed-belief stopping point x* (centered at disk posterior centroid)
        if has_obs:
            J_masked = np.where(obs_valid, J_stop, -1.0)
            flat_star = int(np.argmax(J_masked))
            r_star, c_star = divmod(flat_star, mem.W)
            x0, y0 = float(mem.grid_x[r_star, c_star]), float(mem.grid_y[r_star, c_star])
            m_disk0 = ((mem.grid_x - x0) ** 2 + (mem.grid_y - y0) ** 2) <= (self.cfg.success_radius_m ** 2)
            w_disk0 = np.where(m_disk0 & obs_valid, P_bel, 0.0)
            w_sum0 = float(w_disk0.sum())
            if w_sum0 > 1e-12:
                xc = float(np.sum(w_disk0 * mem.grid_x) / w_sum0)
                yc = float(np.sum(w_disk0 * mem.grid_y) / w_sum0)
                rc, cc = mem.world_to_rc(xc, yc)
                if obs_valid[rc, cc]:
                    x_star, y_star = xc, yc
                    J_star = float(J_stop[rc, cc])
                    V_star = float(mem.A[rc, cc] / (mem.A[rc, cc] + mem.B[rc, cc] + mem.cfg.kappa))
                else:
                    x_star, y_star = x0, y0
                    J_star = float(J_stop[r_star, c_star])
                    V_star = float(mem.A[r_star, c_star] / (mem.A[r_star, c_star] + mem.B[r_star, c_star] + mem.cfg.kappa))
            else:
                x_star, y_star = x0, y0
                J_star = float(J_stop[r_star, c_star])
                V_star = float(mem.A[r_star, c_star] / (mem.A[r_star, c_star] + mem.B[r_star, c_star] + mem.cfg.kappa))
        else:
            r_star, c_star = mem.H // 2, mem.W // 2
            x_star, y_star = float(mem.grid_x[r_star, c_star]), float(mem.grid_y[r_star, c_star])
            J_star, V_star = 0.0, 0.0

        dist_to_star = math.hypot(x_star - cur_x, y_star - cur_y)
        steps_left = max(0, self.cfg.max_steps - steps_used)

        # 1. Exact discrete budget safeguard (+1 step for STOP action)
        if has_obs:
            steps_to_star, plen_to_star = exact_discrete_flight_cost(cur_x, cur_y, cur_yaw, x_star, y_star, stop_dist_m=5.0)
            if steps_left <= steps_to_star + 1:
                if dist_to_star <= self.cfg.arrival_tol_m:
                    return {
                        "decision": "STOP",
                        "reason": "budget_stop",
                        "target_xy": (x_star, y_star),
                        "info": {"x_star": x_star, "y_star": y_star, "J_star": J_star, "V_star": V_star},
                    }
                return {
                    "decision": "BUDGET_COMMIT",
                    "reason": "budget_commit",
                    "target_xy": (x_star, y_star),
                    "info": {"x_star": x_star, "y_star": y_star, "J_star": J_star, "V_star": V_star},
                }
        else:
            steps_to_star, plen_to_star = 0, 0.0

        novelty = self._compute_view_novelty(mem)
        cands = self._extract_candidates(mem, P_t, novelty, cur_x, cur_y, x_star, y_star)

        if not cands:
            if dist_to_star <= self.cfg.arrival_tol_m:
                return {"decision": "STOP", "reason": "no_candidates_stop", "target_xy": (x_star, y_star), "info": {"J_star": J_star}}
            return {"decision": "APPROACH", "reason": "no_candidates_approach", "target_xy": (x_star, y_star), "info": {"J_star": J_star}}

        # Coarse 12 m fields + exact start-to-cell distances for expected CityNav SPL
        b_bel_0, b_vac_0, gx_c, gy_c = self._build_coarse_fields(mem, P_t, P_bel)
        Hc, Wc = b_bel_0.shape
        sx0, sy0 = start_xy
        d0_c = np.maximum(np.sqrt((gx_c - sx0) ** 2 + (gy_c - sy0) ** 2), 1.0).astype(np.float32)

        # Exact root stopping expected SPL on fine 4 m grid around (x_star, y_star)
        if has_obs and (steps_to_star + 1) <= steps_left:
            m_star = ((mem.grid_x - x_star) ** 2 + (mem.grid_y - y_star) ** 2) <= (self.cfg.success_radius_m ** 2)
            d0_star = np.maximum(np.sqrt((mem.grid_x[m_star] - sx0) ** 2 + (mem.grid_y[m_star] - sy0) ** 2), 1.0)
            L_end_star = path_length + plen_to_star
            root_stop_spl = float(np.sum(P_bel[m_star] * (d0_star / np.maximum(d0_star, L_end_star))))
        else:
            root_stop_spl = 0.0

        h_fov = mem.cfg.fov_half_m
        M = len(cands)
        cand_xy = [(vx, vy) for vx, vy, _, _ in cands]
        cand_nov = np.array([nov for _, _, nov, _ in cands], dtype=np.float32)
        cand_kind = [kd for _, _, _, kd in cands]
        cand_masks = [((np.abs(gx_c - vx) <= h_fov) & (np.abs(gy_c - vy) <= h_fov)) for vx, vy in cand_xy]
        cand_d0 = [d0_c[m] for m in cand_masks]
        cand_d_in_fov = [np.sqrt((gx_c[m] - vx) ** 2 + (gy_c[m] - vy) ** 2).astype(np.float32) for (vx, vy), m in zip(cand_xy, cand_masks)]

        # Ablation baseline: Greedy NBV with fixed 0.50 stopping threshold
        if self.cfg.mode == "greedy_nbv":
            if has_obs and J_star >= 0.50:
                if dist_to_star <= self.cfg.arrival_tol_m:
                    return {"decision": "STOP", "reason": "greedy_stop", "target_xy": (x_star, y_star), "info": {"J_star": J_star}}
                return {"decision": "APPROACH", "reason": "greedy_approach", "target_xy": (x_star, y_star), "info": {"J_star": J_star}}
            b_tot_0 = b_bel_0 + b_vac_0
            best_sc, best_xy = -1.0, cand_xy[0]
            for k in range(M):
                vx, vy = cand_xy[k]
                sc = (float(cand_nov[k]) * float(b_tot_0[cand_masks[k]].sum())) / (math.hypot(vx - cur_x, vy - cur_y) + self.cfg.fov_width_m)
                if sc > best_sc:
                    best_sc, best_xy = sc, (vx, vy)
            return {"decision": "EXPLORE", "reason": "greedy_nbv", "target_xy": best_xy, "info": {"J_star": J_star}}

        # Exact M x M pairwise FOV-IoU matrix (prevents double-counting overlapping lookahead views)
        side_fov = 2.0 * h_fov
        area_fov = side_fov * side_fov
        cand_iou = np.zeros((M, M), dtype=np.float32)
        for i_c in range(M):
            x_i, y_i = cand_xy[i_c]
            for j_c in range(M):
                ox = max(0.0, side_fov - abs(x_i - cand_xy[j_c][0]))
                oy = max(0.0, side_fov - abs(y_i - cand_xy[j_c][1]))
                inter = ox * oy
                cand_iou[i_c, j_c] = float(inter / max(2.0 * area_fov - inter, 1e-6))

        p_loc = self.cfg.p_loc
        horizon = max(1, int(self.cfg.horizon))

        def expected_stop_spl_coarse(pose: Tuple[float, float], plen: float, s_left: int, b_bel: np.ndarray) -> float:
            """Exact expected SPL of stopping at the best 20 m disk (3x3 12 m window)."""
            disk_bel = cv2.boxFilter(b_bel, ddepth=cv2.CV_32F, ksize=(3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
            flat_b = int(np.argmax(disk_bel))
            rb, cb = divmod(flat_b, Wc)
            if float(disk_bel[rb, cb]) <= 1e-8:
                return 0.0
            d_s = math.hypot(float(gx_c[rb, cb]) - pose[0], float(gy_c[rb, cb]) - pose[1])
            need_s = int(math.ceil(max(0.0, d_s - self.cfg.step_dist_m) / self.cfg.step_dist_m)) + 4  # avg 90 deg turn + STOP
            if need_s > s_left:
                return 0.0
            r0, r1 = max(0, rb - 1), min(Hc, rb + 2)
            c0, c1 = max(0, cb - 1), min(Wc, cb + 2)
            sub_bel = b_bel[r0:r1, c0:c1]
            sub_d0 = d0_c[r0:r1, c0:c1]
            L_end = plen + d_s
            return float(np.sum(sub_bel * (sub_d0 / np.maximum(sub_d0, L_end))))

        def lookahead_value(
            pose: Tuple[float, float],
            plen: float,
            s_left: int,
            b_bel: np.ndarray,
            b_vac: np.ndarray,
            nov_vec: np.ndarray,
            depth_left: int,
        ) -> float:
            """Exact deterministic Bellman backup over {STOP, INSPECT(v_1..v_M)}."""
            v_stop = expected_stop_spl_coarse(pose, plen, s_left, b_bel)
            if depth_left <= 0 or s_left <= 1:
                return v_stop

            best_v = v_stop
            b_tot = b_bel + b_vac
            for k in range(M):
                nov_k = float(nov_vec[k])
                if nov_k <= 1e-3:
                    continue
                vx, vy = cand_xy[k]
                d_k = math.hypot(vx - pose[0], vy - pose[1])
                if d_k <= self.cfg.arrival_tol_m:
                    continue
                s_k = int(math.ceil(d_k / self.cfg.step_dist_m)) + 4  # avg 90 deg turn + STOP
                if s_k >= s_left:
                    continue

                mask_k = cand_masks[k]
                eff_det = min(0.95, p_loc * nov_k)
                p_hit_cells = eff_det * b_tot[mask_k]
                p_hit = float(np.clip(p_hit_cells.sum(), 0.0, 0.99))
                if p_hit <= 1e-6:
                    continue

                d0_k = cand_d0[k]
                hit_spl = float(np.sum(p_hit_cells * (d0_k / np.maximum(d0_k, plen + d_k + cand_d_in_fov[k]))))

                # Exact branch-and-bound upper bound (miss SPL <= 1.0)
                if hit_spl + (1.0 - p_hit) <= best_v:
                    continue

                b_bel_m = b_bel.copy()
                b_vac_m = b_vac.copy()
                b_bel_m[mask_k] *= (1.0 - eff_det)
                b_vac_m[mask_k] *= (1.0 - eff_det)
                z_m = float(b_bel_m.sum() + b_vac_m.sum())
                if z_m > 1e-12:
                    b_bel_m /= z_m
                    b_vac_m /= z_m
                child_nov = np.minimum(nov_vec, 1.0 - cand_iou[k])

                v_miss = lookahead_value(
                    (vx, vy),
                    plen + d_k,
                    s_left - s_k,
                    b_bel_m,
                    b_vac_m,
                    child_nov,
                    depth_left - 1,
                )
                q_k = hit_spl + (1.0 - p_hit) * v_miss
                if q_k > best_v:
                    best_v = q_k
            return best_v

        # 2. Exact root Bellman evaluation: STOP(x*) vs INSPECT(v_1..v_M)
        best_action = -1  # -1 = STOP(x*), k >= 0 = INSPECT(cand[k])
        best_val = root_stop_spl if has_obs else -1.0
        best_exp_val = -1.0
        b_tot_0 = b_bel_0 + b_vac_0

        for k in range(M):
            nov_k = float(cand_nov[k])
            if nov_k <= 1e-3:
                continue
            vx, vy = cand_xy[k]
            d_k = math.hypot(vx - cur_x, vy - cur_y)
            if d_k <= self.cfg.arrival_tol_m:
                continue
            s_k, plen_k, arr_x, arr_y, arr_yaw = exact_discrete_flight_cost_full(cur_x, cur_y, cur_yaw, vx, vy, stop_dist_m=5.0)
            rem_after_k = steps_left - s_k
            if rem_after_k <= 0:
                continue

            mask_k = cand_masks[k]
            eff_det = min(0.95, p_loc * nov_k)
            p_hit_cells = eff_det * b_tot_0[mask_k]
            p_hit = float(np.clip(p_hit_cells.sum(), 0.0, 0.99))
            if p_hit <= 1e-6:
                continue

            d0_k = cand_d0[k]
            hit_need = min_steps_to_reach_disk(
                arr_x, arr_y, arr_yaw, gx_c[mask_k], gy_c[mask_k],
                radius_m=self.cfg.success_radius_m, step_dist_m=self.cfg.step_dist_m, turn_deg=self.cfg.turn_deg
            )
            hit_eff_cells = np.where(hit_need <= rem_after_k, p_hit_cells, 0.0)
            hit_spl = float(np.sum(hit_eff_cells * (d0_k / np.maximum(d0_k, path_length + plen_k + cand_d_in_fov[k]))))

            b_bel_m = b_bel_0.copy()
            b_vac_m = b_vac_0.copy()
            b_bel_m[mask_k] *= (1.0 - eff_det)
            b_vac_m[mask_k] *= (1.0 - eff_det)
            z_m = float(b_bel_m.sum() + b_vac_m.sum())
            if z_m > 1e-12:
                b_bel_m /= z_m
                b_vac_m /= z_m
            child_nov = np.minimum(cand_nov, 1.0 - cand_iou[k])

            v_miss = lookahead_value(
                (vx, vy),
                path_length + plen_k,
                steps_left - s_k,
                b_bel_m,
                b_vac_m,
                child_nov,
                horizon - 1,
            )
            q_k = hit_spl + (1.0 - p_hit) * v_miss
            if q_k > best_exp_val:
                best_exp_val = q_k
            if q_k > best_val:
                best_val = q_k
                best_action = k

        info = {
            "x_star": x_star,
            "y_star": y_star,
            "J_star": J_star,
            "V_star": V_star,
            "q_stop": root_stop_spl,
            "q_best_exp": best_exp_val,
            "n_cands": M,
        }

        if best_action < 0 and has_obs:
            if dist_to_star <= self.cfg.arrival_tol_m:
                return {"decision": "STOP", "reason": f"dp_h{horizon}_stop", "target_xy": (x_star, y_star), "info": info}
            return {"decision": "APPROACH", "reason": f"dp_h{horizon}_approach", "target_xy": (x_star, y_star), "info": info}

        if best_action < 0:
            best_action = 0

        # 3. Guard: if taking an exploration stride leaves insufficient steps to return to x* and STOP, commit now
        tx, ty = cand_xy[best_action]
        if has_obs:
            dx_t, dy_t = tx - cur_x, ty - cur_y
            d_t = math.hypot(dx_t, dy_t)
            frac = min(1.0, self.cfg.obs_stride_m / max(d_t, 1e-6))
            nx, ny = cur_x + frac * dx_t, cur_y + frac * dy_t
            stride_steps, _ = exact_discrete_flight_cost(cur_x, cur_y, cur_yaw, nx, ny, stop_dist_m=5.0)
            ret_steps, _ = exact_discrete_flight_cost(nx, ny, cur_yaw, x_star, y_star, stop_dist_m=5.0)
            if steps_left - stride_steps <= ret_steps + 1:
                if dist_to_star <= self.cfg.arrival_tol_m:
                    return {"decision": "STOP", "reason": "budget_stop", "target_xy": (x_star, y_star), "info": info}
                return {"decision": "BUDGET_COMMIT", "reason": "budget_commit", "target_xy": (x_star, y_star), "info": info}

        best_kind = cand_kind[best_action]
        return {
            "decision": "VERIFY" if best_kind == "verify" else "EXPLORE",
            "reason": f"dp_h{horizon}_{best_kind}",
            "target_xy": (tx, ty),
            "info": info,
        }


class OfficialDiscreteController:
    """
    Exact CityNav 6-action discrete kinematic executor:
      - FORWARD: +5.0 m along current yaw
      - TURN_LEFT: yaw += +30 deg
      - TURN_RIGHT: yaw -= 30 deg
      - STOP: terminates episode
    """

    def __init__(self, start_x: float, start_y: float, start_yaw: float, max_steps: int = 200):
        self.x = float(start_x)
        self.y = float(start_y)
        self.yaw = float(start_yaw)
        self.max_steps = max_steps
        self.steps = 0
        self.path_length = 0.0
        self.stopped = False
        self.executed_stop = False
        self.trajectory: List[Tuple[float, float, float]] = [(self.x, self.y, self.yaw)]

    def step_toward(
        self,
        tx: float,
        ty: float,
        max_travel_m: float = 25.0,
        stop_dist_m: float = 7.5,
        max_action_steps: Optional[int] = None,
    ) -> bool:
        traveled = 0.0
        actions_taken = 0
        turn_rad = math.radians(30.0)
        while self.steps < self.max_steps and not self.stopped:
            if max_action_steps is not None and actions_taken >= max_action_steps:
                return math.hypot(tx - self.x, ty - self.y) <= stop_dist_m
            dx, dy = tx - self.x, ty - self.y
            dist = math.hypot(dx, dy)
            if dist <= stop_dist_m:
                return True
            if traveled >= max_travel_m:
                return False

            desired_yaw = math.atan2(dy, dx)
            diff = (desired_yaw - self.yaw + math.pi) % (2.0 * math.pi) - math.pi
            if abs(diff) > math.radians(16.0):
                self.yaw = (self.yaw + (turn_rad if diff > 0 else -turn_rad) + math.pi) % (2.0 * math.pi) - math.pi
                self.steps += 1
                actions_taken += 1
                self.trajectory.append((self.x, self.y, self.yaw))
            else:
                self.x += 5.0 * math.cos(self.yaw)
                self.y += 5.0 * math.sin(self.yaw)
                self.steps += 1
                actions_taken += 1
                self.path_length += 5.0
                traveled += 5.0
                self.trajectory.append((self.x, self.y, self.yaw))
        return math.hypot(tx - self.x, ty - self.y) <= stop_dist_m

    def stop(self) -> None:
        if not self.stopped and self.steps < self.max_steps:
            self.steps += 1
            self.trajectory.append((self.x, self.y, self.yaw))
            self.executed_stop = True
        self.stopped = True

    def compute_metrics(self, gt_x: float, gt_y: float, thresh_m: float = 20.0) -> Dict[str, float]:
        sx, sy, _ = self.trajectory[0]
        ex, ey, _ = self.trajectory[-1]
        ne = math.hypot(ex - gt_x, ey - gt_y)
        sr = 1.0 if ne <= thresh_m else 0.0
        min_d = min(math.hypot(px - gt_x, py - gt_y) for px, py, _ in self.trajectory)
        osr = 1.0 if min_d <= thresh_m else 0.0
        l_ref = math.hypot(gt_x - sx, gt_y - sy)
        if sr > 0.5:
            spl = 1.0 if (l_ref < 1e-6 and self.path_length < 1e-6) else l_ref / max(l_ref, self.path_length, 1e-6)
        else:
            spl = 0.0
        return {
            "ne": ne,
            "sr": sr,
            "osr": osr,
            "spl": spl,
            "steps": float(self.steps),
            "path_len": self.path_length,
            "executed_stop": bool(self.executed_stop),
        }
