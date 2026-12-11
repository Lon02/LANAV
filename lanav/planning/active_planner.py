"""
Refactored Module 3: Clean Evidence-Guided Lookahead Planner (planner_v2.py).

Operates directly on Module 2's four Subjective Logic navigation states (V_t, D_t, U_t, Diss_t)
with zero ad-hoc engineering patches (no H=2 recursive tree, no 12 m coarse pooling, no verify
branch, no min(1, A/B) hack):

  1. Subjective-Logic Spatial Belief Inference:
       - Geometric base rate a_0 = pi * R_succ^2 / L_fov^2 (~0.1257).
       - Josang projected probability: P_proj(x) = V_t(x) + a_0 * U_t(x).
       - Exact Subjective-Logic Bayes Factor (posterior odds / prior odds):
           Lambda_t(x) = [P_proj(x) / (1 - P_proj(x))] / [a_0 / (1 - a_0)].
       - Conflict-tempered global target distribution:
           * "sl_bayes" (pure 1-line Bayes): P_t(x) propto pi_0(x) * Lambda_t(x)^(1 - Diss_t(x))
           * "sl_strength" (strength-scaled): P_t(x) propto pi_0(x) * Lambda_t(x)^((1 - Diss_t(x)) * (A+B)/2)
       - Exact confirmed target mass (directly from P_proj = V_t + a_0 * U_t):
           P_conf(x) = P_t(x) * (1 - Diss_t(x)) * V_t(x) / (V_t(x) + a_0 * U_t(x)).

  2. One-Step Expected-SPL Lookahead (Value of Information, native 4 m grid):
       Directly compares STOP(x*) against INSPECT(v_k) under expected CityNav SPL:
           Q(STOP)      = sum_{B_20(x*)} P_conf(x) * eff(x; L_t + d(p_t, x*))
           Q(INSPECT,v) = p_hit(v) * SPL_hit(v) + (1 - p_hit(v)) * Q_miss(STOP | v)
       Eliminates hand-tuned stopping thresholds and exploration-exploitation weights.

  3. Clean Built-In Baselines for Ablation:
       - "lookahead"     : Refactored 1-step Expected-SPL Lookahead (default)
       - "evidential_nbv": Pure information-theoretic exploration on pi_0*(U_t + Diss_t) + relative stop
       - "greedy_nbv"    : Fixed 0.50 stopping threshold + greedy exploration
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from lanav.mapping.spatial_memory import EvidentialSpatialMemory
from lanav.planning.controller import (
    OfficialDiscreteController,
    build_landmark_prior,
    exact_discrete_flight_cost,
    exact_discrete_flight_cost_full,
    min_steps_to_reach_disk,
)


@dataclass
class CleanPlannerConfig:
    # Fixed CityNav physical & protocol constants
    fov_width_m: float = 100.0
    success_radius_m: float = 20.0
    step_dist_m: float = 5.0
    max_steps: int = 200
    obs_stride_m: float = 25.0
    arrival_tol_m: float = 7.5

    # Clean decision settings
    max_candidates: int = 10
    p_loc: float = 0.43                # Calibrated Module 1 val_seen Joint@20m rate (43.07%)
    mode: str = "lookahead"            # "lookahead" | "evidential_nbv" | "greedy_nbv"
    posterior_mode: str = "sl_bayes"   # "simple_logodds" | "simple_beta" | "sl_bayes" | "sl_strength"
    use_diss_stop: bool = True         # Multiply P_conf by (1 - Diss_t) for sl_bayes/sl_strength
    use_visual_stop_gate: bool = True  # False disables A/(A+1) visual stopping support weight (P_conf = P_t)
    greedy_stop_thresh: float = 0.50   # Stopping disk-mass threshold for greedy_nbv baseline


class CleanEvidentialLookaheadPlanner:
    """Minimal, mathematically transparent Module 3 operating directly on (V_t, D_t, U_t, Diss_t)."""

    VALID_MODES = ("lookahead", "evidential_nbv", "greedy_nbv")
    VALID_POST_MODES = ("simple_logodds", "simple_beta", "sl_bayes", "sl_strength")

    def __init__(self, cfg: Optional[CleanPlannerConfig] = None):
        self.cfg = cfg if cfg is not None else CleanPlannerConfig()
        if self.cfg.mode not in self.VALID_MODES:
            raise ValueError(f"v2 CleanEvidentialLookaheadPlanner does not support mode={self.cfg.mode!r}; expected {self.VALID_MODES}")
        if self.cfg.posterior_mode not in self.VALID_POST_MODES:
            raise ValueError(f"v2 CleanEvidentialLookaheadPlanner does not support posterior_mode={self.cfg.posterior_mode!r}; expected {self.VALID_POST_MODES}")
        self._disk_kernel_cache: Dict[float, np.ndarray] = {}
        self.a0 = float((math.pi * (self.cfg.success_radius_m ** 2)) / (self.cfg.fov_width_m ** 2))

    def _get_disk_kernel(self, res_m: float) -> np.ndarray:
        if res_m in self._disk_kernel_cache:
            return self._disk_kernel_cache[res_m]
        rad = max(1, int(round(self.cfg.success_radius_m / res_m)))
        coords = np.arange(-rad, rad + 1, dtype=np.float32) * res_m
        xx, yy = np.meshgrid(coords, coords)
        kern = ((xx * xx + yy * yy) <= (self.cfg.success_radius_m ** 2)).astype(np.float32)
        self._disk_kernel_cache[res_m] = kern
        return kern

    def _compute_view_novelty(self, mem: EvidentialSpatialMemory) -> np.ndarray:
        """Per-viewpoint footprint novelty (1 - max_k IoU(FOV(v), FOV(c_k))) in [0, 1]."""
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

    def compute_spatial_belief(
        self,
        mem: EvidentialSpatialMemory,
        lm_prior: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        Directly convert Module 2's Subjective Logic states (V, D, U, Diss) + landmark prior pi_0
        into:
          - P_t    : normalized global target posterior
          - P_conf : visually confirmed target mass eligible for STOP
          - J_stop : 20 m disk-integrated confirmed mass
        """
        V, D, U, Diss = mem.get_fields()
        valid = mem.valid_scene_mask

        if self.cfg.posterior_mode in ("simple_beta", "simple_logodds"):
            # Minimal Occam's-razor posteriors aligned with M1's uniform Beta(1, 1) prior (zero a0 mismatch, zero double Diss):
            #   simple_beta    : P_search(x) propto pi_0(x) * (1 + A(x)) / (1 + B(x))
            #   simple_logodds : P_search(x) propto pi_0(x) * exp(A(x) - B(x))
            #   C_stop(x)      = P_search(x) * A(x) / (A(x) + 1)
            if self.cfg.posterior_mode == "simple_logodds":
                log_lr = mem.A - mem.B
            else:
                log_lr = np.log(np.maximum((1.0 + mem.A) / (1.0 + mem.B), 1e-8))
            log_p = np.log(np.clip(lm_prior, 1e-6, 1.0)) + log_lr
            log_p = np.where(valid, log_p, -1e9)
            w = np.where(valid, np.exp(np.clip(log_p - float(log_p.max()), -40.0, 0.0)), 0.0).astype(np.float32)
            total = float(w.sum())
            if total <= 1e-12:
                P_t = np.where(valid, 1.0 / max(int(valid.sum()), 1), 0.0).astype(np.float32)
            else:
                P_t = (w / total).astype(np.float32)
            if self.cfg.use_visual_stop_gate:
                conf_frac = (mem.A / (mem.A + 1.0)).astype(np.float32)
                P_conf = (P_t * conf_frac).astype(np.float32)
            else:
                P_conf = P_t.copy()
        else:
            a0 = self.a0
            # Josang projected probability & Bayes Factor (posterior odds / prior odds)
            p_proj = np.clip(V + a0 * U, 1e-6, 1.0 - 1e-6)
            odds_prior = a0 / (1.0 - a0)
            lr = (p_proj / (1.0 - p_proj)) / odds_prior  # == 1.0 exactly on unobserved cells (V=D=0, U=1)

            if self.cfg.posterior_mode == "sl_bayes":
                exponent = 1.0 - Diss
            elif self.cfg.posterior_mode == "sl_strength":
                # Strength-scaled variant using (1 - U) / U == (A + B) / 2 directly from U
                strength = np.maximum((1.0 - U) / np.maximum(U, 1e-4), 0.0)
                exponent = (1.0 - Diss) * strength
            else:
                raise ValueError(f"Unknown posterior_mode: {self.cfg.posterior_mode}")

            log_p = np.log(np.clip(lm_prior, 1e-6, 1.0)) + exponent * np.log(np.maximum(lr, 1e-8))
            log_p = np.where(valid, log_p, -1e9)
            w = np.where(valid, np.exp(np.clip(log_p - float(log_p.max()), -40.0, 0.0)), 0.0).astype(np.float32)
            total = float(w.sum())
            if total <= 1e-12:
                P_t = np.where(valid, 1.0 / max(int(valid.sum()), 1), 0.0).astype(np.float32)
            else:
                P_t = (w / total).astype(np.float32)

            # Confirmed fraction of P_proj = V + a0 * U, optionally guarded by (1 - Diss)
            if self.cfg.use_visual_stop_gate:
                conf_frac = V / np.maximum(V + a0 * U, 1e-8)
                if self.cfg.use_diss_stop:
                    conf_frac = conf_frac * (1.0 - Diss)
                P_conf = (P_t * conf_frac).astype(np.float32)
            else:
                P_conf = P_t.copy()

        disk_kern = self._get_disk_kernel(mem.cfg.resolution_m)
        J_stop = np.clip(
            cv2.filter2D(P_conf, ddepth=cv2.CV_32F, kernel=disk_kern, borderType=cv2.BORDER_CONSTANT),
            0.0,
            1.0,
        )
        return P_t, P_conf, J_stop, (V, D, U, Diss)

    def _select_best_stop(
        self,
        mem: EvidentialSpatialMemory,
        P_conf: np.ndarray,
        J_stop: np.ndarray,
    ) -> Tuple[float, float, float]:
        """Select optimal 20 m disk stopping point x* (posterior-weighted centroid inside best observed disk)."""
        obs_valid = mem.valid_scene_mask & mem.observed_mask
        if not obs_valid.any():
            r0, c0 = mem.H // 2, mem.W // 2
            return float(mem.grid_x[r0, c0]), float(mem.grid_y[r0, c0]), 0.0

        J_masked = np.where(obs_valid, J_stop, -1.0)
        flat = int(np.argmax(J_masked))
        r0, c0 = divmod(flat, mem.W)
        x0, y0 = float(mem.grid_x[r0, c0]), float(mem.grid_y[r0, c0])

        m_disk = ((mem.grid_x - x0) ** 2 + (mem.grid_y - y0) ** 2) <= (self.cfg.success_radius_m ** 2)
        w = np.where(m_disk & obs_valid, P_conf, 0.0)
        w_sum = float(w.sum())
        if w_sum > 1e-12:
            xc = float(np.sum(w * mem.grid_x) / w_sum)
            yc = float(np.sum(w * mem.grid_y) / w_sum)
            rc, cc = mem.world_to_rc(xc, yc)
            if obs_valid[rc, cc]:
                return xc, yc, float(J_stop[rc, cc])
        return x0, y0, float(J_stop[r0, c0])

    def _extract_candidates(
        self,
        mem: EvidentialSpatialMemory,
        density_map: np.ndarray,
        novelty: np.ndarray,
        cur_x: float,
        cur_y: float,
    ) -> List[Tuple[float, float, float]]:
        """Extract up to M non-overlapping high-value viewpoints via 50 m NMS."""
        ksize = max(1, int(round(self.cfg.fov_width_m / mem.cfg.resolution_m)))
        if ksize % 2 == 0:
            ksize += 1
        foot_sum = cv2.boxFilter(
            density_map.astype(np.float32),
            ddepth=cv2.CV_32F,
            ksize=(ksize, ksize),
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )
        dist_cur = np.sqrt((mem.grid_x - cur_x) ** 2 + (mem.grid_y - cur_y) ** 2)
        score = np.where(mem.valid_scene_mask & (dist_cur > self.cfg.arrival_tol_m), novelty * foot_sum, -1.0)

        cands: List[Tuple[float, float, float]] = []
        nms_r2 = (0.5 * self.cfg.fov_width_m) ** 2
        work = score.copy()
        for _ in range(self.cfg.max_candidates):
            flat_b = int(np.argmax(work))
            if float(work.flat[flat_b]) <= 1e-6:
                break
            rb, cb = divmod(flat_b, mem.W)
            vx, vy = float(mem.grid_x[rb, cb]), float(mem.grid_y[rb, cb])
            cands.append((vx, vy, float(novelty[rb, cb])))
            d2 = (mem.grid_x - vx) ** 2 + (mem.grid_y - vy) ** 2
            work[d2 <= nms_r2] = -1.0
        return cands

    def _expected_stop_spl(
        self,
        mem: EvidentialSpatialMemory,
        P_conf: np.ndarray,
        d0_grid: np.ndarray,
        x_stop: float,
        y_stop: float,
        L_end: float,
    ) -> float:
        m = ((mem.grid_x - x_stop) ** 2 + (mem.grid_y - y_stop) ** 2) <= (self.cfg.success_radius_m ** 2)
        d0_m = d0_grid[m]
        return float(np.sum(P_conf[m] * (d0_m / np.maximum(d0_m, L_end))))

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
        P_t, P_conf, J_stop, (V, D, U, Diss) = self.compute_spatial_belief(mem, lm_prior)
        has_obs = bool((mem.valid_scene_mask & mem.observed_mask).any())
        x_star, y_star, J_star = self._select_best_stop(mem, P_conf, J_stop)
        dist_to_star = math.hypot(x_star - cur_x, y_star - cur_y)
        steps_left = max(0, self.cfg.max_steps - steps_used)

        # 1. Exact discrete budget safeguard (+1 step for STOP)
        if has_obs:
            steps_to_star, plen_to_star = exact_discrete_flight_cost(cur_x, cur_y, cur_yaw, x_star, y_star, stop_dist_m=5.0)
            if steps_left <= steps_to_star + 1:
                if dist_to_star <= self.cfg.arrival_tol_m:
                    return {"decision": "STOP", "reason": "budget_stop", "target_xy": (x_star, y_star), "info": {"J_star": J_star}}
                return {"decision": "BUDGET_COMMIT", "reason": "budget_commit", "target_xy": (x_star, y_star), "info": {"J_star": J_star}}
        else:
            steps_to_star, plen_to_star = 0, 0.0

        novelty = self._compute_view_novelty(mem)

        # Candidate density: pure information gap pi_0*(U+Diss) for evidential_nbv; global P_t for lookahead/greedy
        if self.cfg.mode == "evidential_nbv":
            density = (lm_prior * (U + Diss)).astype(np.float32)
        else:
            density = P_t
        cands = self._extract_candidates(mem, density, novelty, cur_x, cur_y)

        if not cands:
            if dist_to_star <= self.cfg.arrival_tol_m:
                return {"decision": "STOP", "reason": "no_candidates_stop", "target_xy": (x_star, y_star), "info": {"J_star": J_star}}
            return {"decision": "APPROACH", "reason": "no_candidates_approach", "target_xy": (x_star, y_star), "info": {"J_star": J_star}}

        h_fov = mem.cfg.fov_half_m
        sx0, sy0 = start_xy
        d0_grid = np.maximum(np.sqrt((mem.grid_x - sx0) ** 2 + (mem.grid_y - sy0) ** 2), 1.0).astype(np.float32)

        # Baseline A: Greedy NBV with configurable stopping threshold
        if self.cfg.mode == "greedy_nbv":
            if has_obs and J_star >= self.cfg.greedy_stop_thresh:
                if dist_to_star <= self.cfg.arrival_tol_m:
                    return {"decision": "STOP", "reason": "greedy_stop", "target_xy": (x_star, y_star), "info": {"J_star": J_star}}
                return {"decision": "APPROACH", "reason": "greedy_approach", "target_xy": (x_star, y_star), "info": {"J_star": J_star}}
            best_sc, best_xy = -1.0, (cands[0][0], cands[0][1])
            for vx, vy, nov in cands:
                mask = (np.abs(mem.grid_x - vx) <= h_fov) & (np.abs(mem.grid_y - vy) <= h_fov)
                sc = (nov * float(P_t[mask].sum())) / (math.hypot(vx - cur_x, vy - cur_y) + self.cfg.fov_width_m)
                if sc > best_sc:
                    best_sc, best_xy = sc, (vx, vy)
            return {"decision": "EXPLORE", "reason": "greedy_nbv", "target_xy": best_xy, "info": {"J_star": J_star}}

        # Baseline B: Pure Evidential NBV (Paradigm 1: pi_0*(U+Diss) exploration + relative stopping)
        if self.cfg.mode == "evidential_nbv":
            P_unk = np.maximum(P_t - P_conf, 0.0)
            best_sc, best_xy, max_foot_unk = -1.0, (cands[0][0], cands[0][1]), 0.0
            for vx, vy, nov in cands:
                mask = (np.abs(mem.grid_x - vx) <= h_fov) & (np.abs(mem.grid_y - vy) <= h_fov)
                foot_info = nov * float(density[mask].sum())
                sc = foot_info / (math.hypot(vx - cur_x, vy - cur_y) + self.cfg.fov_width_m)
                if sc > best_sc:
                    best_sc, best_xy = sc, (vx, vy)
                max_foot_unk = max(max_foot_unk, nov * float(P_unk[mask].sum()))
            # Relative evidential stopping: stop when confirmed disk mass exceeds best remaining unexplored footprint
            if has_obs and J_star >= max_foot_unk and J_star > 0.05:
                if dist_to_star <= self.cfg.arrival_tol_m:
                    return {"decision": "STOP", "reason": "enbv_stop", "target_xy": (x_star, y_star), "info": {"J_star": J_star}}
                return {"decision": "APPROACH", "reason": "enbv_approach", "target_xy": (x_star, y_star), "info": {"J_star": J_star}}
            return {"decision": "EXPLORE", "reason": "enbv_explore", "target_xy": best_xy, "info": {"J_star": J_star}}

        # Main Method: Clean One-Step Expected-SPL Lookahead directly on the native 4 m grid
        # Evaluate STOP strictly at the actual stop pose: (cur_x, cur_y) if stopping in place, else (x*, y*)
        stop_in_place = dist_to_star <= self.cfg.arrival_tol_m
        if stop_in_place:
            q_stop = (
                self._expected_stop_spl(mem, P_conf, d0_grid, cur_x, cur_y, path_length)
                if (has_obs and steps_left >= 1)
                else 0.0
            )
        else:
            q_stop = (
                self._expected_stop_spl(mem, P_conf, d0_grid, x_star, y_star, path_length + plen_to_star)
                if (has_obs and (steps_to_star + 1) <= steps_left)
                else 0.0
            )

        disk_kern = self._get_disk_kernel(mem.cfg.resolution_m)
        obs_valid = mem.valid_scene_mask & mem.observed_mask
        best_action = -1
        best_val = q_stop if has_obs else -1.0
        best_exp_val = -1.0

        for k, (vx, vy, nov_k) in enumerate(cands):
            if nov_k <= 1e-3:
                continue
            s_k, plen_k, arr_x, arr_y, arr_yaw = exact_discrete_flight_cost_full(
                cur_x, cur_y, cur_yaw, vx, vy, stop_dist_m=self.cfg.arrival_tol_m
            )
            rem_after_k = steps_left - s_k
            if rem_after_k <= 0:
                continue

            # Center lookahead FOV strictly at actual controller arrival pose (arr_x, arr_y)
            mask_k = (np.abs(mem.grid_x - arr_x) <= h_fov) & (np.abs(mem.grid_y - arr_y) <= h_fov)
            r_arr, c_arr = mem.world_to_rc(arr_x, arr_y)
            nov_arr = float(novelty[r_arr, c_arr])
            if nov_arr <= 1e-3:
                continue
            eff_det = min(0.95, self.cfg.p_loc * nov_arr)
            p_hit_cells = eff_det * P_t[mask_k]
            p_hit = float(np.clip(p_hit_cells.sum(), 0.0, 0.99))
            if p_hit <= 1e-6:
                continue

            # Hit branch: credit SPL ONLY to cells reachable within remaining discrete budget (+1 STOP)
            d0_k = d0_grid[mask_k]
            hit_need = min_steps_to_reach_disk(
                arr_x, arr_y, arr_yaw,
                mem.grid_x[mask_k], mem.grid_y[mask_k],
                radius_m=self.cfg.success_radius_m,
                step_dist_m=self.cfg.step_dist_m,
                turn_deg=30.0,
            )
            hit_eff_cells = np.where(hit_need <= rem_after_k, p_hit_cells, 0.0)
            d_in_fov = np.sqrt((mem.grid_x[mask_k] - arr_x) ** 2 + (mem.grid_y[mask_k] - arr_y) ** 2).astype(np.float32)
            hit_spl = float(np.sum(hit_eff_cells * (d0_k / np.maximum(d0_k, path_length + plen_k + d_in_fov))))

            # Miss branch: rule out FOV(v_k), renormalize belief, and check EXACT discrete return steps (+1 STOP)
            P_conf_miss = P_conf.copy()
            P_conf_miss[mask_k] *= (1.0 - eff_det)
            z_miss = float(1.0 - p_hit)
            if z_miss > 1e-8:
                P_conf_miss /= z_miss

            J_miss = cv2.filter2D(P_conf_miss, ddepth=cv2.CV_32F, kernel=disk_kern, borderType=cv2.BORDER_CONSTANT)
            if obs_valid.any():
                flat_m = int(np.argmax(np.where(obs_valid, J_miss, -1.0)))
                rm, cm = divmod(flat_m, mem.W)
                xm, ym = float(mem.grid_x[rm, cm]), float(mem.grid_y[rm, cm])
                ret_s_m, ret_plen_m = exact_discrete_flight_cost(arr_x, arr_y, arr_yaw, xm, ym, stop_dist_m=5.0)
                if (ret_s_m + 1) <= rem_after_k:
                    v_miss = self._expected_stop_spl(mem, P_conf_miss, d0_grid, xm, ym, path_length + plen_k + ret_plen_m)
                else:
                    v_miss = 0.0
            else:
                v_miss = 0.0

            q_k = hit_spl + (1.0 - p_hit) * v_miss
            if q_k > best_exp_val:
                best_exp_val = q_k
            if q_k > best_val:
                best_val = q_k
                best_action = k

        info = {"x_star": x_star, "y_star": y_star, "J_star": J_star, "q_stop": q_stop, "q_best_exp": best_exp_val}
        if best_action < 0 and has_obs:
            if stop_in_place:
                return {"decision": "STOP", "reason": "clean_voi_stop", "target_xy": (cur_x, cur_y), "info": info}
            return {"decision": "APPROACH", "reason": "clean_voi_approach", "target_xy": (x_star, y_star), "info": info}

        if best_action < 0:
            best_action = 0
        tx, ty, _ = cands[best_action]

        # Guard: if taking an exploration stride leaves insufficient exact discrete steps to return to x* and STOP, commit now
        if has_obs:
            dx_t, dy_t = tx - cur_x, ty - cur_y
            d_t = math.hypot(dx_t, dy_t)
            frac = min(1.0, self.cfg.obs_stride_m / max(d_t, 1e-6))
            nx, ny = cur_x + frac * dx_t, cur_y + frac * dy_t
            stride_s, _, ax, ay, ayaw = exact_discrete_flight_cost_full(cur_x, cur_y, cur_yaw, nx, ny, stop_dist_m=5.0)
            ret_s, _ = exact_discrete_flight_cost(ax, ay, ayaw, x_star, y_star, stop_dist_m=5.0)
            if steps_left - stride_s <= ret_s + 1:
                if stop_in_place:
                    return {"decision": "STOP", "reason": "budget_stop", "target_xy": (cur_x, cur_y), "info": info}
                return {"decision": "BUDGET_COMMIT", "reason": "budget_commit", "target_xy": (x_star, y_star), "info": info}

        return {"decision": "EXPLORE", "reason": "clean_voi_explore", "target_xy": (tx, ty), "info": info}
