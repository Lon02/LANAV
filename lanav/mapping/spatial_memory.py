"""
Module 2: Correlation- & Conflict-Aware Evidential Field Memory (CC-EFF).

100% training-free, zero magic hyperparameters.
Global 2D grid (4 m resolution) stores only two non-negative evidence fields per cell:
  - A(x): accumulated positive (target) evidence
  - B(x): accumulated negative (background) evidence
together with the list of past camera centers {c_1, ..., c_{t-1}} for exact physical FOV-IoU.

From (A, B) alone, four orthogonal Subjective Logic fields are obtained in closed form (kappa = 2):
  - Belief     V = A / S
  - Disbelief  D = B / S
  - Vacuity    U = 2 / S                    (lack of evidence; V + D + U == 1)
  - Dissonance Diss = 2 * min(V, D)         (exact binary Josang 2018 dissonance)

Per-frame update on in-FOV cells (two zero-hyperparameter factors):
  1) Exact physical FOV overlap correlation:
       rho_t(x) = max_{k < t : x in FOV_k} IoU(FOV(c_t), FOV(c_k)) in [0, 1]
  2) Exact DBF (AISTATS 2025) Degree of Conflict:
       c_t(x) = |p_{t-1}(x) - p_t(x)| * (1 - u_{t-1}(x)) * (1 - u_t(x)) in [0, 1]
  3) Unified closed-form update:
       A_t(x) = (1 - rho_t(x) / 2) * (1 - c_t(x)) * (A_{t-1}(x) + alpha_t(x))
       B_t(x) = (1 - rho_t(x) / 2) * (1 - c_t(x)) * (B_{t-1}(x) + beta_t(x))

Built-in ablation modes (zero extra parameters):
  - "full"        : Correlation de-duplication (1 - rho/2) + DBF conflict discounting (1 - c)
  - "full_v2"       : Incoming-only correlation discounting (tilde = (1-rho)*obs) + DBF conflict discounting (strictly idempotent on exact revisits)
  - "no_conflict_v2": Matched de-duplication only for full_v2: E_t = E_{t-1} + (1 - rho) * obs (c = 0)
  - "no_conflict"   : Overlap de-duplication only for full (c = 0)
  - "no_dedup"    : DBF conflict discounting only (rho = 0)
  - "overwrite"   : Single-frame memoryless overwrite (replaces previous evidence on in-FOV cells)
  - "bki_sum"     : Standard additive Bayesian / BKI accumulation (rho = 0, c = 0; EvSemMap)
  - "dempster"    : Classic Dempster's rule of combination (EvSemMap DST baseline)
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class MemoryConfig:
    resolution_m: float = 4.0   # Global grid cell size (matches Module 1's 3.125 m local grid)
    fov_half_m: float = 50.0    # Physical camera footprint half-width at h = 50 m (100 m x 100 m)
    kappa: float = 2.0          # Uniform Beta(1, 1) prior weight (mathematical constant)
    mode: str = "full"          # full | full_v2 | no_conflict | no_dedup | bki_sum | dempster | overwrite


class EvidentialSpatialMemory:
    """Minimal, zero-hyperparameter global evidential spatial memory."""

    VALID_MODES = ("full", "full_v2", "no_conflict_v2", "no_conflict", "no_dedup", "bki_sum", "dempster", "overwrite")

    def __init__(
        self,
        bounds: Tuple[float, float, float, float],  # (xmin, xmax, ymin, ymax)
        cfg: Optional[MemoryConfig] = None,
    ):
        self.cfg = cfg if cfg is not None else MemoryConfig()
        if self.cfg.mode not in self.VALID_MODES:
            raise ValueError(f"Unknown MemoryConfig.mode={self.cfg.mode!r}; expected one of {self.VALID_MODES}")
        self.xmin, self.xmax, self.ymin, self.ymax = bounds
        res = self.cfg.resolution_m

        self.W = max(8, int(math.ceil((self.xmax - self.xmin) / res)))
        self.H = max(8, int(math.ceil((self.ymax - self.ymin) / res)))

        # Grid cell centers: row 0 = North (ymax), col 0 = West (xmin)
        xs = self.xmin + (np.arange(self.W, dtype=np.float32) + 0.5) * res
        ys = self.ymax - (np.arange(self.H, dtype=np.float32) + 0.5) * res
        self.grid_x, self.grid_y = np.meshgrid(xs, ys)  # (H, W)

        # Minimal evidential state: ONLY (A, B) + observed/valid masks + past camera centers
        self.A = np.zeros((self.H, self.W), dtype=np.float32)
        self.B = np.zeros((self.H, self.W), dtype=np.float32)
        self.observed_mask = np.zeros((self.H, self.W), dtype=bool)
        self.valid_scene_mask = np.ones((self.H, self.W), dtype=bool)
        self.view_centers: List[Tuple[float, float]] = []

    def world_to_rc(self, x: float, y: float) -> Tuple[int, int]:
        res = self.cfg.resolution_m
        c = int(np.clip(math.floor((x - self.xmin) / res), 0, self.W - 1))
        r = int(np.clip(math.floor((self.ymax - y) / res), 0, self.H - 1))
        return r, c

    def rc_to_world(self, r: int, c: int) -> Tuple[float, float]:
        return float(self.grid_x[r, c]), float(self.grid_y[r, c])

    def get_fields(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (V, D, U, Diss) directly from (A, B) in closed form."""
        S = self.A + self.B + self.cfg.kappa
        V = self.A / S
        D = self.B / S
        U = self.cfg.kappa / S
        Diss = 2.0 * np.minimum(V, D)
        return V, D, U, Diss

    def _project_local_to_slice(
        self,
        local_arr: np.ndarray,
        cx: float,
        cy: float,
        r0: int,
        r1: int,
        c0: int,
        c1: int,
    ) -> np.ndarray:
        """Bilinear projection from local (G x G) grid onto global slice [r0:r1, c0:c1]."""
        G = local_arr.shape[0]
        h = self.cfg.fov_half_m
        gx = self.grid_x[r0:r1, c0:c1]
        gy = self.grid_y[r0:r1, c0:c1]
        u = ((gx - (cx - h)) / (2.0 * h)) * G - 0.5
        v = (((cy + h) - gy) / (2.0 * h)) * G - 0.5
        return cv2.remap(
            local_arr.astype(np.float32),
            u.astype(np.float32),
            v.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )

    def _compute_fov_iou_rho(
        self,
        gx: np.ndarray,
        gy: np.ndarray,
        cx: float,
        cy: float,
    ) -> np.ndarray:
        """Exact per-cell max physical FOV-IoU against all prior frames covering that cell."""
        rho = np.zeros_like(gx, dtype=np.float32)
        if not self.view_centers:
            return rho
        h = self.cfg.fov_half_m
        side = 2.0 * h
        area = side * side
        for px, py in self.view_centers:
            ox = side - abs(cx - px)
            oy = side - abs(cy - py)
            if ox <= 0.0 or oy <= 0.0:
                continue
            inter = ox * oy
            iou = float(inter / (2.0 * area - inter))
            in_prev = (np.abs(gx - px) <= h) & (np.abs(gy - py) <= h)
            rho = np.where(in_prev, np.maximum(rho, iou), rho)
        return rho

    def update(
        self,
        cx: float,
        cy: float,
        alpha_local: np.ndarray,
        beta_local: np.ndarray,
        valid_pixel_local: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Fuse one local Module 1 frame (alpha_local, beta_local) taken at UAV pose (cx, cy)."""
        if not (np.all(np.isfinite(alpha_local)) and np.all(np.isfinite(beta_local))):
            raise ValueError("Non-finite alpha_local or beta_local passed to EvidentialSpatialMemory.update")
        if valid_pixel_local is not None and not np.all(np.isfinite(valid_pixel_local)):
            raise ValueError("Non-finite valid_pixel_local passed to EvidentialSpatialMemory.update")

        h = self.cfg.fov_half_m
        res = self.cfg.resolution_m
        c0 = max(0, int(math.floor((cx - h - self.xmin) / res)))
        c1 = min(self.W, int(math.ceil((cx + h - self.xmin) / res)))
        r0 = max(0, int(math.floor((self.ymax - (cy + h)) / res)))
        r1 = min(self.H, int(math.ceil((self.ymax - (cy - h)) / res)))
        if r1 <= r0 or c1 <= c0:
            # Do NOT record completely out-of-bounds frames in view_centers
            return {"updated_cells": 0, "mean_rho": 0.0, "mean_conflict": 0.0}

        gx = self.grid_x[r0:r1, c0:c1]
        gy = self.grid_y[r0:r1, c0:c1]
        active = (np.abs(gx - cx) <= h) & (np.abs(gy - cy) <= h)

        if valid_pixel_local is not None:
            eta = np.clip(self._project_local_to_slice(valid_pixel_local, cx, cy, r0, r1, c0, c1), 0.0, 1.0)
            valid_px = eta >= 0.1
            # Avoid permanently masking valid rim cells caused by cv2.remap BORDER_CONSTANT=0.0:
            # only mark interior unobserved void cells invalid, and restore validity whenever observed valid.
            inner_fov = (np.abs(gx - cx) <= max(0.0, h - res)) & (np.abs(gy - cy) <= max(0.0, h - res))
            obs_slice = self.observed_mask[r0:r1, c0:c1]
            v_slice = self.valid_scene_mask[r0:r1, c0:c1]
            v_slice = np.where(active & valid_px, True, v_slice)
            v_slice = np.where(inner_fov & (~valid_px) & (~obs_slice), False, v_slice)
            self.valid_scene_mask[r0:r1, c0:c1] = v_slice
            active = active & valid_px

        if not active.any():
            # Do NOT record all-invalid frames in view_centers (prevents corrupting FOV-IoU for later valid views)
            return {"updated_cells": 0, "mean_rho": 0.0, "mean_conflict": 0.0}

        a_obs = np.maximum(self._project_local_to_slice(alpha_local, cx, cy, r0, r1, c0, c1), 0.0)
        b_obs = np.maximum(self._project_local_to_slice(beta_local, cx, cy, r0, r1, c0, c1), 0.0)

        A_old = self.A[r0:r1, c0:c1]
        B_old = self.B[r0:r1, c0:c1]
        kap = self.cfg.kappa
        mode = self.cfg.mode

        if mode == "overwrite":
            A_next = a_obs
            B_next = b_obs
            mean_rho, mean_c = 0.0, 0.0

        elif mode == "bki_sum":
            A_next = A_old + a_obs
            B_next = B_old + b_obs
            mean_rho, mean_c = 0.0, 0.0

        elif mode == "dempster":
            S1 = A_old + B_old + kap
            v1, d1, u1 = A_old / S1, B_old / S1, kap / S1
            S2 = a_obs + b_obs + kap
            v2, d2, u2 = a_obs / S2, b_obs / S2, kap / S2
            conf = v1 * d2 + d1 * v2
            norm = np.clip(1.0 - conf, 1e-6, 1.0)
            v_f = (v1 * v2 + v1 * u2 + v2 * u1) / norm
            d_f = (d1 * d2 + d1 * u2 + d2 * u1) / norm
            # Lower floor 1e-6 prevents float32 division-by-zero overflow under repeated high-confidence views
            u_f = np.clip((u1 * u2) / norm, 1e-6, 1.0)
            A_next = kap * v_f / u_f
            B_next = kap * d_f / u_f
            mean_rho = 0.0
            mean_c = float(conf[active].mean())

        elif mode == "no_conflict_v2":
            # Matched de-duplication-only control for full_v2: E_t = E_{t-1} + (1 - rho_t) * e_t
            rho = np.where(self.observed_mask[r0:r1, c0:c1], self._compute_fov_iou_rho(gx, gy, cx, cy), 0.0)
            A_next = A_old + (1.0 - rho) * a_obs
            B_next = B_old + (1.0 - rho) * b_obs
            mean_rho = float(rho[active].mean())
            mean_c = 0.0

        elif mode == "full_v2":
            # Candidate Formula B (strictly idempotent & monotonic for all t >= 1):
            #   Step 1: Discount only redundant incoming evidence by exact physical FOV-IoU:
            #           a_eff = (1 - rho) * a_obs,  b_eff = (1 - rho) * b_obs
            #   Step 2: Compute DBF conflict c_t using de-duplicated incoming observation (a_eff, b_eff)
            #           (so rho=1 => a_eff=b_eff=0 => u2=1 => c_t=0 => exact no-op for all t >= 1!)
            #   Step 3: Conflict-discounted fusion:
            #           A_next = (1 - c_t) * (A_old + a_eff),  B_next = (1 - c_t) * (B_old + b_eff)
            rho = np.where(self.observed_mask[r0:r1, c0:c1], self._compute_fov_iou_rho(gx, gy, cx, cy), 0.0)
            a_eff = (1.0 - rho) * a_obs
            b_eff = (1.0 - rho) * b_obs
            S1 = A_old + B_old + kap
            p1, u1 = (A_old + 1.0) / S1, kap / S1
            S2 = a_eff + b_eff + kap
            p2, u2 = (a_eff + 1.0) / S2, kap / S2
            c_t = np.abs(p1 - p2) * (1.0 - u1) * (1.0 - u2)
            A_next = (1.0 - c_t) * (A_old + a_eff)
            B_next = (1.0 - c_t) * (B_old + b_eff)
            mean_rho = float(rho[active].mean())
            mean_c = float(c_t[active].mean())

        else:
            # 1) Exact physical FOV-IoU overlap correlation rho_t in [0, 1]
            if mode == "no_dedup":
                rho = np.zeros_like(a_obs)
            else:
                rho = np.where(self.observed_mask[r0:r1, c0:c1], self._compute_fov_iou_rho(gx, gy, cx, cy), 0.0)

            # 2) Exact DBF (AISTATS 2025) Degree of Conflict c_t in [0, 1]
            if mode == "no_conflict":
                c_t = np.zeros_like(a_obs)
            else:
                S1 = A_old + B_old + kap
                p1, u1 = (A_old + 1.0) / S1, kap / S1
                S2 = a_obs + b_obs + kap
                p2, u2 = (a_obs + 1.0) / S2, kap / S2
                c_t = np.abs(p1 - p2) * (1.0 - u1) * (1.0 - u2)

            # 3) Unified closed-form correlation- & conflict-aware update (0 hyperparameters)
            scale = (1.0 - 0.5 * rho) * (1.0 - c_t)
            A_next = scale * (A_old + a_obs)
            B_next = scale * (B_old + b_obs)
            mean_rho = float(rho[active].mean())
            mean_c = float(c_t[active].mean())

        self.A[r0:r1, c0:c1] = np.where(active, A_next, A_old)
        self.B[r0:r1, c0:c1] = np.where(active, B_next, B_old)
        self.observed_mask[r0:r1, c0:c1] |= active
        self.view_centers.append((float(cx), float(cy)))

        return {
            "updated_cells": int(active.sum()),
            "mean_rho": mean_rho,
            "mean_conflict": mean_c,
        }
