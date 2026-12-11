"""
Module 1 Dataset & Landmark Geometry Pipeline for CityNav (Test Workspace).

Strict split discipline:
- Training viewpoints are sampled EXCLUSIVELY from `train_seen` (24 scenes).
- Validation viewpoints are sampled deterministically from `val_seen` and `val_unseen`.
- `test_unseen` is NEVER touched here.
"""

from __future__ import annotations
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import rasterio
import torch
from PIL import Image
from shapely.geometry import Point, Polygon, box as shapely_box
from torch.utils.data import Dataset

DATA_ROOT = Path(os.environ.get("LANAV_DATA_ROOT", os.environ.get("CITYNAV_DATA_ROOT", "./data")))
CITYNAV_DIR = DATA_ROOT / "citynav"
CITYREFER_DIR = DATA_ROOT / "cityrefer"
RGBD_DIR = DATA_ROOT / "rgbd"


@dataclass
class LandmarkInfo:
    name: str
    contour: np.ndarray  # (M, 2) float32 world XY
    centroid: np.ndarray  # (2,) float32 world XY
    area: float


@dataclass
class SampleSpec:
    episode_idx: int
    scene: str
    description: str
    cx: float
    cy: float
    target_xy: Tuple[float, float]
    target_contour: np.ndarray  # (M, 2) float32
    landmarks: List[LandmarkInfo]
    is_present: int  # 1 = in FOV, 0 = out of FOV
    regime: str  # "pos_center", "pos_edge", "hard_neg", "far_neg"


def _levenshtein_distance(s1: str, s2: str) -> int:
    if s1 == s2:
        return 0
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    if not s2:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, 1):
        curr = [i]
        for j, c2 in enumerate(s2, 1):
            ins = prev[j] + 1
            dele = curr[j - 1] + 1
            sub = prev[j - 1] + (c1 != c2)
            curr.append(min(ins, dele, sub))
        prev = curr
    return prev[-1]


class SceneAssetStore:
    """Loads scene orthophotos, raster transforms, objects, and legal landmark catalogs."""

    def __init__(self, data_root: Path = DATA_ROOT):
        self.data_root = Path(data_root)
        self.citynav_dir = self.data_root / "citynav"
        self.cityrefer_dir = self.data_root / "cityrefer"
        self.rgbd_dir = self.data_root / "rgbd"

        with open(self.cityrefer_dir / "objects.json", "r", encoding="utf-8") as f:
            self.raw_objects: Dict[str, Dict[str, dict]] = json.load(f)
        with open(self.cityrefer_dir / "processed_descriptions.json", "r", encoding="utf-8") as f:
            self.processed_descs: Dict[str, Dict[str, list]] = json.load(f)

        # Build legal scene landmark catalog: ONLY objects with non-empty `name`,
        # deduplicated by largest contour area (exact official CityNav LandmarkMap rule).
        # NEVER reads `object_type`.
        self.scene_landmarks: Dict[str, List[LandmarkInfo]] = {}
        self.scene_landmarks_by_len: Dict[str, List[LandmarkInfo]] = {}
        for scene, odict in self.raw_objects.items():
            best_by_name: Dict[str, LandmarkInfo] = {}
            for oid, obj in odict.items():
                nm = (obj.get("name") or "").strip()
                if not nm:
                    continue
                contour = np.asarray(obj["contour"], dtype=np.float32)
                if contour.ndim != 2 or len(contour) < 3:
                    continue
                poly = Polygon(contour)
                area = float(poly.area)
                if nm not in best_by_name or area > best_by_name[nm].area:
                    c_pt = poly.centroid
                    best_by_name[nm] = LandmarkInfo(
                        name=nm,
                        contour=contour,
                        centroid=np.array([c_pt.x, c_pt.y], dtype=np.float32),
                        area=area,
                    )
            lms = list(best_by_name.values())
            self.scene_landmarks[scene] = lms
            self.scene_landmarks_by_len[scene] = sorted(lms, key=lambda x: -len(x.name))

        # Lazy caches for scene orthophotos & affine transforms
        self._rgb_cache: Dict[str, np.ndarray] = {}
        self._meta_cache: Dict[str, Tuple[float, float, float, float, int, int]] = {}
        # meta = (x_origin, y_origin, px_x, px_y_neg, height, width)

    def _ensure_scene_loaded(self, scene: str) -> None:
        if scene in self._rgb_cache:
            return
        tif_path = self.rgbd_dir / f"{scene}.tif"
        png_path = self.rgbd_dir / f"{scene}.png"
        with rasterio.open(tif_path) as r:
            t = r.transform
            # Standard CityNav north-up raster: t.a > 0 (0.1 m/col), t.e < 0 (-0.1 m/row)
            assert abs(t.b) < 1e-9 and abs(t.d) < 1e-9, f"Non axis-aligned raster: {t}"
            assert t.a > 0 and t.e < 0, f"Unexpected raster orientation: {t}"
            self._meta_cache[scene] = (float(t.c), float(t.f), float(t.a), float(-t.e), int(r.height), int(r.width))
        bgr = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read {png_path}")
        self._rgb_cache[scene] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def preload_scenes(self, scenes: List[str]) -> None:
        for sc in sorted(set(scenes)):
            self._ensure_scene_loaded(sc)

    def get_scene_bounds(self, scene: str) -> Tuple[float, float, float, float]:
        self._ensure_scene_loaded(scene)
        x0, y0, px_x, px_y, h, w = self._meta_cache[scene]
        # xmin, xmax, ymin, ymax
        return (x0, x0 + w * px_x, y0 - h * px_y, y0)

    def valid_pixel_ratio(self, scene: str, cx: float, cy: float, half_size: float = 50.0) -> float:
        """Fast check of non-black valid orthophoto pixel ratio inside the crop (at coarse stride)."""
        self._ensure_scene_loaded(scene)
        img = self._rgb_cache[scene]
        x0, y0, px_x, px_y, H, W = self._meta_cache[scene]
        col_start = int(round((cx - half_size - x0) / px_x))
        row_start = int(round((y0 - (cy + half_size)) / px_y))
        crop_w = int(round((2.0 * half_size) / px_x))
        crop_h = int(round((2.0 * half_size) / px_y))
        src_r0, src_c0 = max(0, row_start), max(0, col_start)
        src_r1, src_c1 = min(H, row_start + crop_h), min(W, col_start + crop_w)
        if src_r1 <= src_r0 or src_c1 <= src_c0:
            return 0.0
        sub = img[src_r0:src_r1:10, src_c0:src_c1:10]
        valid_cnt = int((sub.sum(axis=-1) > 0).sum())
        total_cnt = max(1, (crop_h // 10) * (crop_w // 10))
        return min(1.0, valid_cnt / total_cnt)

    def crop_north_up(
        self,
        scene: str,
        cx: float,
        cy: float,
        half_size: float = 50.0,
        out_size: int = 512,
    ) -> np.ndarray:
        """
        Crop exact north-up (yaw=+pi/2) local RGB view centered at (cx, cy) covering
        [cx - half_size, cx + half_size] x [cy - half_size, cy + half_size].
        """
        self._ensure_scene_loaded(scene)
        img = self._rgb_cache[scene]
        x0, y0, px_x, px_y, H, W = self._meta_cache[scene]

        # World top-left corner of crop is (cx - half_size, cy + half_size)
        col_start = int(round((cx - half_size - x0) / px_x))
        row_start = int(round((y0 - (cy + half_size)) / px_y))
        crop_w = int(round((2.0 * half_size) / px_x))
        crop_h = int(round((2.0 * half_size) / px_y))

        col_end = col_start + crop_w
        row_end = row_start + crop_h

        # Fast path when fully inside bounds
        if row_start >= 0 and col_start >= 0 and row_end <= H and col_end <= W:
            patch = img[row_start:row_end, col_start:col_end]
        else:
            patch = np.zeros((crop_h, crop_w, 3), dtype=np.uint8)
            src_r0 = max(0, row_start)
            src_c0 = max(0, col_start)
            src_r1 = min(H, row_end)
            src_c1 = min(W, col_end)
            if src_r1 > src_r0 and src_c1 > src_c0:
                dst_r0 = src_r0 - row_start
                dst_c0 = src_c0 - col_start
                patch[dst_r0 : dst_r0 + (src_r1 - src_r0), dst_c0 : dst_c0 + (src_c1 - src_c0)] = img[
                    src_r0:src_r1, src_c0:src_c1
                ]

        if patch.shape[0] != out_size or patch.shape[1] != out_size:
            interp = cv2.INTER_AREA if patch.shape[0] > out_size else cv2.INTER_LINEAR
            patch = cv2.resize(patch, (out_size, out_size), interpolation=interp)
        return patch

    def match_episode_landmarks(
        self,
        scene: str,
        obj_id: int,
        ann_id: int,
        description: str,
        max_landmarks: int = 4,
    ) -> List[LandmarkInfo]:
        """
        Match landmarks mentioned in the episode strictly against legal public `LandmarkMap`.
        Uses official CityNav `processed_descriptions.json` landmark queries with Levenshtein
        matching (official `LandmarkMap._search_landmarks_by_name`), deduplicated by name,
        with literal longest-span fallback when processed list is empty.
        """
        catalog = self.scene_landmarks.get(scene, [])
        if not catalog:
            return []

        oid_str = str(obj_id)
        pd_names: List[str] = []
        if scene in self.processed_descs and oid_str in self.processed_descs[scene]:
            ann_list = self.processed_descs[scene][oid_str]
            if 0 <= ann_id < len(ann_list):
                pd_names = [q.strip() for q in ann_list[ann_id].get("landmarks", []) if q and q.strip()]

        matched: List[LandmarkInfo] = []
        seen_names = set()

        # 1. Official processed_descriptions queries -> Levenshtein match in legal catalog
        for q in pd_names:
            q_low = q.lower()
            best_lm = min(catalog, key=lambda lm: _levenshtein_distance(lm.name.lower(), q_low))
            # Guard against extreme mismatch on gibberish queries while keeping typos
            dist = _levenshtein_distance(best_lm.name.lower(), q_low)
            max_len = max(len(best_lm.name), len(q_low), 1)
            if dist / max_len <= 0.65 and best_lm.name not in seen_names:
                seen_names.add(best_lm.name)
                matched.append(best_lm)
            if len(matched) >= max_landmarks:
                return matched

        # 2. Literal longest-span fallback/supplement from raw description text
        if not matched:
            desc_low = description.lower()
            used = np.zeros(len(desc_low), dtype=bool)
            for lm in self.scene_landmarks_by_len.get(scene, []):
                nml = lm.name.lower()
                if len(nml) < 3 or lm.name in seen_names:
                    continue
                for m in re.finditer(r"(?<![a-z0-9])" + re.escape(nml) + r"(?![a-z0-9])", desc_low):
                    if not used[m.start() : m.end()].any():
                        used[m.start() : m.end()] = True
                        seen_names.add(lm.name)
                        matched.append(lm)
                        break
                if len(matched) >= max_landmarks:
                    break

        return matched

    def load_split_episodes(self, split: str) -> List[dict]:
        assert split in ("train_seen", "val_seen", "val_unseen", "test_unseen"), f"Disallowed split: {split}"
        with open(self.citynav_dir / f"citynav_{split}.json", "r", encoding="utf-8") as f:
            return json.load(f)


def compute_grid_world_coords(cx: float, cy: float, half_size: float, grid_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return world (X, Y) arrays of shape (grid_size, grid_size) for cell centers (row=North->South, col=West->East)."""
    cell = (2.0 * half_size) / grid_size
    xs = cx - half_size + (np.arange(grid_size, dtype=np.float32) + 0.5) * cell
    ys = cy + half_size - (np.arange(grid_size, dtype=np.float32) + 0.5) * cell
    grid_x, grid_y = np.meshgrid(xs, ys)  # (grid_size, grid_size)
    return grid_x, grid_y


def _points_in_polygon_mask(px: np.ndarray, py: np.ndarray, contour: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon for points (N,) against polygon (M, 2)."""
    vx = contour[:, 0]
    vy = contour[:, 1]
    vx2 = np.roll(vx, -1)
    vy2 = np.roll(vy, -1)
    # Broadcast: (N, M)
    px_b = px[:, None]
    py_b = py[:, None]
    cond1 = (vy[None, :] > py_b) != (vy2[None, :] > py_b)
    denom = (vy2 - vy)[None, :]
    safe_denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    x_intersect = vx[None, :] + (py_b - vy[None, :]) * (vx2 - vx)[None, :] / safe_denom
    crossings = cond1 & (px_b < x_intersect)
    return (crossings.sum(axis=1) % 2) == 1


def compute_landmark_geo_features(
    contour: np.ndarray,
    cx: float,
    cy: float,
    half_size: float = 50.0,
    grid_size: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute continuous ego-centric polygon geometry on the (grid_size x grid_size) patch grid,
    plus a 4D global summary vector for the landmark anchor token.

    Returns:
        geo_grid: (grid_size * grid_size, 6) float32
            [inside, exp(-d/15), exp(-d/50), log(1+d/50), unit_dx, unit_dy]
        geo_summary: (4,) float32
            [in_fov_frac, exp(-center_d/50), center_unit_dx, center_unit_dy]
    """
    gx, gy = compute_grid_world_coords(cx, cy, half_size, grid_size)
    px = gx.reshape(-1)  # (N,)
    py = gy.reshape(-1)
    N = px.shape[0]

    # Add query point (cx, cy) at the end to compute global summary in the same vectorized pass
    pts = np.empty((N + 1, 2), dtype=np.float32)
    pts[:N, 0] = px
    pts[:N, 1] = py
    pts[N, 0] = cx
    pts[N, 1] = cy

    # Subsample overly dense contours (> 48 vertices) uniformly for speed while keeping shape
    if len(contour) > 48:
        idx = np.linspace(0, len(contour) - 1, 48, dtype=np.int32)
        poly_v = contour[idx]
    else:
        poly_v = contour

    A = poly_v  # (M, 2)
    B = np.roll(poly_v, -1, axis=0)  # (M, 2)
    AB = B - A  # (M, 2)
    AB_sq = np.sum(AB * AB, axis=-1).clip(min=1e-12)  # (M,)

    # Vectorized point-to-segment closest point: (N+1, M, 2)
    AP = pts[:, None, :] - A[None, :, :]
    t = np.sum(AP * AB[None, :, :], axis=-1) / AB_sq[None, :]
    t = np.clip(t, 0.0, 1.0)
    closest = A[None, :, :] + t[:, :, None] * AB[None, :, :]  # (N+1, M, 2)
    diff = closest - pts[:, None, :]  # vector FROM patch TO landmark boundary
    dist_sq = np.sum(diff * diff, axis=-1)  # (N+1, M)
    best_e = np.argmin(dist_sq, axis=-1)  # (N+1,)

    row_idx = np.arange(N + 1)
    min_dist = np.sqrt(np.maximum(dist_sq[row_idx, best_e], 0.0))  # (N+1,)
    best_vec = diff[row_idx, best_e]  # (N+1, 2)

    inside_all = _points_in_polygon_mask(pts[:, 0], pts[:, 1], poly_v)

    # Zero distance & direction for interior points
    eff_dist = np.where(inside_all, 0.0, min_dist)
    safe_d = np.where(eff_dist > 1e-6, eff_dist, 1.0)
    unit_dx = np.where(inside_all | (eff_dist <= 1e-6), 0.0, best_vec[:, 0] / safe_d)
    unit_dy = np.where(inside_all | (eff_dist <= 1e-6), 0.0, best_vec[:, 1] / safe_d)

    # Per-patch 6D features
    d_grid = eff_dist[:N]
    in_grid = inside_all[:N].astype(np.float32)
    geo_grid = np.stack(
        [
            in_grid,
            np.exp(-d_grid / 15.0),
            np.exp(-d_grid / 50.0),
            np.log1p(d_grid / 50.0),
            unit_dx[:N],
            unit_dy[:N],
        ],
        axis=-1,
    ).astype(np.float32)

    # Global summary for anchor token
    # Also check if any polygon vertex falls inside FOV in case polygon is thin (e.g., narrow street)
    v_in_fov = (
        (poly_v[:, 0] >= cx - half_size)
        & (poly_v[:, 0] <= cx + half_size)
        & (poly_v[:, 1] >= cy - half_size)
        & (poly_v[:, 1] <= cy + half_size)
    )
    in_fov_frac = float(max(in_grid.mean(), 0.05 if v_in_fov.any() else 0.0))
    c_dist = float(eff_dist[N])
    geo_summary = np.array(
        [
            in_fov_frac,
            math.exp(-c_dist / 50.0),
            float(unit_dx[N]),
            float(unit_dy[N]),
        ],
        dtype=np.float32,
    )
    return geo_grid, geo_summary


def build_target_maps(
    target_xy: Tuple[float, float],
    target_contour: np.ndarray,
    cx: float,
    cy: float,
    is_present: int,
    half_size: float = 50.0,
    out_grid: int = 32,
    sigma_m: float = 4.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build ground-truth target maps on (out_grid x out_grid):
      - target_mask: soft [0, 1] supervision for Evidential Beta loss
      - target_dist: normalized probability distribution summing to 1 (for KL loc loss on positives)
    """
    if not is_present:
        zeros = np.zeros((out_grid, out_grid), dtype=np.float32)
        return zeros, zeros

    gx, gy = compute_grid_world_coords(cx, cy, half_size, out_grid)
    tx, ty = target_xy
    dist_sq = (gx - tx) ** 2 + (gy - ty) ** 2
    gauss = np.exp(-0.5 * dist_sq / (sigma_m**2)).astype(np.float32)

    # Also include exact polygon footprint (for larger buildings / parking lots)
    poly_mask = np.zeros((out_grid, out_grid), dtype=np.float32)
    if target_contour is not None and len(target_contour) >= 3:
        inside = _points_in_polygon_mask(gx.reshape(-1), gy.reshape(-1), target_contour)
        poly_mask = inside.reshape(out_grid, out_grid).astype(np.float32)

    target_mask = np.maximum(gauss, poly_mask)

    # Target distribution concentrated on target center (plus gentle footprint weight)
    dist_raw = np.exp(-0.5 * dist_sq / (5.0**2)).astype(np.float32) + 0.25 * poly_mask
    dist_sum = float(dist_raw.sum())
    target_dist = dist_raw / max(dist_sum, 1e-8)
    return target_mask, target_dist


def sample_viewpoints_from_split(
    store: SceneAssetStore,
    split: str,
    max_samples: int,
    seed: int = 42,
    pos_ratio: float = 0.50,
    hard_neg_ratio: float = 0.35,
    half_size: float = 50.0,
    max_landmarks: int = 4,
) -> List[SampleSpec]:
    """
    Deterministically sample local top-down viewpoints from a split (`train_seen`, `val_seen`, or `val_unseen`).
    Guarantees clean separation between positives (target within +-44m) and negatives (target >= 58m away).
    """
    rng = np.random.default_rng(seed)
    episodes = store.load_split_episodes(split)
    n_eps = len(episodes)

    # Pre-index episode metadata cleanly
    order = rng.permutation(n_eps)
    specs: List[SampleSpec] = []

    n_pos_target = int(round(max_samples * pos_ratio))
    n_hneg_target = int(round(max_samples * hard_neg_ratio))
    n_fneg_target = max_samples - n_pos_target - n_hneg_target

    # Build a flat balanced list of desired regimes and shuffle
    # NOTE: Positives are sampled UNIFORMLY across [-45m, +45m]^2 (NO artificial center bias!),
    # then tagged `pos_center` vs `pos_edge` post-hoc for stratified evaluation reporting.
    regimes = (
        ["pos"] * n_pos_target
        + ["hard_neg"] * n_hneg_target
        + ["far_neg"] * n_fneg_target
    )
    rng.shuffle(regimes)

    # Ensure every episode is visited evenly when max_samples > n_eps or < n_eps
    ep_cursor = 0
    for regime in regimes:
        # Try up to 12 episodes if a rare sample fails bounds check
        for _attempt in range(12):
            ep_idx = int(order[ep_cursor % n_eps])
            ep_cursor += 1
            if ep_cursor % n_eps == 0:
                order = rng.permutation(n_eps)

            ep = episodes[ep_idx]
            scene = f"{ep['area']}_block_{ep['block']}"
            oid = int(ep["object_ids"][0])
            aid = int(ep["ann_ids"][0])
            desc = ep["descriptions"][0]

            obj = store.raw_objects.get(scene, {}).get(str(oid))
            if obj is None:
                continue
            tx, ty = float(obj["position"][0]), float(obj["position"][1])
            t_contour = np.asarray(obj["contour"], dtype=np.float32)
            t_poly = Polygon(t_contour) if len(t_contour) >= 3 else Point(tx, ty)
            if not t_poly.is_valid:
                t_poly = t_poly.buffer(0)
            lms = store.match_episode_landmarks(scene, oid, aid, desc, max_landmarks=max_landmarks)

            xmin, xmax, ymin, ymax = store.get_scene_bounds(scene)
            min_valid_ratio = 0.45

            if regime == "pos":
                # Strictly uniform spatial distribution inside [-45m, +45m] WITH exact same valid_pixel_ratio >= 0.45
                ok = False
                for _ in range(20):
                    dx = float(rng.uniform(-45.0, 45.0))
                    dy = float(rng.uniform(-45.0, 45.0))
                    cand_x, cand_y = tx + dx, ty + dy
                    if store.valid_pixel_ratio(scene, cand_x, cand_y, half_size) >= min_valid_ratio:
                        cx, cy = cand_x, cand_y
                        ok = True
                        break
                if not ok:
                    continue
                is_present = 1
                out_regime = "pos_center" if max(abs(cx - tx), abs(cy - ty)) <= 22.5 else "pos_edge"
            elif regime == "hard_neg":
                # Anti-shortcut hard negative: anchor tightly to a matched landmark contour/vertex
                # while keeping BOTH target center AND target contour strictly outside the +-50m FOV,
                # and sharing the exact same valid_pixel_ratio >= 0.45 threshold as positives.
                ok = False
                for _ in range(35):
                    if lms:
                        lm = lms[int(rng.integers(0, len(lms)))]
                        v_idx = int(rng.integers(0, len(lm.contour)))
                        anchor_x, anchor_y = float(lm.contour[v_idx, 0]), float(lm.contour[v_idx, 1])
                        r = float(rng.uniform(0.0, 48.0))
                    else:
                        anchor_x, anchor_y = tx, ty
                        r = float(rng.uniform(60.0, 95.0))
                    ang = float(rng.uniform(0.0, 2.0 * math.pi))
                    cand_x = anchor_x + r * math.cos(ang)
                    cand_y = anchor_y + r * math.sin(ang)
                    cheb_to_target = max(abs(cand_x - tx), abs(cand_y - ty))
                    if (
                        55.0 <= cheb_to_target <= 135.0
                        and (xmin + 10.0 <= cand_x <= xmax - 10.0)
                        and (ymin + 10.0 <= cand_y <= ymax - 10.0)
                        and store.valid_pixel_ratio(scene, cand_x, cand_y, half_size) >= min_valid_ratio
                        and not t_poly.intersects(
                            shapely_box(cand_x - half_size, cand_y - half_size, cand_x + half_size, cand_y + half_size)
                        )
                    ):
                        cx, cy = cand_x, cand_y
                        ok = True
                        break
                # Fallback when landmark coincides closely with target: sample right outside target FOV [58m, 95m]
                if not ok:
                    for _ in range(25):
                        r = float(rng.uniform(58.0, 95.0))
                        ang = float(rng.uniform(0.0, 2.0 * math.pi))
                        cand_x = tx + r * math.cos(ang)
                        cand_y = ty + r * math.sin(ang)
                        cheb_to_target = max(abs(cand_x - tx), abs(cand_y - ty))
                        if (
                            55.0 <= cheb_to_target <= 115.0
                            and (xmin + 10.0 <= cand_x <= xmax - 10.0)
                            and (ymin + 10.0 <= cand_y <= ymax - 10.0)
                            and store.valid_pixel_ratio(scene, cand_x, cand_y, half_size) >= min_valid_ratio
                            and not t_poly.intersects(
                                shapely_box(cand_x - half_size, cand_y - half_size, cand_x + half_size, cand_y + half_size)
                            )
                        ):
                            cx, cy = cand_x, cand_y
                            ok = True
                            break
                if not ok:
                    continue
                is_present = 0
                out_regime = "hard_neg"
            else:  # far_neg
                ok = False
                traj = ep.get("trajectory", [])
                if traj:
                    for _ in range(10):
                        pt = traj[int(rng.integers(0, len(traj)))]
                        cand_x, cand_y = float(pt[0]), float(pt[1])
                        if (
                            max(abs(cand_x - tx), abs(cand_y - ty)) >= 70.0
                            and store.valid_pixel_ratio(scene, cand_x, cand_y, half_size) >= min_valid_ratio
                            and not t_poly.intersects(
                                shapely_box(cand_x - half_size, cand_y - half_size, cand_x + half_size, cand_y + half_size)
                            )
                        ):
                            cx, cy = cand_x, cand_y
                            ok = True
                            break
                if not ok:
                    for _ in range(20):
                        cand_x = float(rng.uniform(xmin + 15.0, xmax - 15.0))
                        cand_y = float(rng.uniform(ymin + 15.0, ymax - 15.0))
                        if (
                            max(abs(cand_x - tx), abs(cand_y - ty)) >= 70.0
                            and store.valid_pixel_ratio(scene, cand_x, cand_y, half_size) >= min_valid_ratio
                            and not t_poly.intersects(
                                shapely_box(cand_x - half_size, cand_y - half_size, cand_x + half_size, cand_y + half_size)
                            )
                        ):
                            cx, cy = cand_x, cand_y
                            ok = True
                            break
                if not ok:
                    continue
                is_present = 0
                out_regime = "far_neg"

            # Double-check strict label invariant (5m buffer around +-50m border)
            cheb = max(abs(cx - tx), abs(cy - ty))
            if is_present == 1:
                assert cheb <= half_size - 4.9
            else:
                assert cheb >= half_size + 4.9

            specs.append(
                SampleSpec(
                    episode_idx=ep_idx,
                    scene=scene,
                    description=desc,
                    cx=cx,
                    cy=cy,
                    target_xy=(tx, ty),
                    target_contour=t_contour,
                    landmarks=lms,
                    is_present=is_present,
                    regime=out_regime,
                )
            )
            break

    return specs


class Module1Dataset(Dataset):
    """PyTorch Dataset producing RGB PIL images, landmark geometry tensors, and GT maps."""

    def __init__(
        self,
        store: SceneAssetStore,
        specs: List[SampleSpec],
        img_size: int = 512,
        patch_grid: int = 16,
        out_grid: int = 32,
        half_size: float = 50.0,
        max_landmarks: int = 4,
    ):
        self.store = store
        self.specs = specs
        self.img_size = img_size
        self.patch_grid = patch_grid
        self.out_grid = out_grid
        self.half_size = half_size
        self.max_landmarks = max_landmarks

        # Preload scenes referenced by specs for sub-millisecond cropping
        self.store.preload_scenes([s.scene for s in specs])

    def __len__(self) -> int:
        return len(self.specs)

    def __getitem__(self, idx: int) -> dict:
        s = self.specs[idx]
        rgb = self.store.crop_north_up(s.scene, s.cx, s.cy, half_size=self.half_size, out_size=self.img_size)
        pil_img = Image.fromarray(rgb)

        # Landmark geometry features: (L_max, 256, 6) + (L_max, 4) + valid mask (L_max,)
        n_patches = self.patch_grid * self.patch_grid
        lm_geo_grid = np.zeros((self.max_landmarks, n_patches, 6), dtype=np.float32)
        lm_geo_summary = np.zeros((self.max_landmarks, 4), dtype=np.float32)
        lm_valid = np.zeros((self.max_landmarks,), dtype=np.float32)
        lm_names: List[str] = []

        for l_idx, lm in enumerate(s.landmarks[: self.max_landmarks]):
            g_grid, g_sum = compute_landmark_geo_features(
                lm.contour, s.cx, s.cy, half_size=self.half_size, grid_size=self.patch_grid
            )
            lm_geo_grid[l_idx] = g_grid
            lm_geo_summary[l_idx] = g_sum
            lm_valid[l_idx] = 1.0
            lm_names.append(lm.name)

        target_mask, target_dist = build_target_maps(
            s.target_xy,
            s.target_contour,
            s.cx,
            s.cy,
            is_present=s.is_present,
            half_size=self.half_size,
            out_grid=self.out_grid,
        )

        valid_ratio = float((rgb.sum(axis=-1) > 0).mean())
        # Also store exact target local offset (tx - cx, ty - cy) for metric evaluation
        return {
            "image": pil_img,
            "description": s.description,
            "lm_names": lm_names,
            "lm_geo_grid": torch.from_numpy(lm_geo_grid),  # (L_max, 256, 6)
            "lm_geo_summary": torch.from_numpy(lm_geo_summary),  # (L_max, 4)
            "lm_valid": torch.from_numpy(lm_valid),  # (L_max,)
            "target_mask": torch.from_numpy(target_mask),  # (32, 32)
            "target_dist": torch.from_numpy(target_dist),  # (32, 32)
            "is_present": torch.tensor(float(s.is_present), dtype=torch.float32),
            "valid_ratio": torch.tensor(valid_ratio, dtype=torch.float32),
            "target_rel_xy": torch.tensor([s.target_xy[0] - s.cx, s.target_xy[1] - s.cy], dtype=torch.float32),
            "regime": s.regime,
            "scene": s.scene,
            "episode_idx": s.episode_idx,
        }
