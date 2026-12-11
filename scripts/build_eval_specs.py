"""
Build and freeze Option B (Full Paired Evaluation Protocol) for Module 1 offline analysis.

For EVERY episode in `val_seen` (2,498 episodes) and `val_unseen` (2,826 episodes):
  - Samples 1 target-present viewpoint (`is_present=1`, uniform in [-45m, +45m]^2)
  - Samples 1 target-absent viewpoint (`is_present=0`, target center & contour strictly outside +-50m FOV;
    70% landmark-anchored `hard_neg`, 30% trajectory `far_neg`)

`test_unseen` is strictly forbidden and untouched.
Saves deterministic frozen JSON spec files under `./runs/eval_specs/`.
"""

from __future__ import annotations
import os
import sys
from pathlib import Path as _RepoPath
_REPO_ROOT = str(_RepoPath(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from shapely.geometry import Point, Polygon, box as shapely_box

from lanav.data.citynav_data import LandmarkInfo, SampleSpec, SceneAssetStore


def _sample_pos_for_episode(
    store: SceneAssetStore,
    scene: str,
    tx: float,
    ty: float,
    half_size: float,
    rng: np.random.Generator,
) -> Tuple[float, float, str, float]:
    """Sample a uniform target-present viewpoint within [-45m, +45m]^2. Never drops an episode."""
    for min_vr in (0.45, 0.35, 0.20, 0.0):
        n_tries = 40 if min_vr > 0 else 20
        for _ in range(n_tries):
            dx = float(rng.uniform(-45.0, 45.0))
            dy = float(rng.uniform(-45.0, 45.0))
            cx, cy = tx + dx, ty + dy
            vr = store.valid_pixel_ratio(scene, cx, cy, half_size)
            if vr >= min_vr:
                reg = "pos_center" if max(abs(dx), abs(dy)) <= 22.5 else "pos_edge"
                return cx, cy, reg, vr
    # Deterministic fallback centered at target (guaranteed cheb=0 <= 45)
    vr = store.valid_pixel_ratio(scene, tx, ty, half_size)
    return tx, ty, "pos_center", vr


def _sample_neg_for_episode(
    store: SceneAssetStore,
    ep: dict,
    scene: str,
    tx: float,
    ty: float,
    t_poly,
    lms: List[LandmarkInfo],
    want_hard: bool,
    half_size: float,
    rng: np.random.Generator,
) -> Tuple[float, float, str, float]:
    """Sample a strict target-absent viewpoint (Chebyshev >= 55m & no target polygon overlap)."""
    xmin, xmax, ymin, ymax = store.get_scene_bounds(scene)

    def _is_valid_neg(cx: float, cy: float, min_cheb: float, min_vr: float) -> Tuple[bool, float]:
        if max(abs(cx - tx), abs(cy - ty)) < min_cheb:
            return False, 0.0
        fov = shapely_box(cx - half_size, cy - half_size, cx + half_size, cy + half_size)
        if t_poly.intersects(fov):
            return False, 0.0
        vr = store.valid_pixel_ratio(scene, cx, cy, half_size)
        return (vr >= min_vr), vr

    if want_hard:
        for min_vr in (0.45, 0.30, 0.15):
            # 1. Landmark-anchored hard negative
            if lms:
                for _ in range(45):
                    lm = lms[int(rng.integers(0, len(lms)))]
                    v_idx = int(rng.integers(0, len(lm.contour)))
                    ax, ay = float(lm.contour[v_idx, 0]), float(lm.contour[v_idx, 1])
                    r = float(rng.uniform(0.0, 48.0))
                    ang = float(rng.uniform(0.0, 2.0 * math.pi))
                    cx, cy = ax + r * math.cos(ang), ay + r * math.sin(ang)
                    cheb = max(abs(cx - tx), abs(cy - ty))
                    if (
                        55.0 <= cheb <= 135.0
                        and (xmin + 10.0 <= cx <= xmax - 10.0)
                        and (ymin + 10.0 <= cy <= ymax - 10.0)
                    ):
                        ok, vr = _is_valid_neg(cx, cy, 55.0, min_vr)
                        if ok:
                            return cx, cy, "hard_neg", vr
            # 2. Ring outside target FOV [58m, 105m]
            for _ in range(45):
                r = float(rng.uniform(58.0, 105.0))
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                cx, cy = tx + r * math.cos(ang), ty + r * math.sin(ang)
                cheb = max(abs(cx - tx), abs(cy - ty))
                if (
                    55.0 <= cheb <= 125.0
                    and (xmin + 10.0 <= cx <= xmax - 10.0)
                    and (ymin + 10.0 <= cy <= ymax - 10.0)
                ):
                    ok, vr = _is_valid_neg(cx, cy, 55.0, min_vr)
                    if ok:
                        return cx, cy, "hard_neg", vr

    # Far negative (or fallback if hard_neg impossible on tiny block edge)
    traj = ep.get("trajectory", [])
    for min_vr in (0.45, 0.30, 0.10, 0.0):
        if traj:
            for _ in range(25):
                pt = traj[int(rng.integers(0, len(traj)))]
                cx, cy = float(pt[0]), float(pt[1])
                ok, vr = _is_valid_neg(cx, cy, 70.0, min_vr)
                if ok:
                    return cx, cy, "far_neg", vr
        for _ in range(60):
            cx = float(rng.uniform(xmin + 15.0, xmax - 15.0))
            cy = float(rng.uniform(ymin + 15.0, ymax - 15.0))
            ok, vr = _is_valid_neg(cx, cy, 70.0 if min_vr > 0 else 55.0, min_vr)
            if ok:
                return cx, cy, "far_neg", vr

    # Final deterministic fallback strictly >= 65m away and non-overlapping with target polygon
    corners = [(xmin, ymin), (xmax, ymax), (xmin, ymax), (xmax, ymin)]
    for cx, cy in sorted(corners, key=lambda p: max(abs(p[0] - tx), abs(p[1] - ty)), reverse=True):
        ok, vr = _is_valid_neg(cx, cy, 55.0, 0.0)
        if ok:
            return cx, cy, "far_neg", vr
    # Guaranteed fallback for tiny blocks (<75m span): step outward along longest direction away from target
    bx_mid, by_mid = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    dx = (bx_mid - tx) if abs(bx_mid - tx) > 1.0 else 1.0
    dy = (by_mid - ty) if abs(by_mid - ty) > 1.0 else 0.0
    norm = math.hypot(dx, dy)
    for step_d in (75.0, 95.0, 120.0):
        cx = tx + step_d * (dx / norm)
        cy = ty + step_d * (dy / norm)
        ok, vr = _is_valid_neg(cx, cy, 55.0, 0.0)
        if ok:
            return cx, cy, "far_neg", vr
    return tx + 120.0, ty, "far_neg", 0.0


def build_paired_specs_for_split(
    store: SceneAssetStore,
    split: str,
    seed: int,
    hard_neg_share: float = 0.70,
    half_size: float = 50.0,
    max_landmarks: int = 4,
) -> Tuple[List[dict], Dict[str, object]]:
    assert split in ("val_seen", "val_unseen"), f"Forbidden split: {split}"
    rng = np.random.default_rng(seed)
    episodes = store.load_split_episodes(split)
    n_eps = len(episodes)

    # Preload all scenes in split once
    all_scenes = sorted({f"{ep['area']}_block_{ep['block']}" for ep in episodes})
    store.preload_scenes(all_scenes)

    # Assign exactly round(0.70 * n_eps) episodes to hard_neg, rest to far_neg, independent of episode order
    n_hard = int(round(n_eps * hard_neg_share))
    neg_flags = np.array([True] * n_hard + [False] * (n_eps - n_hard), dtype=bool)
    rng.shuffle(neg_flags)

    records: List[dict] = []
    relaxed_pos = 0
    relaxed_neg = 0
    fallback_hard_to_far = 0
    drawn_pos = 0
    drawn_hneg = 0
    total_hneg = 0

    for ep_idx, ep in enumerate(episodes):
        scene = f"{ep['area']}_block_{ep['block']}"
        oid = int(ep["object_ids"][0])
        aid = int(ep["ann_ids"][0])
        desc = ep["descriptions"][0]

        obj = store.raw_objects[scene][str(oid)]
        tx, ty = float(obj["position"][0]), float(obj["position"][1])
        t_contour = np.asarray(obj["contour"], dtype=np.float32)
        t_poly = Polygon(t_contour) if len(t_contour) >= 3 else Point(tx, ty)
        if not t_poly.is_valid:
            t_poly = t_poly.buffer(0)

        lms = store.match_episode_landmarks(scene, oid, aid, desc, max_landmarks=max_landmarks)

        # 1. Positive view
        px, py, p_reg, p_vr = _sample_pos_for_episode(store, scene, tx, ty, half_size, rng)
        assert max(abs(px - tx), abs(py - ty)) <= half_size - 4.9
        if p_vr < 0.45:
            relaxed_pos += 1

        # 2. Paired negative view
        want_hard = bool(neg_flags[ep_idx])
        nx, ny, n_reg, n_vr = _sample_neg_for_episode(
            store, ep, scene, tx, ty, t_poly, lms, want_hard, half_size, rng
        )
        assert max(abs(nx - tx), abs(ny - ty)) >= half_size + 4.9
        if n_vr < 0.45:
            relaxed_neg += 1
        if want_hard and n_reg != "hard_neg":
            fallback_hard_to_far += 1

        # Track whether at least 1 landmark polygon overlaps the 512x512 RGB view
        def _any_lm_in_rgb(cx: float, cy: float) -> bool:
            for lm in lms:
                pts = lm.contour
                if pts is None or len(pts) < 3:
                    continue
                ux = ((pts[:, 0] - (cx - half_size)) / (2.0 * half_size)) * 512.0
                uy = (((cy + half_size) - pts[:, 1]) / (2.0 * half_size)) * 512.0
                if not (ux.max() < 0 or ux.min() >= 512.0 or uy.max() < 0 or uy.min() >= 512.0):
                    return True
            return False

        if _any_lm_in_rgb(px, py):
            drawn_pos += 1
        if n_reg == "hard_neg":
            total_hneg += 1
            if _any_lm_in_rgb(nx, ny):
                drawn_hneg += 1

        lm_names = [lm.name for lm in lms]
        records.append(
            {
                "view_id": len(records),
                "episode_idx": ep_idx,
                "scene": scene,
                "object_id": oid,
                "ann_id": aid,
                "description": desc,
                "cx": round(px, 4),
                "cy": round(py, 4),
                "is_present": 1,
                "regime": p_reg,
                "valid_ratio": round(p_vr, 4),
                "n_landmarks": len(lms),
                "landmark_names": lm_names,
            }
        )
        records.append(
            {
                "view_id": len(records),
                "episode_idx": ep_idx,
                "scene": scene,
                "object_id": oid,
                "ann_id": aid,
                "description": desc,
                "cx": round(nx, 4),
                "cy": round(ny, 4),
                "is_present": 0,
                "regime": n_reg,
                "valid_ratio": round(n_vr, 4),
                "n_landmarks": len(lms),
                "landmark_names": lm_names,
            }
        )

    reg_counts = Counter(r["regime"] for r in records)
    stats = {
        "split": split,
        "seed": seed,
        "n_episodes": n_eps,
        "n_viewpoints": len(records),
        "unique_episodes_covered": len({r["episode_idx"] for r in records}),
        "regimes": dict(reg_counts),
        "relaxed_pos_vr_lt_045": relaxed_pos,
        "relaxed_neg_vr_lt_045": relaxed_neg,
        "fallback_hard_to_far": fallback_hard_to_far,
        "lm_drawn_rate_pos_pct": round(100.0 * drawn_pos / max(n_eps, 1), 2),
        "lm_drawn_rate_hard_neg_pct": round(100.0 * drawn_hneg / max(total_hneg, 1), 2),
    }
    return records, stats


def load_frozen_paired_specs(store: SceneAssetStore, json_path: str | Path, max_landmarks: int = 4) -> List[SampleSpec]:
    """Reconstruct exact SampleSpec objects from a frozen Option B JSON spec file."""
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    specs: List[SampleSpec] = []
    for r in payload["viewpoints"]:
        scene = r["scene"]
        oid = int(r["object_id"])
        aid = int(r["ann_id"])
        desc = r["description"]
        obj = store.raw_objects[scene][str(oid)]
        tx, ty = float(obj["position"][0]), float(obj["position"][1])
        t_contour = np.asarray(obj["contour"], dtype=np.float32)
        lms = store.match_episode_landmarks(scene, oid, aid, desc, max_landmarks=max_landmarks)
        specs.append(
            SampleSpec(
                episode_idx=int(r["episode_idx"]),
                scene=scene,
                description=desc,
                cx=float(r["cx"]),
                cy=float(r["cy"]),
                target_xy=(tx, ty),
                target_contour=t_contour,
                landmarks=lms,
                is_present=int(r["is_present"]),
                regime=str(r["regime"]),
            )
        )
    return specs


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Build deterministic paired single-view evaluation specs.")
    parser.add_argument("--out_dir", type=str, default="./runs/eval_specs", help="Output directory for spec JSONs.")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    store = SceneAssetStore()

    for split, seed in [("val_seen", 1001), ("val_unseen", 2002)]:
        records, stats = build_paired_specs_for_split(store, split, seed=seed)
        out_path = out_dir / f"{split}_full_paired.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"stats": stats, "viewpoints": records}, f, indent=2)
        print(f"Saved {out_path}:\n  {json.dumps(stats, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
