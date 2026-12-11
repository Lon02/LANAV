"""
B1 Same-Interface Non-Visual Baseline: Geographic Landmark Heuristic (Landmark-Centroid).

Evaluates what a pure map-prior heuristic achieves WITHOUT any visual observation,
under the EXACT same interface as LANav:
  - Same official CityNav splits & episode indexing (val_seen / val_unseen)
  - Same instruction-matched landmark polygons (max_landmarks=4, zero object_type, zero GT)
  - Same OfficialDiscreteController (4 planar actions within CityNav 6-action space,
    5 m forward, 30 deg turn = 1 step each, explicit STOP = 1 step, 200-step budget)
  - Same 2D XY (<= 20 m) NE/SR/OSR, strict straight-line SPL, and official 3D difficulty split
  - Same JSONL + .meta.json format compatible with merge_eval.py --require_meta

Two transparent non-visual geographic strategies (--strategy):
  - prior_peak   (default): Minimizes mean distance to all matched landmark polygons on the
                            exact same 4 m grid used by build_landmark_prior() (lands on
                            interior centroid for 1 landmark, or closest bridge/intersection
                            for >=2 landmarks).
  - polygon_mean          : Averages the Shapely polygon centroids of all matched landmarks.
"""

from __future__ import annotations
import os
import argparse
import json
import math
import sys
from pathlib import Path as _RepoPath
_REPO_ROOT = str(_RepoPath(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio


from lanav.data.citynav_data import SceneAssetStore
from scripts.eval_closed_loop import parse_start_pose
from scripts.merge_and_stats import summarize_records
from lanav.planning.controller import OfficialDiscreteController, _points_to_polygon_dist


def get_scene_bounds_fast(store: SceneAssetStore, scene: str) -> Tuple[float, float, float, float]:
    """Read exact scene bounds from the .tif affine transform without loading orthophoto PNGs."""
    tif_path = store.rgbd_dir / f"{scene}.tif"
    with rasterio.open(tif_path) as r:
        t = r.transform
        assert abs(t.b) < 1e-9 and abs(t.d) < 1e-9, f"Non axis-aligned raster: {t}"
        assert t.a > 0 and t.e < 0, f"Unexpected raster orientation: {t}"
        x0, y0 = float(t.c), float(t.f)
        px_x, px_y = float(t.a), float(-t.e)
        h, w = int(r.height), int(r.width)
    return (x0, x0 + w * px_x, y0 - h * px_y, y0)


def build_scene_grid(bounds: Tuple[float, float, float, float], resolution_m: float = 4.0) -> Tuple[np.ndarray, np.ndarray]:
    """Match EvidentialSpatialMemory's exact 4 m cell-center coordinate grid."""
    xmin, xmax, ymin, ymax = bounds
    W = max(1, int(math.ceil((xmax - xmin) / resolution_m)))
    H = max(1, int(math.ceil((ymax - ymin) / resolution_m)))
    xs = xmin + (np.arange(W, dtype=np.float32) + 0.5) * resolution_m
    ys = ymax - (np.arange(H, dtype=np.float32) + 0.5) * resolution_m
    grid_x, grid_y = np.meshgrid(xs, ys)
    return grid_x, grid_y


def select_landmark_goal(
    landmarks: list,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    strategy: str = "prior_peak",
) -> Optional[Tuple[float, float]]:
    """Compute non-visual geographic goal (tx, ty) strictly from matched landmark contours."""
    valid_lms = [lm for lm in landmarks if lm.contour is not None and len(lm.contour) >= 3]
    if not valid_lms:
        return None

    if strategy == "polygon_mean":
        pts = np.stack([lm.centroid for lm in valid_lms], axis=0).astype(np.float64)
        return float(pts[:, 0].mean()), float(pts[:, 1].mean())

    if strategy == "prior_peak":
        dists = [_points_to_polygon_dist(grid_x, grid_y, lm.contour) for lm in valid_lms]
        mean_d = np.mean(np.stack(dists, axis=0), axis=0)
        d_min = float(mean_d.min())
        # Select an actual minimum-distance grid cell (never an arithmetic mean outside concave U-shapes).
        # If exact zero-distance cells exist (inside single/overlapping polygons), stay strictly on d_min==0;
        # otherwise allow a half-cell (2.0 m) ridge tolerance and pick the peak cell closest to the peak centroid.
        tol = 1e-3 if d_min <= 1e-3 else 2.0
        peak_mask = mean_d <= (d_min + tol)
        px = grid_x[peak_mask]
        py = grid_y[peak_mask]
        cx_mean, cy_mean = float(px.mean()), float(py.mean())
        d2 = (px - cx_mean) ** 2 + (py - cy_mean) ** 2
        best_i = int(np.argmin(d2))
        return float(px[best_i]), float(py[best_i])

    raise ValueError(f"Unsupported strategy: {strategy!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="val_unseen", choices=["val_seen", "val_unseen", "test_unseen"])
    parser.add_argument("--strategy", type=str, default="prior_peak", choices=["prior_peak", "polygon_mean"])
    parser.add_argument("--max_episodes", type=int, default=0, help="0 = full split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--resolution_m", type=float, default=4.0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--out_jsonl", type=str, default="")
    parser.add_argument("--out_json", type=str, default="")
    args = parser.parse_args()

    assert 0 <= args.shard_id < args.num_shards, f"Invalid shard {args.shard_id}/{args.num_shards}"

    effective_config = {
        "baseline": "landmark_centroid",
        "strategy": args.strategy,
        "split": args.split,
        "max_episodes": int(args.max_episodes),
        "seed": int(args.seed),
        "max_steps": int(args.max_steps),
        "resolution_m": float(args.resolution_m),
        "max_landmarks": 4,
    }

    t0 = time.time()
    store = SceneAssetStore()
    all_episodes = store.load_split_episodes(args.split)
    if args.max_episodes > 0 and args.max_episodes < len(all_episodes):
        rng = np.random.default_rng(args.seed)
        sel = rng.choice(len(all_episodes), size=args.max_episodes, replace=False)
        sel.sort()
        indexed_episodes = [(int(i), all_episodes[int(i)]) for i in sel]
    else:
        indexed_episodes = [(i, ep) for i, ep in enumerate(all_episodes)]

    if args.num_shards > 1:
        indexed_episodes = indexed_episodes[args.shard_id :: args.num_shards]

    expected_shard_ids = sorted(ep_id for ep_id, _ in indexed_episodes)
    scenes = sorted({f"{e['area']}_block_{e['block']}" for _, e in indexed_episodes})
    scene_grids: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for sc in scenes:
        bounds = get_scene_bounds_fast(store, sc)
        scene_grids[sc] = build_scene_grid(bounds, resolution_m=args.resolution_m)

    jsonl_fh = None
    if args.out_jsonl:
        p_jl = Path(args.out_jsonl)
        p_jl.parent.mkdir(parents=True, exist_ok=True)
        meta_path = p_jl.with_suffix(".meta.json")
        meta_payload = {
            "effective_config": effective_config,
            "num_shards": int(args.num_shards),
            "shard_id": int(args.shard_id),
            "expected_ep_ids": expected_shard_ids,
        }
        meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
        jsonl_fh = open(p_jl, "w", encoding="utf-8")

    all_metrics: List[Dict[str, object]] = []
    for ep_orig_idx, ep in indexed_episodes:
        sc = f"{ep['area']}_block_{ep['block']}"
        oid = int(ep["object_ids"][0])
        aid = int(ep["ann_ids"][0])
        desc = ep["descriptions"][0]
        obj = store.raw_objects[sc][str(oid)]
        gt_x, gt_y = float(obj["position"][0]), float(obj["position"][1])

        lms = store.match_episode_landmarks(sc, oid, aid, desc, max_landmarks=4)
        sx, sy, syaw = parse_start_pose(ep["trajectory"][0])
        sz = float(ep["trajectory"][0][2])
        tpos = ep.get("target_positions", [])
        if tpos:
            tx_3d, ty_3d, tz_3d = float(tpos[-1][0]), float(tpos[-1][1]), float(tpos[-1][2])
        else:
            tx_3d, ty_3d, tz_3d = gt_x, gt_y, float(obj["position"][2])

        ctrl = OfficialDiscreteController(sx, sy, syaw, max_steps=args.max_steps)
        gx, gy = scene_grids[sc]
        goal_xy = select_landmark_goal(lms, gx, gy, strategy=args.strategy)

        if goal_xy is None:
            reason = "no_landmarks_stop"
            ctrl.stop()
        else:
            tx, ty = goal_xy
            # Reserve exactly 1 action step for explicit STOP
            max_move = max(0, ctrl.max_steps - ctrl.steps - 1)
            arrived = ctrl.step_toward(tx, ty, max_travel_m=1e6, stop_dist_m=5.0, max_action_steps=max_move)
            ctrl.stop()
            reason = "landmark_arrived_stop" if arrived else "budget_commit"

        m = ctrl.compute_metrics(gt_x, gt_y, thresh_m=20.0)
        m["ep_idx"] = ep_orig_idx
        m["scene"] = sc
        m["reason"] = reason
        m["n_views"] = 0.0
        m["n_verify"] = 0.0
        m["n_landmarks"] = int(len(lms))
        d_start_2d = math.hypot(gt_x - sx, gt_y - sy)
        d_start_3d = math.sqrt((tx_3d - sx) ** 2 + (ty_3d - sy) ** 2 + (tz_3d - sz) ** 2)
        m["dist_start_to_target"] = float(d_start_3d)
        m["dist_start_to_target_2d"] = float(d_start_2d)
        m["difficulty"] = "easy" if d_start_3d <= 171.0 else ("medium" if d_start_3d <= 258.0 else "hard")
        all_metrics.append(m)

        if jsonl_fh is not None:
            jsonl_fh.write(json.dumps(m) + "\n")

    if jsonl_fh is not None:
        jsonl_fh.close()

    summary = summarize_records(all_metrics)
    summary["effective_config"] = effective_config
    summary["elapsed_s"] = round(time.time() - t0, 2)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    ci = summary["ci95"]
    print(
        f"[Landmark-Centroid ({args.strategy}) | {args.split} n={summary['n_episodes']}] "
        f"NE={summary['NE']:.2f}m [{ci['NE']['ci_lo']:.2f},{ci['NE']['ci_hi']:.2f}] | "
        f"SR={summary['SR']:.2f}% [{ci['SR']['ci_lo']:.2f}%,{ci['SR']['ci_hi']:.2f}%] | "
        f"OSR={summary['OSR']:.2f}% | SPL={summary['SPL']:.2f}% [{ci['SPL']['ci_lo']:.2f}%,{ci['SPL']['ci_hi']:.2f}%] | "
        f"steps={summary['avg_steps']:.1f} | execStop={summary['executed_stop_rate']:.1f}% | "
        f"stops={summary['stop_reasons']} | {summary['elapsed_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
