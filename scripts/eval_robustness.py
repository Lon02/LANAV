"""
R1: Landmark Prior Perturbation Stress Test & Per-Module Runtime Breakdown (Sec. 5.5).

Evaluates on a deterministic scene-stratified subset of `val_unseen` (default n=300):
  1. Clean prior (1 deterministic run) + exact CUDA-synced per-view latency breakdown (M1 / M2 / M3)
  2. Rigid landmark contour translation: shift in {10 m, 20 m, 30 m}, 5 independent seeds (101..105)
  3. Independent random landmark dropout: drop_prob = 0.50, 5 independent seeds (101..105)

Crucially, the EXACT SAME perturbed landmark list `lms_pert` is applied consistently to BOTH:
  - Module 1 visual landmark prompting (`infer_single_frame`)
  - Module 3 geographic prior (`build_landmark_prior`)
  - Non-visual B1 Landmark-Centroid baseline (`select_landmark_goal`)

Also supports `--use_visual_stop_gate 0` to test whether the visual stopping gate A/(A+1)
provides additional protection under corrupted priors.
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
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoProcessor


from lanav.data.citynav_data import LandmarkInfo, SceneAssetStore
from scripts.eval_closed_loop import infer_single_frame, parse_start_pose
from scripts.eval_landmark_centroid import build_scene_grid, get_scene_bounds_fast, select_landmark_goal
from lanav.mapping.spatial_memory import EvidentialSpatialMemory, MemoryConfig
from lanav.models.evidence_vlm import EvidentialLocalGrounder, Module1Collator
from lanav.planning.controller import OfficialDiscreteController, build_landmark_prior
from lanav.planning.active_planner import CleanEvidentialLookaheadPlanner, CleanPlannerConfig


def select_stratified_episodes(
    all_episodes: List[dict],
    n_target: int = 300,
    subset_seed: int = 2026,
) -> List[int]:
    """Deterministic proportional scene-stratified episode ID selection from split."""
    if n_target <= 0 or n_target >= len(all_episodes):
        return list(range(len(all_episodes)))

    by_scene: Dict[str, List[int]] = {}
    for idx, ep in enumerate(all_episodes):
        sc = f"{ep['area']}_block_{ep['block']}"
        by_scene.setdefault(sc, []).append(idx)

    scenes = sorted(by_scene.keys())
    n_all = len(all_episodes)
    raw_counts = {sc: (len(by_scene[sc]) * n_target) / n_all for sc in scenes}
    counts = {sc: int(math.floor(raw_counts[sc])) for sc in scenes}
    rem = n_target - sum(counts.values())
    # Assign remainder to scenes with largest fractional parts
    frac_order = sorted(scenes, key=lambda sc: -(raw_counts[sc] - counts[sc]))
    for sc in frac_order[:rem]:
        counts[sc] += 1

    rng = np.random.default_rng(subset_seed)
    chosen: List[int] = []
    for sc in scenes:
        pool = np.array(by_scene[sc], dtype=np.int64)
        pick = rng.choice(pool, size=counts[sc], replace=False)
        chosen.extend(int(x) for x in pick)
    chosen.sort()
    return chosen


def perturb_landmarks(
    lms: List[LandmarkInfo],
    shift_m: float,
    drop_prob: float,
    seed: int,
    ep_idx: int,
) -> List[LandmarkInfo]:
    """Deterministic per-(ep_idx, seed) perturbation of landmarks (never mutates originals)."""
    if shift_m <= 0.0 and drop_prob <= 0.0:
        return list(lms)

    rng = np.random.default_rng(int(seed) * 1_000_003 + int(ep_idx))
    out: List[LandmarkInfo] = []
    for lm in lms:
        if drop_prob > 0.0 and float(rng.random()) < drop_prob:
            continue
        contour = np.array(lm.contour, dtype=np.float32, copy=True)
        centroid = np.array(lm.centroid, dtype=np.float32, copy=True)
        if shift_m > 0.0:
            theta = float(rng.uniform(0.0, 2.0 * math.pi))
            dx = float(shift_m * math.cos(theta))
            dy = float(shift_m * math.sin(theta))
            if contour.ndim == 2 and contour.shape[1] >= 2:
                contour[:, 0] += dx
                contour[:, 1] += dy
            if centroid.shape[0] >= 2:
                centroid[0] += dx
                centroid[1] += dy
        out.append(LandmarkInfo(name=lm.name, contour=contour, centroid=centroid, area=float(lm.area)))
    return out


def run_b1_eval(
    store: SceneAssetStore,
    all_episodes: List[dict],
    ep_ids: List[int],
    shift_m: float,
    drop_prob: float,
    pert_seed: int,
    max_steps: int = 200,
) -> Dict[str, object]:
    """Pure CPU B1 Landmark-Centroid (prior_peak) evaluation on exact same perturbed landmarks."""
    grid_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    records = []
    for ep_idx in ep_ids:
        ep = all_episodes[ep_idx]
        sc = f"{ep['area']}_block_{ep['block']}"
        oid = int(ep["object_ids"][0])
        aid = int(ep["ann_ids"][0])
        desc = ep["descriptions"][0]
        obj = store.raw_objects[sc][str(oid)]
        gt_x, gt_y = float(obj["position"][0]), float(obj["position"][1])

        lms = store.match_episode_landmarks(sc, oid, aid, desc, max_landmarks=4)
        lms_p = perturb_landmarks(lms, shift_m=shift_m, drop_prob=drop_prob, seed=pert_seed, ep_idx=ep_idx)
        sx, sy, syaw = parse_start_pose(ep["trajectory"][0])
        ctrl = OfficialDiscreteController(sx, sy, syaw, max_steps=max_steps)

        if sc not in grid_cache:
            bounds = get_scene_bounds_fast(store, sc)
            grid_cache[sc] = build_scene_grid(bounds, resolution_m=4.0)
        gx, gy = grid_cache[sc]
        goal_xy = select_landmark_goal(lms_p, gx, gy, strategy="prior_peak")
        if goal_xy is not None:
            tx, ty = goal_xy
            max_move = max(0, ctrl.max_steps - ctrl.steps - 1)
            ctrl.step_toward(tx, ty, max_travel_m=1000.0, stop_dist_m=5.0, max_action_steps=max_move)
        ctrl.stop()
        m = ctrl.compute_metrics(gt_x, gt_y, thresh_m=20.0)
        m["ep_idx"] = ep_idx
        m["n_lm_orig"] = len(lms)
        m["n_lm_pert"] = len(lms_p)
        records.append(m)

    return {
        "n": len(records),
        "ne": float(np.mean([r["ne"] for r in records])),
        "sr": float(100.0 * np.mean([r["sr"] for r in records])),
        "osr": float(100.0 * np.mean([r["osr"] for r in records])),
        "spl": float(100.0 * np.mean([r["spl"] for r in records])),
        "steps": float(np.mean([r["steps"] for r in records])),
        "avg_lm_orig": float(np.mean([r["n_lm_orig"] for r in records])),
        "avg_lm_pert": float(np.mean([r["n_lm_pert"] for r in records])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=["b1", "lanav"], required=True)
    parser.add_argument("--ckpt", type=str, default=os.environ.get("LANAV_CKPT", "./checkpoints/lanav_m1.pt"))
    parser.add_argument("--model_path", type=str, default=os.environ.get("QWEN_MODEL_PATH", "Qwen/Qwen3-VL-4B-Instruct"))
    parser.add_argument("--split", type=str, default="val_unseen", choices=["val_seen", "val_unseen"])
    parser.add_argument("--n_episodes", type=int, default=300)
    parser.add_argument("--subset_seed", type=int, default=2026)
    parser.add_argument("--use_visual_stop_gate", type=int, default=1, choices=[0, 1])
    parser.add_argument("--shift_m", type=float, default=0.0)
    parser.add_argument("--drop_prob", type=float, default=0.0)
    parser.add_argument("--pert_seed", type=int, default=101)
    parser.add_argument("--measure_timing", type=int, default=0, choices=[0, 1])
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    store = SceneAssetStore()
    all_episodes = store.load_split_episodes(args.split)
    ep_ids = select_stratified_episodes(all_episodes, n_target=args.n_episodes, subset_seed=args.subset_seed)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Save canonical subset IDs once for auditability
    ids_path = out_path.parent.parent / "selected_ep_ids.json"
    if not ids_path.exists():
        try:
            ids_path.write_text(json.dumps({"split": args.split, "n": len(ep_ids), "subset_seed": args.subset_seed, "ep_ids": ep_ids}, indent=2))
        except Exception:
            pass

    if args.mode == "b1":
        res = run_b1_eval(store, all_episodes, ep_ids, shift_m=args.shift_m, drop_prob=args.drop_prob, pert_seed=args.pert_seed)
        res.update({"mode": "b1", "shift_m": args.shift_m, "drop_prob": args.drop_prob, "pert_seed": args.pert_seed})
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(
            f"[B1 shift={args.shift_m:.0f}m drop={args.drop_prob:.2f} s={args.pert_seed}] "
            f"NE={res['ne']:.2f}m SR={res['sr']:.2f}% OSR={res['osr']:.2f}% SPL={res['spl']:.2f}%",
            flush=True,
        )
        return

    # LANav GPU evaluation (sharded)
    shard_ep_ids = ep_ids[args.shard_id :: args.num_shards]
    scenes = sorted({f"{all_episodes[i]['area']}_block_{all_episodes[i]['block']}" for i in shard_ep_ids})
    store.preload_scenes(scenes)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    meta = ckpt.get("meta", {})
    ablation = str(meta.get("ablation", "pixel_draw"))
    use_lm = bool(meta.get("use_landmark_prior", 0))
    lora_r = int(meta.get("lora_r", 16))
    num_hyp = int(meta.get("num_hypotheses", 8))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(args.model_path)
    collator = Module1Collator(processor, num_hypotheses=num_hyp, max_landmarks=4, use_landmark_prior=use_lm)
    model = EvidentialLocalGrounder(
        model_path=args.model_path,
        num_hypotheses=num_hyp,
        max_landmarks=4,
        use_landmark_prior=use_lm,
        lora_r=lora_r,
        lora_alpha=lora_r * 2,
        gradient_checkpointing=False,
    )
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    assert len(unexpected) == 0
    model = model.to(device).eval()

    mem_cfg = MemoryConfig(mode="full_v2")
    plan_cfg = CleanPlannerConfig(
        mode="lookahead",
        posterior_mode="simple_logodds",
        p_loc=0.43,
        use_visual_stop_gate=bool(args.use_visual_stop_gate),
        max_steps=200,
        obs_stride_m=25.0,
    )
    planner = CleanEvidentialLookaheadPlanner(plan_cfg)

    sync_timing = bool(args.measure_timing) and torch.cuda.is_available()
    t_m1_ms: List[float] = []
    t_m2_ms: List[float] = []
    t_m3_ms: List[float] = []
    t_ep_s: List[float] = []
    records: List[Dict[str, object]] = []

    # Warmup 2 dummy calls if measuring timing
    if sync_timing and shard_ep_ids:
        ep0 = all_episodes[shard_ep_ids[0]]
        sc0 = f"{ep0['area']}_block_{ep0['block']}"
        sx0, sy0, _ = parse_start_pose(ep0["trajectory"][0])
        for _ in range(2):
            _ = infer_single_frame(model, collator, store, sc0, sx0, sy0, ep0["descriptions"][0], [], ablation=ablation)
        torch.cuda.synchronize()

    for idx_i, ep_idx in enumerate(shard_ep_ids, start=1):
        ep = all_episodes[ep_idx]
        sc = f"{ep['area']}_block_{ep['block']}"
        oid = int(ep["object_ids"][0])
        aid = int(ep["ann_ids"][0])
        desc = ep["descriptions"][0]
        obj = store.raw_objects[sc][str(oid)]
        gt_x, gt_y = float(obj["position"][0]), float(obj["position"][1])

        lms = store.match_episode_landmarks(sc, oid, aid, desc, max_landmarks=4)
        lms_p = perturb_landmarks(lms, shift_m=args.shift_m, drop_prob=args.drop_prob, seed=args.pert_seed, ep_idx=ep_idx)
        lm_contours = [lm.contour for lm in lms_p]

        bounds = store.get_scene_bounds(sc)
        sx, sy, syaw = parse_start_pose(ep["trajectory"][0])

        t_ep0 = time.perf_counter()
        mem = EvidentialSpatialMemory(bounds, mem_cfg)
        lm_prior = build_landmark_prior(mem, lm_contours)
        ctrl = OfficialDiscreteController(sx, sy, syaw, max_steps=200)

        n_views = 0
        reason = "budget_exhausted"

        if sync_timing:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        a0, b0, v0, _ = infer_single_frame(model, collator, store, sc, ctrl.x, ctrl.y, desc, lms_p, ablation=ablation)
        if sync_timing:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        mem.update(ctrl.x, ctrl.y, a0, b0, valid_pixel_local=v0)
        t2 = time.perf_counter()
        if sync_timing:
            t_m1_ms.append((t1 - t0) * 1000.0)
            t_m2_ms.append((t2 - t1) * 1000.0)
        n_views += 1

        while ctrl.steps < ctrl.max_steps and not ctrl.stopped:
            if ctrl.steps >= ctrl.max_steps - 1:
                reason = "budget_stop"
                ctrl.stop()
                break
            td0 = time.perf_counter()
            dec = planner.decide(mem, lm_prior, (sx, sy), ctrl.x, ctrl.y, ctrl.yaw, ctrl.steps, ctrl.path_length)
            td1 = time.perf_counter()
            if sync_timing:
                t_m3_ms.append((td1 - td0) * 1000.0)

            wx, wy = dec["target_xy"]
            d_type = dec["decision"]
            if d_type == "STOP":
                reason = str(dec["reason"])
                ctrl.stop()
                break
            elif d_type == "BUDGET_COMMIT":
                reason = "budget_commit"
                max_move = max(0, ctrl.max_steps - ctrl.steps - 1)
                ctrl.step_toward(wx, wy, max_travel_m=1000.0, stop_dist_m=5.0, max_action_steps=max_move)
                ctrl.stop()
                break
            else:
                prev_steps = ctrl.steps
                max_move = max(0, ctrl.max_steps - ctrl.steps - 1)
                ctrl.step_toward(wx, wy, max_travel_m=plan_cfg.obs_stride_m, stop_dist_m=plan_cfg.arrival_tol_m, max_action_steps=max_move)
                if ctrl.steps == prev_steps:
                    reason = "stall_stop"
                    ctrl.stop()
                    break
                if ctrl.steps >= ctrl.max_steps - 1:
                    reason = "budget_stop"
                    ctrl.stop()
                    break
                if sync_timing:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                a, b, v, _ = infer_single_frame(model, collator, store, sc, ctrl.x, ctrl.y, desc, lms_p, ablation=ablation)
                if sync_timing:
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                mem.update(ctrl.x, ctrl.y, a, b, valid_pixel_local=v)
                t2 = time.perf_counter()
                if sync_timing:
                    t_m1_ms.append((t1 - t0) * 1000.0)
                    t_m2_ms.append((t2 - t1) * 1000.0)
                n_views += 1

        if not ctrl.stopped:
            ctrl.stop()
        t_ep1 = time.perf_counter()
        if sync_timing:
            t_ep_s.append(t_ep1 - t_ep0)

        m = ctrl.compute_metrics(gt_x, gt_y, thresh_m=20.0)
        m["ep_idx"] = ep_idx
        m["scene"] = sc
        m["reason"] = reason
        m["n_views"] = float(n_views)
        m["n_lm_orig"] = len(lms)
        m["n_lm_pert"] = len(lms_p)
        records.append(m)

    payload = {
        "mode": "lanav",
        "use_visual_stop_gate": int(args.use_visual_stop_gate),
        "shift_m": float(args.shift_m),
        "drop_prob": float(args.drop_prob),
        "pert_seed": int(args.pert_seed),
        "shard_id": int(args.shard_id),
        "num_shards": int(args.num_shards),
        "n": len(records),
        "records": records,
    }
    if sync_timing:
        payload["timing"] = {
            "m1_ms": t_m1_ms,
            "m2_ms": t_m2_ms,
            "m3_ms": t_m3_ms,
            "ep_s": t_ep_s,
        }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    sr = 100.0 * float(np.mean([r["sr"] for r in records]))
    spl = 100.0 * float(np.mean([r["spl"] for r in records]))
    ne = float(np.mean([r["ne"] for r in records]))
    print(
        f"[S{args.shard_id} gate={args.use_visual_stop_gate} shift={args.shift_m:.0f}m drop={args.drop_prob:.2f} s={args.pert_seed}] "
        f"n={len(records)} NE={ne:.2f}m SR={sr:.2f}% SPL={spl:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
