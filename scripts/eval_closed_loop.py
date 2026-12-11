"""
End-to-End Real Closed-Loop CityNav Evaluator (Module 1 + Module 2 + Module 3).

Runs REAL Module 1 neural inference on cropped CityNav orthophotos at every outer viewpoint,
fuses evidential fields via Module 2 (zero-hyperparameter Spatial Evidence Memory), and executes
planar discrete flight (4 planar actions within official CityNav 6-action space) via Module 3
(Evidence-Guided Lookahead Planning).

Supports deterministic multi-GPU sharding (--num_shards / --shard_id) and verified per-episode
JSONL logging (--out_jsonl) with config/ID metadata guards for exact 95% bootstrap CIs and paired McNemar testing.
Strictly evaluates on `val_seen` or `val_unseen` during development (test_unseen sealed).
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
from typing import Dict, List

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor


from lanav.data.citynav_data import SceneAssetStore, compute_landmark_geo_features
from lanav.data.landmark_prompt import OVERLAY_COLORS, draw_landmarks_on_rgb
from lanav.mapping.spatial_memory import EvidentialSpatialMemory, MemoryConfig
from lanav.models.evidence_vlm import EvidentialLocalGrounder, Module1Collator
from scripts.train_m1 import patch_fixed_e_view, patch_wo_anchor_emb, patch_wo_presence
from lanav.planning.controller import (
    EvidentialLookaheadPlanner,
    OfficialDiscreteController,
    PlannerConfig,
    build_landmark_prior,
)
from lanav.planning.active_planner import CleanEvidentialLookaheadPlanner, CleanPlannerConfig


def parse_start_pose(traj0: list) -> tuple[float, float, float]:
    """Match official CityNav MTurkTrajectory.__post_init__ for both 5D and 6D trajectory entries."""
    sx, sy = float(traj0[0]), float(traj0[1])
    if len(traj0) == 5:
        syaw = float(traj0[3])
    elif len(traj0) >= 6:
        dx, dy = float(traj0[3]), float(traj0[4])
        syaw = math.atan2(dy, dx) if (abs(dx) + abs(dy) > 1e-8) else 0.0
    else:
        syaw = 0.0
    return sx, sy, syaw


@torch.no_grad()
def infer_single_frame(
    model: EvidentialLocalGrounder,
    collator: Module1Collator,
    store: SceneAssetStore,
    scene: str,
    cx: float,
    cy: float,
    description: str,
    landmarks: list,
    max_landmarks: int = 4,
    ablation: str = "none",
    const_e_override: float = -1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run one real Module 1 forward pass at UAV pose (cx, cy) -> (alpha_32, beta_32, valid_32, p_pres)."""
    rgb = store.crop_north_up(scene, cx, cy, half_size=50.0, out_size=512)
    # Compute valid pixel mask strictly on raw RGB before any contour overlay
    valid_px = (rgb.sum(axis=-1) > 0).astype(np.float32)
    valid_32 = cv2.resize(valid_px, (32, 32), interpolation=cv2.INTER_AREA)

    lm_geo_grid = np.zeros((max_landmarks, 256, 6), dtype=np.float32)
    lm_geo_summary = np.zeros((max_landmarks, 4), dtype=np.float32)
    lm_valid = np.zeros((max_landmarks,), dtype=np.float32)
    lm_names: List[str] = []
    desc_in = description

    if ablation.startswith("pixel_draw"):
        if landmarks:
            rgb_out, legend = draw_landmarks_on_rgb(rgb, landmarks, cx, cy, half_size=50.0, max_landmarks=max_landmarks)
            desc_in = "Landmarks overlaid on image: " + "; ".join(legend) + ". " + description
        else:
            rgb_out = rgb
    elif ablation == "dual_scale":
        if landmarks:
            rgb_out, _ = draw_landmarks_on_rgb(rgb, landmarks, cx, cy, half_size=50.0, max_landmarks=max_landmarks)
            for l_idx, lm in enumerate(landmarks[:max_landmarks]):
                g_grid, g_sum = compute_landmark_geo_features(lm.contour, cx, cy, half_size=50.0, grid_size=16)
                lm_geo_grid[l_idx] = g_grid
                lm_geo_summary[l_idx] = g_sum
                lm_valid[l_idx] = 1.0
                cname, _ = OVERLAY_COLORS[l_idx % len(OVERLAY_COLORS)]
                pts = lm.contour
                in_rgb = False
                if pts is not None and len(pts) >= 3:
                    px = ((pts[:, 0] - (cx - 50.0)) / 100.0) * 512.0
                    py = (((cy + 50.0) - pts[:, 1]) / 100.0) * 512.0
                    in_rgb = not (px.max() < 0 or px.min() >= 512.0 or py.max() < 0 or py.min() >= 512.0)
                lm_names.append(f"{lm.name} ({cname})" if in_rgb else lm.name)
        else:
            rgb_out = rgb
    else:
        rgb_out = rgb
        for l_idx, lm in enumerate(landmarks[:max_landmarks]):
            g_grid, g_sum = compute_landmark_geo_features(lm.contour, cx, cy, half_size=50.0, grid_size=16)
            lm_geo_grid[l_idx] = g_grid
            lm_geo_summary[l_idx] = g_sum
            lm_valid[l_idx] = 1.0
            lm_names.append(lm.name)

    pil_img = Image.fromarray(rgb_out)

    item = {
        "image": pil_img,
        "description": desc_in,
        "lm_names": lm_names,
        "lm_geo_grid": torch.from_numpy(lm_geo_grid),
        "lm_geo_summary": torch.from_numpy(lm_geo_summary),
        "lm_valid": torch.from_numpy(lm_valid),
        "target_mask": torch.zeros((32, 32), dtype=torch.float32),
        "target_dist": torch.zeros((32, 32), dtype=torch.float32),
        "is_present": torch.tensor(0.0, dtype=torch.float32),
        "valid_ratio": torch.tensor(float(valid_px.mean()), dtype=torch.float32),
        "target_rel_xy": torch.zeros((2,), dtype=torch.float32),
        "regime": "eval",
        "scene": scene,
        "episode_idx": 0,
    }
    batch = collator([item])
    out = model(batch)
    alpha_32 = out["alpha"][0].cpu().numpy().astype(np.float32)
    beta_32 = out["beta"][0].cpu().numpy().astype(np.float32)
    if const_e_override > 0.0:
        # Pure runtime e_t ablation: keep identical trained weights & spatial probabilities, replace dynamic e_t with constant
        e_orig = np.maximum(alpha_32 + beta_32, 1e-8)
        p_j = np.clip(alpha_32 / e_orig, 0.0, 1.0)
        alpha_32 = (const_e_override * p_j).astype(np.float32)
        beta_32 = (const_e_override * (1.0 - p_j)).astype(np.float32)
    p_pres = float(out["p_pres"][0].cpu().item())
    return alpha_32, beta_32, valid_32, p_pres


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--model_path", type=str, default=os.environ.get("QWEN_MODEL_PATH", "Qwen/Qwen3-VL-4B-Instruct"))
    parser.add_argument("--split", type=str, default="val_unseen", choices=["val_seen", "val_unseen", "test_unseen"])
    parser.add_argument("--max_episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mem_mode", type=str, default="full", choices=["full", "full_v2", "no_conflict_v2", "no_conflict", "no_dedup", "bki_sum", "dempster", "overwrite"])
    parser.add_argument("--planner_version", type=str, default="v2", choices=["v1", "v2"])
    parser.add_argument("--plan_mode", type=str, default="lookahead", choices=["lookahead", "evidential_nbv", "greedy_nbv"])
    parser.add_argument("--post_mode", type=str, default="sl_bayes", choices=["simple_logodds", "simple_beta", "sl_diss", "sl_pow", "sl_bf", "sym_ab", "sl_bayes", "sl_strength"])
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--p_loc", type=float, default=0.43)
    parser.add_argument("--use_contested_stop", type=int, default=1, choices=[0, 1])
    parser.add_argument("--use_visual_stop_gate", type=int, default=1, choices=[0, 1], help="0 disables A/(A+1) visual stopping gate (P_conf = P_t)")
    parser.add_argument("--greedy_stop_thresh", type=float, default=0.50, help="Stopping threshold for greedy_nbv baseline")
    parser.add_argument("--use_m3_lm_prior", type=int, default=-1, choices=[-1, 0, 1], help="-1=auto(follow M1 lm), 0=disable M3 pi_0, 1=force enable M3 pi_0")
    parser.add_argument("--const_e_override", type=float, default=-1.0, help=">0 overrides runtime e_t to constant on same checkpoint (pure e_t ablation)")
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--obs_stride_m", type=float, default=25.0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--out_json", type=str, default="")
    parser.add_argument("--out_jsonl", type=str, default="")
    parser.add_argument("--resume", action="store_true", help="Resume from existing --out_jsonl after strict config/ID verification")
    args = parser.parse_args()

    assert 0 <= args.shard_id < args.num_shards, f"Invalid shard {args.shard_id}/{args.num_shards}"

    # Strict version-vs-option validation (reject any silent fallback!)
    if args.planner_version == "v2":
        if args.plan_mode not in CleanEvidentialLookaheadPlanner.VALID_MODES:
            raise ValueError(f"planner_version=v2 does not support plan_mode={args.plan_mode!r}")
        if args.post_mode not in CleanEvidentialLookaheadPlanner.VALID_POST_MODES:
            raise ValueError(
                f"planner_version=v2 does not support post_mode={args.post_mode!r}; "
                f"use one of {CleanEvidentialLookaheadPlanner.VALID_POST_MODES}"
            )
        if args.horizon != 1:
            raise ValueError(f"planner_version=v2 is strictly 1-step lookahead (got horizon={args.horizon})")
    else:
        if args.plan_mode not in EvidentialLookaheadPlanner.VALID_MODES:
            raise ValueError(
                f"planner_version=v1 does not support plan_mode={args.plan_mode!r}; "
                f"use one of {EvidentialLookaheadPlanner.VALID_MODES}"
            )
        if args.post_mode not in EvidentialLookaheadPlanner.VALID_POST_MODES:
            raise ValueError(
                f"planner_version=v1 does not support post_mode={args.post_mode!r}; "
                f"use one of {EvidentialLookaheadPlanner.VALID_POST_MODES}"
            )

    device = torch.device("cuda:0")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    meta = ckpt.get("meta", {})
    use_lm = bool(meta.get("use_landmark_prior", 1))
    ablation = str(meta.get("ablation", "none"))
    num_hyp = int(meta.get("num_hypotheses", 8))
    lora_r = int(meta.get("lora_r", 16))
    resolved_m3_lm_prior = (use_lm or ablation.startswith("pixel_draw")) if args.use_m3_lm_prior < 0 else bool(args.use_m3_lm_prior)

    effective_config = {
        "ckpt": str(Path(args.ckpt).resolve()),
        "model_path": str(Path(args.model_path).resolve()),
        "ablation": ablation,
        "use_landmark_prior": int(use_lm),
        "use_m3_lm_prior": int(resolved_m3_lm_prior),
        "split": args.split,
        "max_episodes": int(args.max_episodes),
        "seed": int(args.seed),
        "mem_mode": args.mem_mode,
        "planner_version": args.planner_version,
        "plan_mode": args.plan_mode,
        "post_mode": args.post_mode,
        "horizon": int(args.horizon),
        "p_loc": float(args.p_loc),
        "use_contested_stop": int(args.use_contested_stop),
        "use_visual_stop_gate": int(args.use_visual_stop_gate),
        "greedy_stop_thresh": float(args.greedy_stop_thresh),
        "const_e_override": float(args.const_e_override),
        "max_steps": int(args.max_steps),
        "obs_stride_m": float(args.obs_stride_m),
    }

    print(
        f"[Real Closed-Loop Eval] split={args.split} max_eps={args.max_episodes} shard={args.shard_id}/{args.num_shards} "
        f"ckpt={args.ckpt} (use_lm={use_lm} ablation={ablation} m3_pi0={int(resolved_m3_lm_prior)}) "
        f"mem={args.mem_mode} planner={args.planner_version}/{args.plan_mode} "
        f"post={args.post_mode} H={args.horizon} p_loc={args.p_loc} stride={args.obs_stride_m}m",
        flush=True,
    )

    store = SceneAssetStore()
    all_episodes = store.load_split_episodes(args.split)
    if args.max_episodes > 0 and args.max_episodes < len(all_episodes):
        rng = np.random.default_rng(args.seed)
        sel = rng.choice(len(all_episodes), size=args.max_episodes, replace=False)
        sel.sort()
        indexed_episodes = [(int(i), all_episodes[int(i)]) for i in sel]
    else:
        indexed_episodes = [(i, ep) for i, ep in enumerate(all_episodes)]

    # Deterministic strided sharding across GPUs (balanced across scenes & difficulties)
    if args.num_shards > 1:
        indexed_episodes = indexed_episodes[args.shard_id :: args.num_shards]

    scenes = sorted({f"{e['area']}_block_{e['block']}" for _, e in indexed_episodes})
    store.preload_scenes(scenes)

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
    if ablation in ("wo_edl", "pixel_draw_wo_edl"):
        patch_fixed_e_view(model, const_e=3.0)
    elif ablation == "wo_anchor_emb":
        patch_wo_anchor_emb(model)
    elif ablation in ("wo_presence", "pixel_draw_wo_presence"):
        patch_wo_presence(model)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    assert len(unexpected) == 0, f"Unexpected keys in ckpt: {unexpected[:5]}"
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    missing_trainable = sorted(set(missing) & trainable_names)
    assert len(missing_trainable) == 0, f"Missing trainable keys in ckpt: {missing_trainable[:5]}"
    model = model.to(device).eval()

    mem_cfg = MemoryConfig(mode=args.mem_mode)
    if args.planner_version == "v2":
        plan_cfg = CleanPlannerConfig(
            mode=args.plan_mode,
            posterior_mode=args.post_mode,
            p_loc=args.p_loc,
            use_diss_stop=bool(args.use_contested_stop),
            use_visual_stop_gate=bool(args.use_visual_stop_gate),
            greedy_stop_thresh=float(args.greedy_stop_thresh),
            max_steps=args.max_steps,
            obs_stride_m=args.obs_stride_m,
        )
        planner = CleanEvidentialLookaheadPlanner(plan_cfg)
    else:
        plan_cfg = PlannerConfig(
            mode=args.plan_mode,
            posterior_mode=args.post_mode,
            horizon=args.horizon,
            p_loc=args.p_loc,
            use_contested_stop=bool(args.use_contested_stop),
            max_steps=args.max_steps,
            obs_stride_m=args.obs_stride_m,
        )
        planner = EvidentialLookaheadPlanner(plan_cfg)

    all_metrics: List[Dict[str, object]] = []
    stop_reasons: Dict[str, int] = {}
    done_ids = set()
    t0 = time.time()

    expected_shard_ids = sorted(ep_id for ep_id, _ in indexed_episodes)
    expected_shard_set = set(expected_shard_ids)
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
        if args.resume and p_jl.exists() and p_jl.stat().st_size > 0:
            if not meta_path.exists():
                raise RuntimeError(
                    f"Refusing unsafe --resume on {p_jl}: missing companion {meta_path}. "
                    "Use a clean --out_dir or disable --resume."
                )
            prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if prev_meta.get("effective_config") != effective_config:
                raise RuntimeError(
                    f"Config mismatch on --resume for {p_jl}!\n"
                    f"  saved  : {prev_meta.get('effective_config')}\n"
                    f"  current: {effective_config}"
                )
            if prev_meta.get("expected_ep_ids") != expected_shard_ids:
                raise RuntimeError(f"Shard episode ID set mismatch on --resume for {p_jl}!")
            clean_lines = []
            with open(p_jl, "r", encoding="utf-8") as rf:
                for raw in rf:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        rec = json.loads(raw)
                        eid = int(rec["ep_idx"])
                    except Exception:
                        continue
                    if eid not in expected_shard_set:
                        raise RuntimeError(f"Foreign ep_idx={eid} found in {p_jl} (not in expected shard IDs)")
                    if eid not in done_ids:
                        done_ids.add(eid)
                        all_metrics.append(rec)
                        rsn = str(rec.get("reason", "unknown"))
                        stop_reasons[rsn] = stop_reasons.get(rsn, 0) + 1
                        clean_lines.append(json.dumps(rec))
            with open(p_jl, "w", encoding="utf-8") as wf:
                for cl in clean_lines:
                    wf.write(cl + "\n")
            print(f"[S{args.shard_id}] Verified & resumed {len(done_ids)} completed episodes from {p_jl}", flush=True)
            jsonl_fh = open(p_jl, "a", encoding="utf-8")
        else:
            meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
            jsonl_fh = open(p_jl, "w", encoding="utf-8")

    n_total = len(indexed_episodes)
    n_new = 0
    for idx, (ep_orig_idx, ep) in enumerate(indexed_episodes, start=1):
        if ep_orig_idx in done_ids:
            continue
        sc = f"{ep['area']}_block_{ep['block']}"
        oid = int(ep["object_ids"][0])
        aid = int(ep["ann_ids"][0])
        desc = ep["descriptions"][0]
        obj = store.raw_objects[sc][str(oid)]
        gt_x, gt_y = float(obj["position"][0]), float(obj["position"][1])

        lms = store.match_episode_landmarks(sc, oid, aid, desc, max_landmarks=4)
        lm_contours = [lm.contour for lm in lms] if resolved_m3_lm_prior else []
        bounds = store.get_scene_bounds(sc)
        sx, sy, syaw = parse_start_pose(ep["trajectory"][0])
        sz = float(ep["trajectory"][0][2])
        tpos = ep.get("target_positions", [])
        if tpos:
            tx_3d, ty_3d, tz_3d = float(tpos[-1][0]), float(tpos[-1][1]), float(tpos[-1][2])
        else:
            tx_3d, ty_3d, tz_3d = gt_x, gt_y, float(obj["position"][2])

        mem = EvidentialSpatialMemory(bounds, mem_cfg)
        lm_prior = build_landmark_prior(mem, lm_contours)
        ctrl = OfficialDiscreteController(sx, sy, syaw, max_steps=args.max_steps)

        n_views = 0
        n_verify = 0
        reason = "budget_exhausted"

        # Initial observation at start pose
        a0, b0, v0, _ = infer_single_frame(
            model, collator, store, sc, ctrl.x, ctrl.y, desc, lms,
            ablation=ablation, const_e_override=args.const_e_override,
        )
        mem.update(ctrl.x, ctrl.y, a0, b0, valid_pixel_local=v0)
        n_views += 1

        while ctrl.steps < ctrl.max_steps and not ctrl.stopped:
            if ctrl.steps >= ctrl.max_steps - 1:
                reason = "budget_stop"
                ctrl.stop()
                break
            dec = planner.decide(mem, lm_prior, (sx, sy), ctrl.x, ctrl.y, ctrl.yaw, ctrl.steps, ctrl.path_length)
            wx, wy = dec["target_xy"]
            d_type = dec["decision"]

            if d_type == "STOP":
                reason = str(dec["reason"])
                ctrl.stop()
                break
            elif d_type == "BUDGET_COMMIT":
                reason = "budget_commit"
                # Reserve 1 action step for explicit STOP so BUDGET_COMMIT never exhausts max_steps without STOP
                max_move = max(0, ctrl.max_steps - ctrl.steps - 1)
                ctrl.step_toward(wx, wy, max_travel_m=1000.0, stop_dist_m=5.0, max_action_steps=max_move)
                ctrl.stop()
                break
            else:
                # APPROACH, VERIFY, and EXPLORE all reserve >=1 final action step for explicit STOP
                if d_type == "VERIFY":
                    n_verify += 1
                prev_steps = ctrl.steps
                max_move = max(0, ctrl.max_steps - ctrl.steps - 1)
                ctrl.step_toward(
                    wx, wy, max_travel_m=plan_cfg.obs_stride_m, stop_dist_m=plan_cfg.arrival_tol_m, max_action_steps=max_move
                )
                if ctrl.steps == prev_steps:
                    reason = "stall_stop"
                    ctrl.stop()
                    break
                if ctrl.steps >= ctrl.max_steps - 1:
                    reason = "budget_stop"
                    ctrl.stop()
                    break
                a, b, v, _ = infer_single_frame(
                    model, collator, store, sc, ctrl.x, ctrl.y, desc, lms,
                    ablation=ablation, const_e_override=args.const_e_override,
                )
                mem.update(ctrl.x, ctrl.y, a, b, valid_pixel_local=v)
                n_views += 1

        if not ctrl.stopped:
            ctrl.stop()

        m = ctrl.compute_metrics(gt_x, gt_y, thresh_m=20.0)
        m["ep_idx"] = ep_orig_idx
        m["scene"] = sc
        m["reason"] = reason
        m["n_views"] = float(n_views)
        m["n_verify"] = float(n_verify)
        d_start_2d = math.hypot(gt_x - sx, gt_y - sy)
        # Official CityNav difficulty split uses 3D Euclidean start-to-target distance (mturk_trajectory.py)
        d_start_3d = math.sqrt((tx_3d - sx) ** 2 + (ty_3d - sy) ** 2 + (tz_3d - sz) ** 2)
        m["dist_start_to_target"] = float(d_start_3d)
        m["dist_start_to_target_2d"] = float(d_start_2d)
        m["difficulty"] = "easy" if d_start_3d <= 171.0 else ("medium" if d_start_3d <= 258.0 else "hard")
        all_metrics.append(m)
        stop_reasons[reason] = stop_reasons.get(reason, 0) + 1

        if jsonl_fh is not None:
            jsonl_fh.write(json.dumps(m) + "\n")
            jsonl_fh.flush()

        n_new += 1
        n_done = len(all_metrics)
        log_every = 50 if n_total >= 250 else 20
        if n_done % log_every == 0 or idx == n_total:
            ne = float(np.mean([x["ne"] for x in all_metrics]))
            sr = float(np.mean([x["sr"] for x in all_metrics])) * 100.0
            osr = float(np.mean([x["osr"] for x in all_metrics])) * 100.0
            spl = float(np.mean([x["spl"] for x in all_metrics])) * 100.0
            st = float(np.mean([x["steps"] for x in all_metrics]))
            nv = float(np.mean([x["n_views"] for x in all_metrics]))
            elapsed = time.time() - t0
            eta_min = (elapsed / max(n_new, 1)) * max(0, n_total - n_done) / 60.0
            print(
                f"[S{args.shard_id}] Ep {n_done:4d}/{n_total} | NE={ne:5.1f}m SR={sr:5.2f}% OSR={osr:5.2f}% SPL={spl:5.2f}% "
                f"| steps={st:5.1f} views={nv:4.1f} | {elapsed/60:.1f}m (ETA {eta_min:.1f}m) | stops={stop_reasons}",
                flush=True,
            )

    if jsonl_fh is not None:
        jsonl_fh.close()

    by_diff = {}
    for diff in ("easy", "medium", "hard"):
        sub = [x for x in all_metrics if x["difficulty"] == diff]
        if sub:
            by_diff[diff] = {
                "n": len(sub),
                "NE": float(np.mean([x["ne"] for x in sub])),
                "SR": float(np.mean([x["sr"] for x in sub])) * 100.0,
                "OSR": float(np.mean([x["osr"] for x in sub])) * 100.0,
                "SPL": float(np.mean([x["spl"] for x in sub])) * 100.0,
            }

    summary = {
        "args": vars(args),
        "effective_config": effective_config,
        "n_episodes": len(all_metrics),
        "NE": float(np.mean([x["ne"] for x in all_metrics])),
        "SR": float(np.mean([x["sr"] for x in all_metrics])) * 100.0,
        "OSR": float(np.mean([x["osr"] for x in all_metrics])) * 100.0,
        "SPL": float(np.mean([x["spl"] for x in all_metrics])) * 100.0,
        "avg_steps": float(np.mean([x["steps"] for x in all_metrics])),
        "avg_views": float(np.mean([x["n_views"] for x in all_metrics])),
        "executed_stop_rate": float(np.mean([1.0 if x.get("executed_stop", False) else 0.0 for x in all_metrics])) * 100.0,
        "by_difficulty": by_diff,
        "stop_reasons": stop_reasons,
        "elapsed_s": time.time() - t0,
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    print("FINAL SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
