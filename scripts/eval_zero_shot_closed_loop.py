"""
B2 Same-Interface Zero-Shot VLM Closed-Loop Baseline (Zero-Shot Qwen3-VL-4B-Instruct).

Evaluates the exact same frozen base VLM (Qwen3-VL-4B-Instruct) with the exact same visual
input interface, landmark prior, discrete 4-planar-action controller, 200-step budget, and
2D XY (<= 20 m) / straight-line SPL scorer as LANav — WITHOUT any fine-tuning, WITHOUT
Module 2 evidential memory, and WITHOUT Module 3 expected-SPL lookahead:

  - Same official CityNav splits & deterministic sharding (--num_shards / --shard_id)
  - Same north-up 512x512 RGB crop (100 m x 100 m FOV) + same color-coded landmark contour
    overlay & textual legend (--variant anchor, default; or --variant raw)
  - Same audited zero-shot prompt (build_prompt_text) & strict JSON parser (parse_json_response)
    used in Module 1 offline evaluation (eval_zero_shot_full.py)
  - Same landmark spatial prior pi_0(x) guiding unexplored-FOV greedy search so the zero-shot
    agent systematically searches around referenced landmarks without revisiting empty patches
  - Same OfficialDiscreteController (5 m forward, 30 deg turn = 1 step each, explicit STOP =
    1 step, 200-step budget, guaranteed executed_stop=True)
  - Same .jsonl + .meta.json format compatible with merge_eval.py --require_meta

Two clean stopping policies (--zs_policy):
  - direct_commit   (default): Standard VLFM / GeoNav-style goal commit. As soon as Zero-Shot
                               detects the target (parsed_ok & present & p_pres >= stop_thresh),
                               fly directly to the predicted world coordinates and execute STOP.
  - reverify_commit          : Upon detection from afar (> arrival_tol_m), advance obs_stride_m
                               toward the predicted coordinates and re-query the VLM until
                               confirmed within arrival_tol_m (or budget commit).
"""

from __future__ import annotations
import argparse
import json
import math
import os
import sys
from pathlib import Path as _RepoPath
_REPO_ROOT = str(_RepoPath(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration


from lanav.data.citynav_data import SceneAssetStore
from scripts.eval_closed_loop import parse_start_pose
from scripts.eval_landmark_centroid import select_landmark_goal
from lanav.data.landmark_prompt import draw_landmarks_on_rgb, parse_json_response
from scripts.eval_zero_shot_m1 import build_prompt_text
from lanav.mapping.spatial_memory import EvidentialSpatialMemory, MemoryConfig
from scripts.merge_and_stats import summarize_records
from lanav.planning.controller import (
    OfficialDiscreteController,
    build_landmark_prior,
    exact_discrete_flight_cost,
    exact_discrete_flight_cost_full,
)


def compute_view_novelty(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    visited_centers: List[Tuple[float, float]],
    fov_half_m: float = 50.0,
) -> np.ndarray:
    """Exact per-viewpoint footprint novelty (1 - max_k IoU(FOV(v), FOV(c_k))) in [0, 1]."""
    if not visited_centers:
        return np.ones_like(grid_x, dtype=np.float32)
    side = 2.0 * fov_half_m
    area = side * side
    max_iou = np.zeros_like(grid_x, dtype=np.float32)
    for px, py in visited_centers:
        ox = np.maximum(0.0, side - np.abs(grid_x - px))
        oy = np.maximum(0.0, side - np.abs(grid_y - py))
        inter = ox * oy
        iou = inter / np.maximum(2.0 * area - inter, 1e-6)
        max_iou = np.maximum(max_iou, iou)
    return np.clip(1.0 - max_iou, 0.0, 1.0).astype(np.float32)


def select_next_search_view(
    mem: EvidentialSpatialMemory,
    lm_prior: np.ndarray,
    visited_centers: List[Tuple[float, float]],
    cur_x: float,
    cur_y: float,
    arrival_tol_m: float = 7.5,
    max_candidates: int = 10,
) -> Optional[Tuple[float, float]]:
    """
    Greedy unexplored-FOV landmark-prior search (same candidate extraction & distance weighting
    as greedy_nbv, operating purely on landmark prior pi_0 + visited FOV novelty).
    """
    fov_w = 2.0 * mem.cfg.fov_half_m
    novelty = compute_view_novelty(mem.grid_x, mem.grid_y, visited_centers, fov_half_m=mem.cfg.fov_half_m)
    ksize = max(1, int(round(fov_w / mem.cfg.resolution_m)))
    if ksize % 2 == 0:
        ksize += 1
    foot_prior = cv2.boxFilter(
        lm_prior.astype(np.float32),
        ddepth=cv2.CV_32F,
        ksize=(ksize, ksize),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    dist_cur = np.sqrt((mem.grid_x - cur_x) ** 2 + (mem.grid_y - cur_y) ** 2)
    cand_score = np.where(
        mem.valid_scene_mask & (dist_cur > arrival_tol_m) & (novelty > 1e-3),
        novelty * foot_prior,
        -1.0,
    )

    cands: List[Tuple[float, float, float]] = []
    nms_r2 = (0.5 * fov_w) ** 2
    work = cand_score.copy()
    for _ in range(max_candidates):
        flat_b = int(np.argmax(work))
        if float(work.flat[flat_b]) <= 1e-6:
            break
        rb, cb = divmod(flat_b, mem.W)
        vx, vy = float(mem.grid_x[rb, cb]), float(mem.grid_y[rb, cb])
        cands.append((vx, vy, float(novelty[rb, cb])))
        d2 = (mem.grid_x - vx) ** 2 + (mem.grid_y - vy) ** 2
        work[d2 <= nms_r2] = -1.0

    if not cands:
        return None

    h_fov = mem.cfg.fov_half_m
    best_sc = -1.0
    best_xy: Optional[Tuple[float, float]] = None
    for vx, vy, nov in cands:
        mask = (np.abs(mem.grid_x - vx) <= h_fov) & (np.abs(mem.grid_y - vy) <= h_fov)
        sc = (nov * float(lm_prior[mask].sum())) / (math.hypot(vx - cur_x, vy - cur_y) + fov_w)
        if sc > best_sc:
            best_sc = sc
            best_xy = (vx, vy)
    return best_xy


@torch.no_grad()
def infer_zero_shot_frame(
    model,
    processor,
    store: SceneAssetStore,
    scene: str,
    cx: float,
    cy: float,
    description: str,
    landmarks: list,
    variant: str,
    device: torch.device,
    max_landmarks: int = 4,
    half_size: float = 50.0,
) -> Tuple[bool, bool, float, float, float, bool, np.ndarray]:
    """
    Run one Zero-Shot Qwen3-VL-4B-Instruct forward pass at (cx, cy).
    Returns (parsed_ok, pred_present, p_pres, x_norm, y_norm, contradiction, valid_32).
    """
    rgb = store.crop_north_up(scene, cx, cy, half_size=half_size, out_size=512)
    valid_px = (rgb.sum(axis=-1) > 0).astype(np.float32)
    valid_32 = cv2.resize(valid_px, (32, 32), interpolation=cv2.INTER_AREA)

    if variant == "anchor" and landmarks:
        rgb_vis, legend = draw_landmarks_on_rgb(
            rgb, landmarks, cx, cy, half_size=half_size, max_landmarks=max_landmarks
        )
    else:
        rgb_vis, legend = rgb, []

    prompt = build_prompt_text(description, legend, variant=variant)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    txt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[txt], images=[Image.fromarray(rgb_vis)], return_tensors="pt").to(device)
    in_len = inputs["input_ids"].shape[1]
    gen_ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
    out_txt = processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)[0]
    ok, pred_pres, p_pres, x_norm, y_norm, contradiction = parse_json_response(out_txt)
    return ok, pred_pres, float(p_pres), float(x_norm), float(y_norm), bool(contradiction), valid_32


def run_zero_shot_episode(
    infer_fn: Callable[[float, float], Tuple[bool, bool, float, float, float, bool, np.ndarray]],
    bounds: Tuple[float, float, float, float],
    landmarks: list,
    sx: float,
    sy: float,
    syaw: float,
    gt_x: float,
    gt_y: float,
    max_steps: int = 200,
    obs_stride_m: float = 25.0,
    arrival_tol_m: float = 7.5,
    stop_thresh: float = 0.5,
    zs_policy: str = "direct_commit",
    use_lm_search_prior: bool = True,
) -> Dict[str, object]:
    """
    Execute one closed-loop episode for Zero-Shot VLM using injected `infer_fn(cx, cy)`.
    Pure, deterministic, testable on CPU with mock predictors.
    """
    if zs_policy not in ("direct_commit", "reverify_commit"):
        raise ValueError(f"Unsupported zs_policy={zs_policy!r}")

    xmin, xmax, ymin, ymax = bounds
    mem = EvidentialSpatialMemory(bounds, MemoryConfig(mode="overwrite"))
    lm_contours = [lm.contour for lm in landmarks] if use_lm_search_prior else []
    lm_prior = build_landmark_prior(mem, lm_contours)
    prior_fallback = select_landmark_goal(landmarks, mem.grid_x, mem.grid_y, strategy="prior_peak") if use_lm_search_prior else None

    ctrl = OfficialDiscreteController(sx, sy, syaw, max_steps=max_steps)
    zeros_32 = np.zeros((32, 32), dtype=np.float32)
    visited_centers: List[Tuple[float, float]] = []

    n_views = 0
    n_parse_fail = 0
    n_contradictions = 0
    n_detected_views = 0
    n_reverify_calls = 0
    n_invalid_fov_views = 0
    pending_reverify = False
    best_sighting: Optional[Tuple[float, float, float]] = None  # (p_pres, wx, wy)
    reason = "budget_exhausted"

    def _fallback_xy() -> Tuple[float, float]:
        if best_sighting is not None:
            return best_sighting[1], best_sighting[2]
        if prior_fallback is not None:
            return prior_fallback
        return ctrl.x, ctrl.y

    def _commit_and_stop(tx: float, ty: float, arrived_reason: str, budget_reason: str) -> None:
        nonlocal reason
        max_move = max(0, ctrl.max_steps - ctrl.steps - 1)
        arrived = ctrl.step_toward(tx, ty, max_travel_m=1e6, stop_dist_m=5.0, max_action_steps=max_move)
        ctrl.stop()
        reason = arrived_reason if arrived else budget_reason

    while ctrl.steps < ctrl.max_steps and not ctrl.stopped:
        ok, pred_pres, p_pres, x_norm, y_norm, contradiction, valid_32 = infer_fn(ctrl.x, ctrl.y)
        n_views += 1
        if pending_reverify:
            n_reverify_calls += 1
            pending_reverify = False
        visited_centers.append((ctrl.x, ctrl.y))
        upd = mem.update(ctrl.x, ctrl.y, zeros_32, zeros_32, valid_pixel_local=valid_32)
        if upd.get("updated_cells", 0) == 0:
            n_invalid_fov_views += 1

        if not ok:
            n_parse_fail += 1
        if contradiction:
            n_contradictions += 1

        detected = bool(ok and pred_pres and (p_pres >= stop_thresh))
        pred_wx = float(np.clip(ctrl.x + (x_norm / 1000.0) * 100.0 - 50.0, xmin, xmax))
        pred_wy = float(np.clip(ctrl.y + 50.0 - (y_norm / 1000.0) * 100.0, ymin, ymax))

        # Strictly require parsed_ok AND present=True before admitting coordinates as fallback
        # (never admit coordinates from present=False frames, even under contradictory high confidence).
        if ok and pred_pres:
            if best_sighting is None or p_pres > best_sighting[0]:
                best_sighting = (p_pres, pred_wx, pred_wy)

        steps_left = max(0, ctrl.max_steps - ctrl.steps)
        if steps_left <= 1:
            reason = "budget_stop"
            ctrl.stop()
            break

        if detected:
            n_detected_views += 1
            dist_pred = math.hypot(pred_wx - ctrl.x, pred_wy - ctrl.y)
            if zs_policy == "direct_commit":
                _commit_and_stop(pred_wx, pred_wy, "zs_detect_stop", "zs_detect_budget_commit")
                break
            else:
                # reverify_commit: stop if already close; else advance one stride and re-query VLM
                if dist_pred <= arrival_tol_m:
                    reason = "zs_detect_stop"
                    ctrl.stop()
                    break
                steps_to_pred, _ = exact_discrete_flight_cost(ctrl.x, ctrl.y, ctrl.yaw, pred_wx, pred_wy, stop_dist_m=5.0)
                if steps_left <= steps_to_pred + 1:
                    _commit_and_stop(pred_wx, pred_wy, "zs_detect_stop", "zs_detect_budget_commit")
                    break
                prev_steps = ctrl.steps
                max_move = max(0, ctrl.max_steps - ctrl.steps - 1)
                ctrl.step_toward(
                    pred_wx, pred_wy, max_travel_m=obs_stride_m, stop_dist_m=arrival_tol_m, max_action_steps=max_move
                )
                if ctrl.steps == prev_steps:
                    reason = "zs_detect_stop"
                    ctrl.stop()
                    break
                pending_reverify = True
                continue

        # Not detected in current FOV -> check budget against fallback target, else search unexplored FOV
        fx, fy = _fallback_xy()
        steps_to_fb, _ = exact_discrete_flight_cost(ctrl.x, ctrl.y, ctrl.yaw, fx, fy, stop_dist_m=5.0)
        if steps_left <= steps_to_fb + 1:
            if math.hypot(fx - ctrl.x, fy - ctrl.y) <= arrival_tol_m:
                reason = "budget_stop"
                ctrl.stop()
            else:
                _commit_and_stop(fx, fy, "budget_commit", "budget_commit")
            break

        next_xy = select_next_search_view(
            mem, lm_prior, visited_centers, ctrl.x, ctrl.y, arrival_tol_m=arrival_tol_m, max_candidates=10
        )
        if next_xy is None:
            _commit_and_stop(fx, fy, "no_candidates_stop", "budget_commit")
            break

        tx, ty = next_xy
        # Exact discrete budget guard before stepping (same safeguard as planner_v2)
        dx_t, dy_t = tx - ctrl.x, ty - ctrl.y
        d_t = math.hypot(dx_t, dy_t)
        frac = min(1.0, obs_stride_m / max(d_t, 1e-6))
        nx, ny = ctrl.x + frac * dx_t, ctrl.y + frac * dy_t
        stride_s, _, ax, ay, ayaw = exact_discrete_flight_cost_full(ctrl.x, ctrl.y, ctrl.yaw, nx, ny, stop_dist_m=5.0)
        ret_s, _ = exact_discrete_flight_cost(ax, ay, ayaw, fx, fy, stop_dist_m=5.0)
        if steps_left - stride_s <= ret_s + 1:
            if math.hypot(fx - ctrl.x, fy - ctrl.y) <= arrival_tol_m:
                reason = "budget_stop"
                ctrl.stop()
            else:
                _commit_and_stop(fx, fy, "budget_commit", "budget_commit")
            break

        prev_steps = ctrl.steps
        max_move = max(0, ctrl.max_steps - ctrl.steps - 1)
        ctrl.step_toward(tx, ty, max_travel_m=obs_stride_m, stop_dist_m=arrival_tol_m, max_action_steps=max_move)
        if ctrl.steps == prev_steps:
            reason = "stall_stop"
            ctrl.stop()
            break

    if not ctrl.stopped:
        ctrl.stop()

    m = ctrl.compute_metrics(gt_x, gt_y, thresh_m=20.0)
    m["reason"] = reason
    m["n_views"] = float(n_views)
    m["n_verify"] = float(n_reverify_calls)
    m["n_parse_fail"] = int(n_parse_fail)
    m["n_contradictions"] = int(n_contradictions)
    m["n_detected_views"] = int(n_detected_views)
    m["n_invalid_fov_views"] = int(n_invalid_fov_views)
    m["best_p_pres"] = float(best_sighting[0]) if best_sighting is not None else 0.0
    return m


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=os.environ.get("QWEN_MODEL_PATH", "Qwen/Qwen3-VL-4B-Instruct"))
    parser.add_argument("--split", type=str, default="val_unseen", choices=["val_seen", "val_unseen", "test_unseen"])
    parser.add_argument("--variant", type=str, default="anchor", choices=["anchor", "raw"])
    parser.add_argument("--zs_policy", type=str, default="direct_commit", choices=["direct_commit", "reverify_commit"])
    parser.add_argument("--stop_thresh", type=float, default=0.5)
    parser.add_argument("--use_lm_search_prior", type=int, default=1, choices=[0, 1])
    parser.add_argument("--max_episodes", type=int, default=0, help="0 = full split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--obs_stride_m", type=float, default=25.0)
    parser.add_argument("--arrival_tol_m", type=float, default=7.5)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--out_jsonl", type=str, default="")
    parser.add_argument("--out_json", type=str, default="")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    assert 0 <= args.shard_id < args.num_shards, f"Invalid shard {args.shard_id}/{args.num_shards}"

    effective_config = {
        "baseline": "zero_shot_qwen3_vl_4b",
        "model_path": str(Path(args.model_path).resolve()),
        "variant": args.variant,
        "zs_policy": args.zs_policy,
        "stop_thresh": float(args.stop_thresh),
        "use_lm_search_prior": int(args.use_lm_search_prior),
        "split": args.split,
        "max_episodes": int(args.max_episodes),
        "seed": int(args.seed),
        "max_steps": int(args.max_steps),
        "obs_stride_m": float(args.obs_stride_m),
        "arrival_tol_m": float(args.arrival_tol_m),
    }

    print(
        f"[Zero-Shot Closed-Loop] split={args.split} max_eps={args.max_episodes} shard={args.shard_id}/{args.num_shards} "
        f"variant={args.variant} policy={args.zs_policy} thresh={args.stop_thresh} lm_prior={args.use_lm_search_prior}",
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

    if args.num_shards > 1:
        indexed_episodes = indexed_episodes[args.shard_id :: args.num_shards]

    scenes = sorted({f"{e['area']}_block_{e['block']}" for _, e in indexed_episodes})
    store.preload_scenes(scenes)

    device = torch.device("cuda:0")
    processor = AutoProcessor.from_pretrained(args.model_path)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()

    # Bit-exact fast linear replacement for Qwen3-VL ViT Conv3d patch_embed (avoids 18.6s cuDNN slowdown on RTX 3090)
    pe = model.model.visual.patch_embed
    def _fast_patch_embed_forward(hidden_states: torch.Tensor) -> torch.Tensor:
        w = pe.proj.weight.reshape(pe.embed_dim, -1)
        return torch.nn.functional.linear(hidden_states.to(dtype=w.dtype), w, pe.proj.bias)
    pe.forward = _fast_patch_embed_forward

    expected_shard_ids = sorted(ep_id for ep_id, _ in indexed_episodes)
    expected_shard_set = set(expected_shard_ids)
    all_metrics: List[Dict[str, object]] = []
    stop_reasons: Dict[str, int] = {}
    done_ids = set()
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
                raise RuntimeError(f"Refusing unsafe --resume on {p_jl}: missing companion {meta_path}")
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
                        raise RuntimeError(f"Foreign ep_idx={eid} found in {p_jl}")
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

    t0 = time.time()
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
        bounds = store.get_scene_bounds(sc)
        sx, sy, syaw = parse_start_pose(ep["trajectory"][0])
        sz = float(ep["trajectory"][0][2])
        tpos = ep.get("target_positions", [])
        if tpos:
            tx_3d, ty_3d, tz_3d = float(tpos[-1][0]), float(tpos[-1][1]), float(tpos[-1][2])
        else:
            tx_3d, ty_3d, tz_3d = gt_x, gt_y, float(obj["position"][2])

        def _infer(cx: float, cy: float):
            return infer_zero_shot_frame(
                model, processor, store, sc, cx, cy, desc, lms, args.variant, device, max_landmarks=4
            )

        m = run_zero_shot_episode(
            infer_fn=_infer,
            bounds=bounds,
            landmarks=lms,
            sx=sx,
            sy=sy,
            syaw=syaw,
            gt_x=gt_x,
            gt_y=gt_y,
            max_steps=args.max_steps,
            obs_stride_m=args.obs_stride_m,
            arrival_tol_m=args.arrival_tol_m,
            stop_thresh=args.stop_thresh,
            zs_policy=args.zs_policy,
            use_lm_search_prior=bool(args.use_lm_search_prior),
        )
        m["ep_idx"] = ep_orig_idx
        m["scene"] = sc
        d_start_2d = math.hypot(gt_x - sx, gt_y - sy)
        d_start_3d = math.sqrt((tx_3d - sx) ** 2 + (ty_3d - sy) ** 2 + (tz_3d - sz) ** 2)
        m["dist_start_to_target"] = float(d_start_3d)
        m["dist_start_to_target_2d"] = float(d_start_2d)
        m["difficulty"] = "easy" if d_start_3d <= 171.0 else ("medium" if d_start_3d <= 258.0 else "hard")

        all_metrics.append(m)
        rsn = str(m["reason"])
        stop_reasons[rsn] = stop_reasons.get(rsn, 0) + 1

        if jsonl_fh is not None:
            jsonl_fh.write(json.dumps(m) + "\n")
            jsonl_fh.flush()

        n_new += 1
        n_done = len(all_metrics)
        log_every = 25 if n_total >= 150 else 10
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

    summary = summarize_records(all_metrics)
    summary["effective_config"] = effective_config
    summary["elapsed_s"] = round(time.time() - t0, 2)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    print("FINAL SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
