"""
Sharded Zero-Shot Qwen3-VL-4B-Instruct Full Paired Evaluation (Option B: val_seen 4,996 + val_unseen 5,652).

Supports BOTH:
  --variant raw    : Raw RGB + raw instruction (no drawn contours, no color legend)
  --variant anchor : Exact PixelDraw color-coded landmark contours + color legend

Runs across 1 or 2 GPUs via `torchrun --nproc_per_node=2` and outputs the exact same
Option B metrics (Loc@20m, Loc@10m, MedErr, Joint@20m, PresAUC, HN_AUC, N-acc, PresECE,
PresBrier, Risk-Coverage AURC/Err-AUROC, Bootstrap 95% CIs, single-frame Latency) + per-viewpoint NPZ.
"""

from __future__ import annotations
import sys
from pathlib import Path as _RepoPath
_REPO_ROOT = str(_RepoPath(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import argparse
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from transformers import AutoProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

from scripts.build_eval_specs import load_frozen_paired_specs
from lanav.data.citynav_data import SampleSpec, SceneAssetStore, compute_landmark_geo_features
from scripts.eval_m1_diagnostics import bootstrap_ci, compute_ece_brier_bins, compute_risk_coverage
from lanav.data.landmark_prompt import draw_landmarks_on_rgb, parse_json_response
from lanav.data.landmark_prompt import compute_auroc


def build_prompt_text(desc: str, legend: List[str], variant: str) -> str:
    if variant == "anchor" and legend:
        lm_block = "Landmarks outlined on the image: " + "; ".join(legend) + ".\n"
    else:
        lm_block = ""
    return (
        "You are looking at a top-down 100m x 100m north-up aerial view of an urban area.\n"
        f"{lm_block}"
        f"Target description: \"{desc}\"\n"
        "Determine whether the exact described target object is visible inside this image. "
        "If visible, estimate its center coordinates (x, y) in normalized image coordinates [0, 1000] "
        "(x=0 left/West to 1000 right/East; y=0 top/North to 1000 bottom/South). "
        "Reply ONLY with a compact JSON object (where confidence is P(target present) in [0.0, 1.0]: "
        "0.0 = definitely absent, 1.0 = definitely present): "
        '{"present": true/false, "confidence": 0.0-1.0, "x": int, "y": int}.'
    )


@torch.no_grad()
def eval_zs_split(
    model,
    processor,
    store: SceneAssetStore,
    specs: List[SampleSpec],
    variant: str,
    device: torch.device,
    batch_size: int,
    ddp: bool,
    world_size: int,
    rank: int,
    half_size: float = 50.0,
) -> Optional[Tuple[Dict[str, object], Dict[str, np.ndarray]]]:
    vids = list(range(rank, len(specs), world_size))
    sub = [specs[i] for i in vids]
    store.preload_scenes(sorted({s.scene for s in sub}))

    local_rows: List[dict] = []
    t0 = time.time()

    for start in range(0, len(sub), batch_size):
        chunk = sub[start : start + batch_size]
        chunk_vids = vids[start : start + batch_size]
        texts, images = [], []
        lm_in_flags, n_lm_counts = [], []

        for s in chunk:
            rgb = store.crop_north_up(s.scene, s.cx, s.cy, half_size=half_size, out_size=512)
            if variant == "anchor" and len(s.landmarks) > 0:
                rgb_vis, legend = draw_landmarks_on_rgb(rgb, s.landmarks, s.cx, s.cy, half_size=half_size)
            else:
                rgb_vis, legend = rgb, []
            prompt = build_prompt_text(s.description, legend, variant=variant)
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            txt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            texts.append(txt)
            images.append(Image.fromarray(rgb_vis))

            # Stratification metadata
            in_any = False
            for lm in s.landmarks[:4]:
                _, g_sum = compute_landmark_geo_features(lm.contour, s.cx, s.cy, half_size=half_size, grid_size=16)
                if g_sum[0] > 0.01:
                    in_any = True
            lm_in_flags.append(int(in_any))
            n_lm_counts.append(min(len(s.landmarks), 4))

        inputs = processor(text=texts, images=images, return_tensors="pt", padding=True).to(device)
        in_len = inputs["input_ids"].shape[1]
        gen_ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        dec = processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)

        for j, (s, vid, out_txt) in enumerate(zip(chunk, chunk_vids, dec)):
            ok, pres, p_pres, x_norm, y_norm, contradiction = parse_json_response(out_txt)
            if ok and s.is_present:
                px = (x_norm / 1000.0) * (2.0 * half_size) - half_size
                py = half_size - (y_norm / 1000.0) * (2.0 * half_size)
                err_m = float(np.hypot(px - (s.target_xy[0] - s.cx), py - (s.target_xy[1] - s.cy)))
            elif s.is_present:
                err_m = float("inf")  # Unparsed positive counts strictly as localization failure
            else:
                err_m = -1.0
            local_rows.append(
                {
                    "view_id": int(vid),
                    "episode_idx": int(s.episode_idx),
                    "is_present": int(s.is_present),
                    "regime": str(s.regime),
                    "n_lms": int(n_lm_counts[j]),
                    "lm_in": int(lm_in_flags[j]),
                    "parsed_ok": int(ok),
                    "pred_present_flag": int(pres),
                    "flag_contradiction": int(contradiction),
                    "raw_text": str(out_txt),
                    "p_pres": float(p_pres),
                    "err_m": err_m,
                }
            )

        done_n = start + len(chunk)
        if rank == 0 and (done_n % (batch_size * 40) == 0 or done_n == len(sub)):
            print(f"  [ZS-{variant}] rank0 {done_n}/{len(sub)} ({(time.time()-t0)/60:.1f}m)", flush=True)

    if ddp:
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local_rows)
        if rank != 0:
            return None
        all_rows = [r for g in gathered for r in g]
    else:
        all_rows = local_rows

    all_rows.sort(key=lambda x: x["view_id"])
    return summarize_zs_rows(all_rows)


def summarize_zs_rows(all_rows: List[dict]) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    y = np.array([r["is_present"] for r in all_rows], dtype=np.int64)
    reg = np.array([r["regime"] for r in all_rows])
    n_lms = np.array([r["n_lms"] for r in all_rows], dtype=np.int32)
    lm_in = np.array([r["lm_in"] for r in all_rows], dtype=bool)
    p_pres = np.array([r["p_pres"] for r in all_rows], dtype=np.float64)
    err_m = np.array([r["err_m"] for r in all_rows], dtype=np.float64)
    parsed_ok = np.array([r["parsed_ok"] for r in all_rows], dtype=np.int64)
    contradictions = np.array([r.get("flag_contradiction", 0) for r in all_rows], dtype=np.int64)
    ok_m = parsed_ok == 1

    pos_m = y == 1
    neg_m = y == 0
    hn_only = reg == "hard_neg"
    errs = err_m[pos_m]
    pos_ok = ok_m[pos_m]
    neg_ok = ok_m[neg_m]
    p_pos = p_pres[pos_m]
    pos_lm_in = lm_in[pos_m]
    pos_n_lms = n_lms[pos_m]
    pos_reg = reg[pos_m]

    # Calibration & AUROC use raw valid probabilities (parsed_ok==1) AND report full-split with neutral 0.5 for unparsed
    pres_auroc = float(compute_auroc(p_pres, y))
    hn_eval_m = pos_m | hn_only
    hard_neg_auroc = float(compute_auroc(p_pres[hn_eval_m], y[hn_eval_m]))

    # Parse failures ALWAYS count as task failures (never credited as TP or TN!)
    pred_pos_valid = ok_m & (p_pres >= 0.5)
    pred_neg_valid = ok_m & (p_pres < 0.5)
    tp = int((pred_pos_valid & pos_m).sum())
    tn = int((pred_neg_valid & neg_m).sum())
    fp = int((neg_m & (~pred_neg_valid)).sum())  # includes both FP and unparsed negatives
    fn = int((pos_m & (~pred_pos_valid)).sum())  # includes both FN and unparsed positives
    pres_f1 = 2.0 * tp / max(2 * tp + fp + fn, 1)
    n_acc_arr = (pred_neg_valid[neg_m]).astype(np.float64) * 100.0
    n_acc = float(n_acc_arr.mean())
    hard_neg_fpr = float((~pred_neg_valid[hn_only]).mean()) * 100.0 if hn_only.any() else float("nan")

    loc20_arr = (pos_ok & (errs <= 20.0)).astype(np.float64) * 100.0
    loc10_arr = (pos_ok & (errs <= 10.0)).astype(np.float64) * 100.0
    joint20_arr = (pos_ok & (errs <= 20.0) & (p_pos >= 0.5)).astype(np.float64) * 100.0

    # Binary error flags across ALL views: unparsed views are ALWAYS errors (1.0)
    err_pres_bin = np.where(pos_m, ~pred_pos_valid, ~pred_neg_valid).astype(np.float64)
    err_joint_bin = np.where(pos_m, ~(ok_m & (err_m <= 20.0) & (p_pres >= 0.5)), ~pred_neg_valid).astype(np.float64)

    # Risk-Coverage uncertainty: valid views use binary entropy; unparsed views get strictly maximum uncertainty
    p_clip = np.clip(p_pres, 1e-6, 1.0 - 1e-6)
    u_ent = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))
    u_pres_prob = np.where(ok_m, u_ent, math.log(2.0) + 1.0)

    # Calibration computed strictly on valid parsed probabilities (reported alongside parse_rate)
    pres_cal = compute_ece_brier_bins(p_pres[ok_m], y[ok_m], n_bins=10) if ok_m.any() else {"ece": float("nan"), "brier": float("nan")}
    pres_cal_all = compute_ece_brier_bins(p_pres, y, n_bins=10)

    finite_errs = errs[np.isfinite(errs)]
    med_err_val = float(np.median(finite_errs)) if len(finite_errs) > 0 else float("nan")
    mean_err_val = float(np.mean(finite_errs)) if len(finite_errs) > 0 else float("nan")

    m1_m = pos_n_lms == 1
    m2_m = pos_n_lms >= 2
    lm_off_m = (pos_n_lms > 0) & (~pos_lm_in)

    summary = {
        "n_total": int(len(y)),
        "n_pos": int(pos_m.sum()),
        "parse_rate": float(ok_m.mean()),
        "contradiction_rate": float(contradictions[ok_m].mean()) if ok_m.any() else 0.0,
        "loc20": float(loc20_arr.mean()),
        "loc10": float(loc10_arr.mean()),
        "med_err_m": med_err_val,
        "mean_err_m": mean_err_val,
        "joint20": float(joint20_arr.mean()),
        "all_view_acc20": float((1.0 - err_joint_bin).mean()) * 100.0,
        "ci_loc20": bootstrap_ci(loc20_arr, n_boot=1000, seed=101),
        "ci_loc10": bootstrap_ci(loc10_arr, n_boot=1000, seed=102),
        "ci_med_err_m": bootstrap_ci(finite_errs, n_boot=1000, seed=103, stat="median") if len(finite_errs) > 0 else {"point": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")},
        "ci_joint20": bootstrap_ci(joint20_arr, n_boot=1000, seed=104),
        "ci_n_acc": bootstrap_ci(n_acc_arr, n_boot=1000, seed=105),
        "pres_auroc": pres_auroc,
        "hard_neg_auroc": hard_neg_auroc,
        "pres_f1": float(pres_f1),
        "n_acc": float(n_acc),
        "hard_neg_fpr": float(hard_neg_fpr),
        "pres_ece": pres_cal["ece"],
        "pres_brier": pres_cal["brier"],
        "pres_ece_all_with_unparsed": pres_cal_all["ece"],
        "pres_brier_all_with_unparsed": pres_cal_all["brier"],
        "reliability_pres": pres_cal,
        "rc_pres_prob": compute_risk_coverage(err_pres_bin, u_pres_prob),
        "rc_joint_prob": compute_risk_coverage(err_joint_bin, u_pres_prob),
        "rc_confidence_source": "presence_entropy_with_unparsed_last",
        "strat": {
            "lm_in": {"n": int(pos_lm_in.sum()), "loc20": float(loc20_arr[pos_lm_in].mean()) if pos_lm_in.any() else float("nan")},
            "lm_off_fov": {"n": int(lm_off_m.sum()), "loc20": float(loc20_arr[lm_off_m].mean()) if lm_off_m.any() else float("nan")},
            "m1": {"n": int(m1_m.sum()), "loc20": float(loc20_arr[m1_m].mean()) if m1_m.any() else float("nan")},
            "m2plus": {"n_pos": int(m2_m.sum()), "loc20": float(loc20_arr[m2_m].mean()) if m2_m.any() else float("nan")},
            "center": {"n": int((pos_reg == "pos_center").sum()), "loc20": float(loc20_arr[pos_reg == "pos_center"].mean()) if (pos_reg == "pos_center").any() else float("nan")},
            "edge": {"n": int((pos_reg == "pos_edge").sum()), "loc20": float(loc20_arr[pos_reg == "pos_edge"].mean()) if (pos_reg == "pos_edge").any() else float("nan")},
        },
    }
    arrays = {
        "view_id": np.array([r["view_id"] for r in all_rows], dtype=np.int32),
        "episode_idx": np.array([r["episode_idx"] for r in all_rows], dtype=np.int32),
        "is_present": y,
        "regime": reg,
        "n_lms": n_lms,
        "lm_in": lm_in.astype(np.int8),
        "p_pres": p_pres.astype(np.float32),
        "err_m": err_m.astype(np.float32),
        "parsed_ok": parsed_ok.astype(np.int8),
        "pred_present_flag": np.array([r["pred_present_flag"] for r in all_rows], dtype=np.int8),
        "flag_contradiction": contradictions.astype(np.int8),
        "raw_text": np.array([r["raw_text"] for r in all_rows], dtype=object),
    }
    return summary, arrays


@torch.no_grad()
def benchmark_zs_latency_b1(model, processor, store: SceneAssetStore, specs: List[SampleSpec], variant: str, device: torch.device, n_timed: int = 30) -> Dict[str, float]:
    torch.cuda.reset_peak_memory_stats(device)
    for i in range(3):
        s = specs[i]
        rgb = store.crop_north_up(s.scene, s.cx, s.cy, half_size=50.0, out_size=512)
        rgb_vis, legend = draw_landmarks_on_rgb(rgb, s.landmarks, s.cx, s.cy, 50.0) if (variant == "anchor" and s.landmarks) else (rgb, [])
        txt = processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": build_prompt_text(s.description, legend, variant)}]}], tokenize=False, add_generation_prompt=True)
        inp = processor(text=[txt], images=[Image.fromarray(rgb_vis)], return_tensors="pt").to(device)
        _ = model.generate(**inp, max_new_tokens=48, do_sample=False)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for i in range(n_timed):
        s = specs[3 + i]
        rgb = store.crop_north_up(s.scene, s.cx, s.cy, half_size=50.0, out_size=512)
        rgb_vis, legend = draw_landmarks_on_rgb(rgb, s.landmarks, s.cx, s.cy, 50.0) if (variant == "anchor" and s.landmarks) else (rgb, [])
        txt = processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": build_prompt_text(s.description, legend, variant)}]}], tokenize=False, add_generation_prompt=True)
        inp = processor(text=[txt], images=[Image.fromarray(rgb_vis)], return_tensors="pt").to(device)
        _ = model.generate(**inp, max_new_tokens=48, do_sample=False)
    torch.cuda.synchronize(device)
    dt = (time.perf_counter() - t0) / n_timed
    return {"latency_ms": float(dt * 1000.0), "fps": float(1.0 / dt), "peak_vram_gb": float(torch.cuda.max_memory_allocated(device) / (1024**3))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=os.environ.get("QWEN_MODEL_PATH", "Qwen/Qwen3-VL-4B-Instruct"))
    parser.add_argument("--specs_dir", type=str, default="./runs/eval_specs")
    parser.add_argument("--out_root", type=str, default="./runs/m1_eval")
    parser.add_argument("--variants", type=str, nargs="+", default=["raw", "anchor"])
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = world_size > 1
    if ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=90))
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda:0")

    try:
        processor = AutoProcessor.from_pretrained(args.model_path)
        processor.tokenizer.padding_side = "left"
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device).eval()

        # Bit-exact fast linear replacement for Qwen3-VL ViT Conv3d patch_embed
        # (avoids 18.6s cuDNN Conv3d slowdown on PyTorch 2.9+cu128 RTX 3090 -> 0.2ms, mathematically identical!)
        pe = model.model.visual.patch_embed
        def _fast_patch_embed_forward(hidden_states: torch.Tensor) -> torch.Tensor:
            w = pe.proj.weight.reshape(pe.embed_dim, -1)
            return torch.nn.functional.linear(hidden_states.to(dtype=w.dtype), w, pe.proj.bias)
        pe.forward = _fast_patch_embed_forward

        store = SceneAssetStore()
        specs_dir = Path(args.specs_dir)
        seen_specs = load_frozen_paired_specs(store, specs_dir / "val_seen_full_paired.json")
        unseen_specs = load_frozen_paired_specs(store, specs_dir / "val_unseen_full_paired.json")

        for variant in args.variants:
            t0 = time.time()
            r_seen = eval_zs_split(model, processor, store, seen_specs, variant, device, args.batch_size, ddp, world_size, rank)
            r_unseen = eval_zs_split(model, processor, store, unseen_specs, variant, device, args.batch_size, ddp, world_size, rank)
            if rank == 0:
                lat = benchmark_zs_latency_b1(model, processor, store, unseen_specs, variant, device)
                out_dir = Path(args.out_root) / f"zero_shot_{variant}"
                out_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out_dir / "val_seen_preds.npz", **r_seen[1])
                np.savez_compressed(out_dir / "val_unseen_preds.npz", **r_unseen[1])
                payload = {
                    "run_name": f"zero_shot_{variant}",
                    "variant": variant,
                    "val_seen": r_seen[0],
                    "val_unseen": r_unseen[0],
                    "latency": lat,
                    "elapsed_min": round((time.time() - t0) / 60.0, 2),
                }
                with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2)
                u = r_unseen[0]
                print(
                    f"[ZS-{variant}] unseen(n={u['n_total']}): Loc@20={u['loc20']:.2f}% Loc@10={u['loc10']:.2f}% "
                    f"MedErr={u['med_err_m']:.1f}m Joint@20={u['joint20']:.2f}% PresAUC={u['pres_auroc']:.4f} "
                    f"HN_AUC={u['hard_neg_auroc']:.4f} N-acc={u['n_acc']:.1f}% PresECE={u['pres_ece']:.4f} "
                    f"lat={lat['latency_ms']:.1f}ms ({payload['elapsed_min']}m)",
                    flush=True,
                )
            if ddp:
                dist.barrier()
    finally:
        if ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
