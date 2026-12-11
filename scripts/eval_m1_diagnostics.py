"""
Unified Option-B Full Paired Offline Evaluation Suite for Module 1 (Experiments 1A, 1B, 1C, 1D).

Supports single-GPU or 2-GPU data-parallel execution via `torchrun --nproc_per_node=2`:
  - Loads frozen Option B full paired specs:
      val_seen  : 2,498 episodes -> 4,996 paired viewpoints (1 pos + 1 neg per episode)
      val_unseen: 2,826 episodes -> 5,652 paired viewpoints (1 pos + 1 neg per episode)
  - Saves per-model JSON summaries + per-viewpoint NPZ arrays for Bootstrap 95% CIs,
    paired McNemar tests, Reliability Diagrams, Risk-Coverage curves (AURC / Err-AUROC),
    and dynamic evidence strength e_t distributions.
  - Runs Experiment 1C causal attribution & 3-seed GIS/GPS noise probes on `v4_pixel_draw_40k`.
  - Exports Experiment 1D qualitative (RGB+Contours, V_t, D_t, U_t) candidate assets.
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
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor

from scripts.build_eval_specs import load_frozen_paired_specs
from lanav.data.citynav_data import (
    LandmarkInfo,
    Module1Dataset,
    SampleSpec,
    SceneAssetStore,
    build_target_maps,
    compute_grid_world_coords,
    compute_landmark_geo_features,
)
from lanav.data.landmark_prompt import OVERLAY_COLORS, draw_landmarks_on_rgb
from lanav.models.evidence_vlm import EvidentialLocalGrounder, Module1Collator
from scripts.train_m1 import PixelDrawDataset, patch_fixed_e_view, patch_wo_anchor_emb, patch_wo_presence
from lanav.data.landmark_prompt import compute_auroc


def draw_monochrome_landmarks_on_rgb(
    rgb: np.ndarray,
    landmarks: list,
    cx: float,
    cy: float,
    half_size: float = 50.0,
    max_landmarks: int = 4,
    color: Tuple[int, int, int] = (240, 240, 240),
) -> np.ndarray:
    """Overlay all landmarks in a single neutral monochrome color with NO color legend."""
    H, W = rgb.shape[:2]
    canvas = rgb.copy()
    overlay = rgb.copy()
    for lm in landmarks[:max_landmarks]:
        pts = lm.contour
        if pts is None or len(pts) < 3:
            continue
        px = ((pts[:, 0] - (cx - half_size)) / (2.0 * half_size)) * W
        py = (((cy + half_size) - pts[:, 1]) / (2.0 * half_size)) * H
        poly = np.stack([px, py], axis=-1).round().astype(np.int32)
        if poly[:, 0].max() < 0 or poly[:, 0].min() >= W or poly[:, 1].max() < 0 or poly[:, 1].min() >= H:
            continue
        cv2.fillPoly(overlay, [poly], color)
        cv2.polylines(canvas, [poly], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0)


class PerturbedPixelDrawDataset(Dataset):
    """
    Dataset supporting clean PixelDraw evaluation plus all Experiment 1C causal & noise probes:
      - clean               : exact training/inference color contours + color legend
      - blank_rgb           : all-zero 512x512 black RGB, no contours, raw instruction
      - contours_on_blank   : all-zero 512x512 black canvas WITH color contours + color legend
      - monochrome_no_legend: all contours drawn in white (240,240,240), no color legend
      - swap_legend         : exact color contours on RGB, cyclically swapped color->name legend (for M>=2)
      - drop_all            : raw RGB, no contours, raw instruction (100% landmark drop)
    """

    def __init__(
        self,
        store: SceneAssetStore,
        specs: List[SampleSpec],
        view_ids: List[int],
        variant: str = "clean",
        img_size: int = 512,
        patch_grid: int = 16,
        out_grid: int = 32,
        half_size: float = 50.0,
        max_landmarks: int = 4,
    ):
        self.store = store
        self.specs = specs
        self.view_ids = view_ids
        self.variant = variant
        self.img_size = img_size
        self.patch_grid = patch_grid
        self.out_grid = out_grid
        self.half_size = half_size
        self.max_landmarks = max_landmarks
        self.store.preload_scenes(sorted({s.scene for s in specs}))

    def __len__(self) -> int:
        return len(self.specs)

    def __getitem__(self, idx: int) -> dict:
        s = self.specs[idx]
        if self.variant in ("blank_rgb", "contours_on_blank"):
            rgb = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            valid_ratio = 0.0
        else:
            rgb = self.store.crop_north_up(s.scene, s.cx, s.cy, half_size=self.half_size, out_size=self.img_size)
            valid_ratio = float((rgb.sum(axis=-1) > 0).mean())

        if self.variant in ("blank_rgb", "drop_all") or len(s.landmarks) == 0:
            rgb_out = rgb
            desc = s.description
        elif self.variant == "monochrome_no_legend":
            rgb_out = draw_monochrome_landmarks_on_rgb(
                rgb, s.landmarks, s.cx, s.cy, half_size=self.half_size, max_landmarks=self.max_landmarks
            )
            desc = s.description
        elif self.variant == "swap_legend":
            rgb_out, legend = draw_landmarks_on_rgb(
                rgb, s.landmarks, s.cx, s.cy, half_size=self.half_size, max_landmarks=self.max_landmarks
            )
            if len(legend) >= 2:
                # Cyclically rotate landmark names while preserving drawn color slots
                lms_used = s.landmarks[: self.max_landmarks]
                swapped_legend = []
                for l_idx in range(len(lms_used)):
                    cname, _ = OVERLAY_COLORS[l_idx % len(OVERLAY_COLORS)]
                    wrong_name = lms_used[(l_idx + 1) % len(lms_used)].name
                    swapped_legend.append(f"{cname}: {wrong_name}")
                desc = f"Landmarks overlaid on image: {'; '.join(swapped_legend)}. {s.description}"
            else:
                desc = f"Landmarks overlaid on image: {'; '.join(legend)}. {s.description}"
        else:  # clean or contours_on_blank
            rgb_out, legend = draw_landmarks_on_rgb(
                rgb, s.landmarks, s.cx, s.cy, half_size=self.half_size, max_landmarks=self.max_landmarks
            )
            desc = f"Landmarks overlaid on image: {'; '.join(legend)}. {s.description}"

        # Populate landmark metadata strictly for evaluation stratification (model has use_lm=False)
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

        return {
            "image": Image.fromarray(rgb_out),
            "description": desc,
            "lm_names": lm_names,
            "lm_geo_grid": torch.from_numpy(lm_geo_grid),
            "lm_geo_summary": torch.from_numpy(lm_geo_summary),
            "lm_valid": torch.from_numpy(lm_valid),
            "target_mask": torch.from_numpy(target_mask),
            "target_dist": torch.from_numpy(target_dist),
            "is_present": torch.tensor(float(s.is_present), dtype=torch.float32),
            "valid_ratio": torch.tensor(valid_ratio, dtype=torch.float32),
            "target_rel_xy": torch.tensor([s.target_xy[0] - s.cx, s.target_xy[1] - s.cy], dtype=torch.float32),
            "regime": s.regime,
            "scene": s.scene,
            "episode_idx": s.episode_idx,
            "view_id": self.view_ids[idx],
        }


class IndexedModule1Dataset(Dataset):
    """Thin wrapper over Module1Dataset that attaches `view_id` for exact DDP gathering."""

    def __init__(self, base_ds: Module1Dataset, view_ids: List[int]):
        self.base_ds = base_ds
        self.view_ids = view_ids

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> dict:
        item = self.base_ds[idx]
        item["view_id"] = self.view_ids[idx]
        return item


class IndexedCollator:
    def __init__(self, base_collator: Module1Collator):
        self.base_collator = base_collator

    def __call__(self, batch: List[dict]) -> dict:
        out = self.base_collator(batch)
        out["view_ids"] = [int(b["view_id"]) for b in batch]
        return out


def perturb_specs_landmarks(
    specs: List[SampleSpec],
    mode: str,
    shift_m: float = 0.0,
    drop_prob: float = 0.0,
    seed: int = 0,
) -> List[SampleSpec]:
    rng = np.random.default_rng(seed)
    out: List[SampleSpec] = []
    for s in specs:
        new_lms: List[LandmarkInfo] = []
        for lm in s.landmarks:
            if mode == "drop" and rng.random() < drop_prob:
                continue
            c = lm.contour.copy()
            cent = lm.centroid.copy()
            if mode == "shift" and shift_m > 0.0:
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                dx = shift_m * math.cos(ang)
                dy = shift_m * math.sin(ang)
                c[:, 0] += dx
                c[:, 1] += dy
                cent[0] += dx
                cent[1] += dy
            new_lms.append(LandmarkInfo(name=lm.name, contour=c, centroid=cent, area=lm.area))
        out.append(
            SampleSpec(
                episode_idx=s.episode_idx,
                scene=s.scene,
                description=s.description,
                cx=s.cx,
                cy=s.cy,
                target_xy=s.target_xy,
                target_contour=s.target_contour,
                landmarks=new_lms,
                is_present=s.is_present,
                regime=s.regime,
            )
        )
    return out


def compute_ece_brier_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> Dict[str, object]:
    probs = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    labels = np.asarray(labels, dtype=np.float64)
    brier = float(np.mean((probs - labels) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(probs), 1)
    bin_conf, bin_acc, bin_cnt = [], [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi) if i == n_bins - 1 else (probs >= lo) & (probs < hi)
        cnt = int(mask.sum())
        bin_cnt.append(cnt)
        if cnt > 0:
            acc = float(labels[mask].mean())
            conf = float(probs[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
            bin_conf.append(round(conf, 5))
            bin_acc.append(round(acc, 5))
        else:
            bin_conf.append(None)
            bin_acc.append(None)
    return {
        "ece": float(ece),
        "brier": brier,
        "edges": [round(float(x), 3) for x in edges],
        "bin_conf": bin_conf,
        "bin_acc": bin_acc,
        "bin_cnt": bin_cnt,
    }


def compute_risk_coverage(errors: np.ndarray, uncertainty: np.ndarray) -> Dict[str, object]:
    """
    Standard Selective Prediction Risk-Coverage analysis (Geifman & El-Yaniv, 2017).
    Computes exact tie-averaged expected risk within equal-uncertainty groups so discrete
    confidence scores never depend on arbitrary view_id ordering.
    Lower AURC / E-AURC is better; higher Err-AUROC is better.
    """
    errors = np.asarray(errors, dtype=np.float64)
    uncertainty = np.asarray(uncertainty, dtype=np.float64)
    n = len(errors)
    order = np.argsort(uncertainty, kind="mergesort")
    sorted_u = uncertainty[order]
    sorted_err = errors[order].copy()

    # Exact expected error across tied uncertainty values (invariant to tie order)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_u[j] == sorted_u[i]:
            j += 1
        if j - i > 1:
            sorted_err[i:j] = float(sorted_err[i:j].mean())
        i = j

    cum_risk = np.cumsum(sorted_err) / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(cum_risk.mean())

    # Oracle AURC (perfect sorting: all 0-errors first, then 1-errors)
    oracle_err = np.sort(errors)
    oracle_risk = np.cumsum(oracle_err) / np.arange(1, n + 1, dtype=np.float64)
    oracle_aurc = float(oracle_risk.mean())
    e_aurc = float(aurc - oracle_aurc)

    err_auroc = float(compute_auroc(uncertainty, errors.astype(np.int64))) if (errors.min() < errors.max()) else 0.5

    # Sample curve at 41 coverages in [0.20, 1.00] for crisp vector plotting
    cov_grid = np.linspace(0.20, 1.00, 41)
    idx_grid = np.clip(np.round(cov_grid * n).astype(int) - 1, 0, n - 1)
    risk_grid = [round(float(cum_risk[k]), 5) for k in idx_grid]
    oracle_grid = [round(float(oracle_risk[k]), 5) for k in idx_grid]

    return {
        "aurc": aurc,
        "e_aurc": e_aurc,
        "oracle_aurc": oracle_aurc,
        "err_auroc": err_auroc,
        "full_risk": float(errors.mean()),
        "risk_at_50pct": float(cum_risk[max(0, int(round(0.50 * n)) - 1)]),
        "risk_at_70pct": float(cum_risk[max(0, int(round(0.70 * n)) - 1)]),
        "risk_at_80pct": float(cum_risk[max(0, int(round(0.80 * n)) - 1)]),
        "cov_grid": [round(float(c), 3) for c in cov_grid],
        "risk_grid": risk_grid,
        "oracle_grid": oracle_grid,
    }


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 12345, stat: str = "mean") -> Dict[str, float]:
    vals = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = vals[idx]
    est = np.median(samples, axis=1) if stat == "median" else np.mean(samples, axis=1)
    lo, hi = np.percentile(est, [2.5, 97.5])
    point = float(np.median(vals)) if stat == "median" else float(np.mean(vals))
    return {"point": point, "ci_lo": float(lo), "ci_hi": float(hi)}


def load_m1_checkpoint(ckpt_path: Path, device: torch.device, model_path_override: str = "") -> Tuple[EvidentialLocalGrounder, AutoProcessor, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    model_path = (
        model_path_override
        or os.environ.get("QWEN_MODEL_PATH", "")
        or meta.get("model_path", "Qwen/Qwen3-VL-4B-Instruct")
    )
    use_lm = bool(meta.get("use_landmark_prior", 1))
    ablation = meta.get("ablation", "none")
    num_hyp = int(meta.get("num_hypotheses", 8))
    lora_r = int(meta.get("lora_r", 16))

    processor = AutoProcessor.from_pretrained(model_path)
    model = EvidentialLocalGrounder(
        model_path=model_path,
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
    assert len(unexpected) == 0, f"Unexpected keys in {ckpt_path}: {unexpected[:5]}"
    req_trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    missing_trainable = sorted(req_trainable.intersection(set(missing)))
    assert len(missing_trainable) == 0, f"Missing trainable keys in {ckpt_path}: {missing_trainable[:5]}"
    model = model.to(device).eval()
    return model, processor, meta


@torch.no_grad()
def run_sharded_inference(
    model: EvidentialLocalGrounder,
    dataset: Dataset,
    collator: IndexedCollator,
    device: torch.device,
    batch_size: int = 8,
    half_size: float = 50.0,
    out_grid: int = 32,
    use_raw_p_joint_for_calib: bool = False,
    is_wo_presence: bool = False,
    ddp: bool = False,
    world_size: int = 1,
    rank: int = 0,
) -> Optional[Tuple[Dict[str, object], Dict[str, np.ndarray]]]:
    """
    Run deterministic sharded inference across 1 or 2 GPUs, gather exact per-viewpoint outputs on rank 0,
    and compute the full metric & calibration dictionary.
    """
    model.eval()
    gx, gy = compute_grid_world_coords(0.0, 0.0, half_size, out_grid)
    # Use num_workers=0 after CUDA/NCCL & tokenizer init to avoid POSIX fork() deadlocks under DDP
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collator)

    local_rows: List[dict] = []
    for batch in loader:
        out = model(batch)
        p_pres = out["p_pres"].float().cpu().numpy()
        e_view = out["e_view"].float().cpu().numpy()
        belief = out["belief"].float().cpu().numpy()
        disbelief = out["disbelief"].float().cpu().numpy()
        unc = out["uncertainty"].float().cpu().numpy()
        exp_p = out["expected_prob"].float().cpu().numpy()
        p_tilde = torch.sigmoid(out["logit_pos"].float()).cpu().numpy()
        # Coupled wo_presence defines p_joint = p_tilde (do NOT double-multiply by p_pres = max(p_tilde))
        raw_p_joint = p_tilde if is_wo_presence else (p_pres[:, None, None] * p_tilde)
        calib_p = raw_p_joint if use_raw_p_joint_for_calib else exp_p

        y_pres = batch["is_present"].numpy()
        y_mask = batch["target_mask"].numpy()
        gt_xy = batch["target_rel_xy"].numpy()
        regs = batch["regimes"]
        ep_idxs = batch["episode_idxs"]
        vids = batch["view_ids"]
        lm_s = batch["lm_geo_summary"].numpy()
        lm_v = batch["lm_valid"].numpy()
        lm_in_any = (lm_s[:, :, 0] * lm_v).max(axis=1) > 0.01
        n_lms = lm_v.sum(axis=1).astype(np.int32)

        for i in range(len(y_pres)):
            # Peak on belief (identical argmax to raw_p_joint since belief = e/(e+2) * raw_p_joint)
            r, c = np.unravel_index(np.argmax(belief[i]), belief[i].shape)
            v_peak = float(belief[i, r, c])
            u_peak = float(unc[i, r, c])
            pj_peak = float(raw_p_joint[i, r, c])
            pt_peak = float(p_tilde[i, r, c])
            neg_vmax = float(belief[i].max())
            neg_dmean = float(disbelief[i].mean())

            # Spatial calibration cells (foreground core y>=0.5 + 16 deterministic clean bg cells y<0.05)
            core = y_mask[i] >= 0.5
            bg = y_mask[i] < 0.05
            sp_p_core = calib_p[i][core].astype(np.float32).tolist() if core.any() else []
            sp_raw_core = raw_p_joint[i][core].astype(np.float32).tolist() if core.any() else []
            if bg.any():
                bg_vals = calib_p[i][bg]
                bg_raw = raw_p_joint[i][bg]
                step = max(1, len(bg_vals) // 16)
                sp_p_bg = bg_vals[::step][:16].astype(np.float32).tolist()
                sp_raw_bg = bg_raw[::step][:16].astype(np.float32).tolist()
            else:
                sp_p_bg, sp_raw_bg = [], []

            if y_pres[i] > 0.5:
                err_m = float(np.hypot(gx[r, c] - gt_xy[i, 0], gy[r, c] - gt_xy[i, 1]))
            else:
                err_m = -1.0

            local_rows.append(
                {
                    "view_id": int(vids[i]),
                    "episode_idx": int(ep_idxs[i]),
                    "is_present": int(y_pres[i] > 0.5),
                    "regime": str(regs[i]),
                    "n_lms": int(n_lms[i]),
                    "lm_in": int(bool(lm_in_any[i])),
                    "p_pres": float(p_pres[i]),
                    "e_view": float(e_view[i]),
                    "err_m": err_m,
                    "v_peak": v_peak,
                    "u_peak": u_peak,
                    "pj_peak": pj_peak,
                    "pt_peak": pt_peak,
                    "neg_vmax": neg_vmax,
                    "neg_dmean": neg_dmean,
                    "sp_p_core": sp_p_core,
                    "sp_raw_core": sp_raw_core,
                    "sp_p_bg": sp_p_bg,
                    "sp_raw_bg": sp_raw_bg,
                }
            )

    if ddp:
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local_rows)
        if rank != 0:
            return None
        all_rows = [r for sub in gathered for r in sub]
    else:
        all_rows = local_rows

    all_rows.sort(key=lambda x: x["view_id"])
    return summarize_rows(all_rows)


def summarize_rows(all_rows: List[dict]) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    n = len(all_rows)
    view_id = np.array([r["view_id"] for r in all_rows], dtype=np.int32)
    ep_idx = np.array([r["episode_idx"] for r in all_rows], dtype=np.int32)
    y = np.array([r["is_present"] for r in all_rows], dtype=np.int64)
    reg = np.array([r["regime"] for r in all_rows])
    n_lms = np.array([r["n_lms"] for r in all_rows], dtype=np.int32)
    lm_in = np.array([r["lm_in"] for r in all_rows], dtype=bool)
    p_pres = np.array([r["p_pres"] for r in all_rows], dtype=np.float64)
    e_view = np.array([r["e_view"] for r in all_rows], dtype=np.float64)
    err_m = np.array([r["err_m"] for r in all_rows], dtype=np.float64)
    v_peak = np.array([r["v_peak"] for r in all_rows], dtype=np.float64)
    u_peak = np.array([r["u_peak"] for r in all_rows], dtype=np.float64)
    pj_peak = np.array([r["pj_peak"] for r in all_rows], dtype=np.float64)
    neg_vmax = np.array([r["neg_vmax"] for r in all_rows], dtype=np.float64)
    neg_dmean = np.array([r["neg_dmean"] for r in all_rows], dtype=np.float64)

    pos_m = y == 1
    neg_m = y == 0
    hn_only = reg == "hard_neg"
    fn_only = reg == "far_neg"

    errs = err_m[pos_m]
    p_pos = p_pres[pos_m]
    pos_reg = reg[pos_m]
    pos_lm_in = lm_in[pos_m]
    pos_n_lms = n_lms[pos_m]

    pres_auroc = float(compute_auroc(p_pres, y))
    hn_eval_m = pos_m | hn_only
    hard_neg_auroc = float(compute_auroc(p_pres[hn_eval_m], y[hn_eval_m]))

    pred_pos = (p_pres >= 0.5).astype(np.int64)
    tp_m = (pred_pos == 1) & pos_m
    fp_m = (pred_pos == 1) & neg_m
    fn_m = (pred_pos == 0) & pos_m
    tn_m = (pred_pos == 0) & neg_m
    tp, fp, fn, tn = int(tp_m.sum()), int(fp_m.sum()), int(fn_m.sum()), int(tn_m.sum())
    pres_f1 = 2.0 * tp / max(2 * tp + fp + fn, 1)
    n_acc = 100.0 * tn / max(tn + fp, 1)
    pos_recall = 100.0 * tp / max(tp + fn, 1)
    hard_neg_fpr = float((p_pres[hn_only] >= 0.5).mean()) * 100.0 if hn_only.any() else float("nan")

    # Joint positive accuracy & all-view joint accuracy
    loc20_arr = (errs <= 20.0).astype(np.float64) * 100.0
    loc10_arr = (errs <= 10.0).astype(np.float64) * 100.0
    joint20_pos_arr = ((errs <= 20.0) & (p_pos >= 0.5)).astype(np.float64) * 100.0

    # Binary error flags across ALL views for selective prediction (Risk-Coverage)
    err_pres_bin = (pred_pos != y).astype(np.float64)
    err_joint_bin = np.where(pos_m, ~((err_m <= 20.0) & (p_pres >= 0.5)), pred_pos == 1).astype(np.float64)
    err_loc_pos_bin = (errs > 20.0).astype(np.float64)

    # Fair uncertainty scores:
    # 1. Pure probabilistic uncertainty (same formula for BCE and EDL):
    p_clip = np.clip(p_pres, 1e-6, 1.0 - 1e-6)
    u_pres_prob = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))
    conf_joint_prob = np.where(pred_pos == 1, pj_peak, 1.0 - p_pres)
    u_joint_prob = 1.0 - conf_joint_prob
    u_loc_prob = 1.0 - pj_peak[pos_m]

    # 2. Evidential Subjective-Logic uncertainty: incorporates dynamic evidence strength e/(e+2)
    w_evid = e_view / (e_view + 2.0)
    u_epistemic = 2.0 / (e_view + 2.0)
    conf_pres_evid = w_evid * np.maximum(p_pres, 1.0 - p_pres)
    u_pres_evid = 1.0 - conf_pres_evid
    conf_joint_evid = np.where(pred_pos == 1, v_peak, w_evid * (1.0 - p_pres))
    u_joint_evid = 1.0 - conf_joint_evid
    u_loc_evid = 1.0 - v_peak[pos_m]

    # Beta predictive variance at view level: alpha = e*p, beta = e*(1-p), S = e + 2
    a_v = e_view * p_pres + 1.0
    b_v = e_view * (1.0 - p_pres) + 1.0
    s_v = a_v + b_v
    u_pres_beta_var = (a_v * b_v) / (s_v * s_v * (s_v + 1.0))

    # Calibration & Reliability diagrams (preserving exact per-row aligned order)
    pres_cal = compute_ece_brier_bins(p_pres, y, n_bins=10)
    sp_p_ord, sp_raw_ord, sp_y_ord = [], [], []
    n_sp_core, n_sp_bg = 0, 0
    for r in all_rows:
        if r["sp_p_core"]:
            sp_p_ord.extend(r["sp_p_core"])
            sp_raw_ord.extend(r["sp_raw_core"])
            sp_y_ord.extend([1.0] * len(r["sp_p_core"]))
            n_sp_core += len(r["sp_p_core"])
        if r["sp_p_bg"]:
            sp_p_ord.extend(r["sp_p_bg"])
            sp_raw_ord.extend(r["sp_raw_bg"])
            sp_y_ord.extend([0.0] * len(r["sp_p_bg"]))
            n_sp_bg += len(r["sp_p_bg"])
    sp_cal = compute_ece_brier_bins(np.asarray(sp_p_ord), np.asarray(sp_y_ord), n_bins=10)
    sp_raw_cal = compute_ece_brier_bins(np.asarray(sp_raw_ord), np.asarray(sp_y_ord), n_bins=10)

    # Stratification masks (positive views)
    m1_m = pos_n_lms == 1
    m2_m = pos_n_lms >= 2
    lm_off_fov_m = (pos_n_lms > 0) & (~pos_lm_in)
    lm_none_m = pos_n_lms == 0
    ctr_m = pos_reg == "pos_center"
    edge_m = pos_reg == "pos_edge"

    # Multi-landmark (M>=2) subset across ALL views (especially for Swapped Legend test)
    all_m2 = n_lms >= 2
    all_m2_pos = all_m2 & pos_m
    all_m2_neg = all_m2 & neg_m
    all_m2_hn = all_m2 & hn_eval_m

    # e_view self-awareness statistics
    pres_correct = pred_pos == y
    pos_hit20 = pos_m & (err_m <= 20.0)
    pos_miss20 = pos_m & (err_m > 20.0)

    def _safe_mean(arr: np.ndarray) -> float:
        return float(arr.mean()) if len(arr) > 0 else float("nan")

    def _safe_std(arr: np.ndarray) -> float:
        return float(arr.std()) if len(arr) > 0 else float("nan")

    summary: Dict[str, object] = {
        "n_total": int(n),
        "n_pos": int(pos_m.sum()),
        "n_neg": int(neg_m.sum()),
        "n_hard_neg": int(hn_only.sum()),
        "n_far_neg": int(fn_only.sum()),
        # Core localization
        "loc20": float(loc20_arr.mean()),
        "loc10": float(loc10_arr.mean()),
        "med_err_m": float(np.median(errs)),
        "mean_err_m": float(np.mean(errs)),
        "joint20": float(joint20_pos_arr.mean()),
        "all_view_acc20": float((1.0 - err_joint_bin).mean()) * 100.0,
        # Bootstrap 95% CIs on headline metrics
        "ci_loc20": bootstrap_ci(loc20_arr, n_boot=1000, seed=101),
        "ci_loc10": bootstrap_ci(loc10_arr, n_boot=1000, seed=102),
        "ci_med_err_m": bootstrap_ci(errs, n_boot=1000, seed=103, stat="median"),
        "ci_joint20": bootstrap_ci(joint20_pos_arr, n_boot=1000, seed=104),
        "ci_n_acc": bootstrap_ci((pred_pos[neg_m] == 0).astype(np.float64) * 100.0, n_boot=1000, seed=105),
        # Presence / GRES
        "pres_auroc": pres_auroc,
        "hard_neg_auroc": hard_neg_auroc,
        "pres_f1": float(pres_f1),
        "pos_recall": float(pos_recall),
        "n_acc": float(n_acc),
        "hard_neg_fpr": float(hard_neg_fpr),
        # Calibration
        "pres_ece": pres_cal["ece"],
        "pres_brier": pres_cal["brier"],
        "spatial_ece": sp_cal["ece"],
        "spatial_brier": sp_cal["brier"],
        "spatial_raw_ece": sp_raw_cal["ece"],
        "spatial_raw_brier": sp_raw_cal["brier"],
        "neg_v_max": float(neg_vmax[neg_m].mean()),
        "neg_d_mean": float(neg_dmean[neg_m].mean()),
        "reliability_pres": pres_cal,
        "reliability_spatial": sp_cal,
        "reliability_spatial_raw": sp_raw_cal,
        "spatial_calib_counts": {
            "n_core": int(n_sp_core),
            "n_bg": int(n_sp_bg),
            "bg_frac": float(n_sp_bg / max(n_sp_core + n_sp_bg, 1)),
        },
        # Selective prediction (Risk-Coverage / AURC / Err-AUROC)
        "rc_joint_evid": compute_risk_coverage(err_joint_bin, u_joint_evid),
        "rc_joint_prob": compute_risk_coverage(err_joint_bin, u_joint_prob),
        "rc_pres_evid": compute_risk_coverage(err_pres_bin, u_pres_evid),
        "rc_pres_prob": compute_risk_coverage(err_pres_bin, u_pres_prob),
        "rc_pres_beta_var": compute_risk_coverage(err_pres_bin, u_pres_beta_var),
        "rc_pres_epistemic": compute_risk_coverage(err_pres_bin, u_epistemic),
        "rc_loc_evid": compute_risk_coverage(err_loc_pos_bin, u_loc_evid),
        "rc_loc_prob": compute_risk_coverage(err_loc_pos_bin, u_loc_prob),
        # Stratified breakdown
        "strat": {
            "lm_in": {"n": int(pos_lm_in.sum()), "loc20": _safe_mean(loc20_arr[pos_lm_in]), "joint20": _safe_mean(joint20_pos_arr[pos_lm_in])},
            "lm_off_fov": {"n": int(lm_off_fov_m.sum()), "loc20": _safe_mean(loc20_arr[lm_off_fov_m]), "joint20": _safe_mean(joint20_pos_arr[lm_off_fov_m])},
            "lm_none": {"n": int(lm_none_m.sum()), "loc20": _safe_mean(loc20_arr[lm_none_m]), "joint20": _safe_mean(joint20_pos_arr[lm_none_m])},
            "m1": {"n": int(m1_m.sum()), "loc20": _safe_mean(loc20_arr[m1_m]), "joint20": _safe_mean(joint20_pos_arr[m1_m])},
            "m2plus": {
                "n_pos": int(m2_m.sum()),
                "n_all": int(all_m2.sum()),
                "loc20": _safe_mean(loc20_arr[m2_m]),
                "loc10": _safe_mean(loc10_arr[m2_m]),
                "med_err_m": float(np.median(errs[m2_m])) if m2_m.any() else float("nan"),
                "joint20": _safe_mean(joint20_pos_arr[m2_m]),
                "pres_auroc": float(compute_auroc(p_pres[all_m2], y[all_m2])) if all_m2.any() else float("nan"),
                "hard_neg_auroc": float(compute_auroc(p_pres[all_m2_hn], y[all_m2_hn])) if all_m2_hn.any() else float("nan"),
                "n_acc": float((pred_pos[all_m2_neg] == 0).mean()) * 100.0 if all_m2_neg.any() else float("nan"),
            },
            "center": {"n": int(ctr_m.sum()), "loc20": _safe_mean(loc20_arr[ctr_m]), "joint20": _safe_mean(joint20_pos_arr[ctr_m])},
            "edge": {"n": int(edge_m.sum()), "loc20": _safe_mean(loc20_arr[edge_m]), "joint20": _safe_mean(joint20_pos_arr[edge_m])},
        },
        # Dynamic evidence strength e_view analysis
        "e_stats": {
            "pos_mean": _safe_mean(e_view[pos_m]),
            "pos_std": _safe_std(e_view[pos_m]),
            "hard_neg_mean": _safe_mean(e_view[hn_only]),
            "hard_neg_std": _safe_std(e_view[hn_only]),
            "far_neg_mean": _safe_mean(e_view[fn_only]),
            "far_neg_std": _safe_std(e_view[fn_only]),
            "correct_mean": _safe_mean(e_view[pres_correct]),
            "wrong_mean": _safe_mean(e_view[~pres_correct]),
            "tp_mean": _safe_mean(e_view[tp_m]),
            "fp_mean": _safe_mean(e_view[fp_m]),
            "tn_mean": _safe_mean(e_view[tn_m]),
            "fn_mean": _safe_mean(e_view[fn_m]),
            "loc_hit20_mean": _safe_mean(e_view[pos_hit20]),
            "loc_miss20_mean": _safe_mean(e_view[pos_miss20]),
            "corr_e_decisive": float(np.corrcoef(e_view, np.abs(p_pres - 0.5))[0, 1]) if e_view.std() > 1e-6 else 0.0,
        },
    }

    arrays = {
        "view_id": view_id,
        "episode_idx": ep_idx,
        "is_present": y,
        "regime": reg,
        "n_lms": n_lms,
        "lm_in": lm_in.astype(np.int8),
        "p_pres": p_pres.astype(np.float32),
        "e_view": e_view.astype(np.float32),
        "err_m": err_m.astype(np.float32),
        "v_peak": v_peak.astype(np.float32),
        "u_peak": u_peak.astype(np.float32),
        "pj_peak": pj_peak.astype(np.float32),
        "neg_vmax": neg_vmax.astype(np.float32),
        "neg_dmean": neg_dmean.astype(np.float32),
    }
    return summary, arrays


@torch.no_grad()
def benchmark_latency_b1(
    model: EvidentialLocalGrounder,
    ds: Dataset,
    collator: IndexedCollator,
    device: torch.device,
    n_warmup: int = 10,
    n_timed: int = 100,
) -> Dict[str, float]:
    model.eval()
    torch.cuda.reset_peak_memory_stats(device)
    for i in range(n_warmup):
        batch = collator([ds[i % len(ds)]])
        _ = model(batch)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for i in range(n_timed):
        batch = collator([ds[(n_warmup + i) % len(ds)]])
        _ = model(batch)
    torch.cuda.synchronize(device)
    dt = (time.perf_counter() - t0) / n_timed
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    return {"latency_ms": float(dt * 1000.0), "fps": float(1.0 / dt), "peak_vram_gb": float(peak_gb)}


@torch.no_grad()
def export_qualitative_pixel_draw(
    model: EvidentialLocalGrounder,
    store: SceneAssetStore,
    specs: List[SampleSpec],
    arrays: Dict[str, np.ndarray],
    collator: IndexedCollator,
    device: torch.device,
    out_dir: Path,
    per_cat: int = 5,
) -> List[dict]:
    """
    Scan full val_unseen predictions from `v4_pixel_draw_40k` and export curated lossless PNG + (V, D, U) NPZ assets:
      - pos_multi_lm    : M>=2 positive, localized < 6m, strong belief peak, high p_pres
      - hard_neg_reject : hard_neg with landmark inside FOV, well-rejected (p_pres < 0.25, neg_vmax < 0.08)
      - ambiguous_edge  : edge or ambiguous positive view with elevated epistemic uncertainty (low e_view)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    y = arrays["is_present"]
    reg = arrays["regime"]
    n_lms = arrays["n_lms"]
    lm_in = arrays["lm_in"] > 0
    p_pres = arrays["p_pres"]
    e_view = arrays["e_view"]
    err_m = arrays["err_m"]
    v_peak = arrays["v_peak"]
    neg_vmax = arrays["neg_vmax"]

    # Pick diverse scenes for each category
    def _pick_diverse(cand_indices: List[int], k: int) -> List[int]:
        picked: List[int] = []
        used_scenes = set()
        for idx in cand_indices:
            sc = specs[idx].scene
            if sc not in used_scenes:
                picked.append(idx)
                used_scenes.add(sc)
                if len(picked) >= k:
                    return picked
        for idx in cand_indices:
            if idx not in picked:
                picked.append(idx)
                if len(picked) >= k:
                    break
        return picked

    pos_cands = np.where((y == 1) & (n_lms >= 2) & lm_in & (err_m <= 6.0) & (p_pres >= 0.78) & (v_peak >= 0.35))[0]
    pos_cands = sorted(pos_cands.tolist(), key=lambda i: (err_m[i] - 5.0 * v_peak[i]))
    sel_pos = _pick_diverse(pos_cands, per_cat)

    hn_cands = np.where((reg == "hard_neg") & lm_in & (p_pres <= 0.22) & (neg_vmax <= 0.08) & (e_view >= 4.5))[0]
    hn_cands = sorted(hn_cands.tolist(), key=lambda i: (p_pres[i] + neg_vmax[i]))
    sel_hn = _pick_diverse(hn_cands, per_cat)

    amb_cands = np.where((reg == "pos_edge") & lm_in & (e_view <= 2.3) & (p_pres >= 0.30) & (p_pres <= 0.72))[0]
    amb_cands = sorted(amb_cands.tolist(), key=lambda i: (e_view[i] + abs(p_pres[i] - 0.5)))
    sel_amb = _pick_diverse(amb_cands, per_cat)

    chosen = (
        [("pos_multi_lm", i) for i in sel_pos]
        + [("hard_neg_reject", i) for i in sel_hn]
        + [("ambiguous_edge", i) for i in sel_amb]
    )

    ds_sub = PerturbedPixelDrawDataset(store, [specs[i] for _, i in chosen], [i for _, i in chosen], variant="clean")
    meta_records: List[dict] = []
    for k_idx, (cat, orig_idx) in enumerate(chosen):
        s = specs[orig_idx]
        item = ds_sub[k_idx]
        batch = collator([item])
        out = model(batch)
        V = out["belief"][0].float().cpu().numpy()
        D = out["disbelief"][0].float().cpu().numpy()
        U = out["uncertainty"][0].float().cpu().numpy()
        p_pr = float(out["p_pres"][0].item())
        e_v = float(out["e_view"][0].item())

        tag = f"{cat}_{k_idx:02d}_ep{s.episode_idx}_{s.scene}"
        png_path = out_dir / f"{tag}.png"
        npz_path = out_dir / f"{tag}.npz"
        item["image"].save(png_path)
        np.savez_compressed(npz_path, belief=V, disbelief=D, uncertainty=U)

        gx, gy = compute_grid_world_coords(0.0, 0.0, 50.0, 32)
        r, c = np.unravel_index(np.argmax(V), V.shape)
        pred_rel = (float(gx[r, c]), float(gy[r, c]))
        gt_rel = (float(s.target_xy[0] - s.cx), float(s.target_xy[1] - s.cy))
        err_val = float(np.hypot(pred_rel[0] - gt_rel[0], pred_rel[1] - gt_rel[1])) if s.is_present else -1.0

        meta_records.append(
            {
                "tag": tag,
                "category": cat,
                "view_id": int(orig_idx),
                "episode_idx": int(s.episode_idx),
                "scene": s.scene,
                "regime": s.regime,
                "is_present": int(s.is_present),
                "description": s.description,
                "landmarks": [lm.name for lm in s.landmarks],
                "cx": float(s.cx),
                "cy": float(s.cy),
                "gt_rel_xy": [round(gt_rel[0], 2), round(gt_rel[1], 2)],
                "pred_rel_xy": [round(pred_rel[0], 2), round(pred_rel[1], 2)],
                "err_m": round(err_val, 2),
                "p_pres": round(p_pr, 4),
                "e_view": round(e_v, 4),
                "v_max": round(float(V.max()), 4),
                "d_mean": round(float(D.mean()), 4),
                "u_mean": round(float(U.mean()), 4),
                "png": str(png_path),
                "npz": str(npz_path),
            }
        )

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(meta_records, f, indent=2)
    return meta_records


def eval_single_model_on_splits(
    rname: str,
    ckpt_path: Path,
    store: SceneAssetStore,
    seen_specs: List[SampleSpec],
    unseen_specs: List[SampleSpec],
    out_root: Path,
    device: torch.device,
    batch_size: int,
    ddp: bool,
    world_size: int,
    rank: int,
    run_c_and_d: bool = False,
    model_path_override: str = "",
) -> Optional[dict]:
    t0 = time.time()
    model, processor, meta = load_m1_checkpoint(ckpt_path, device, model_path_override=model_path_override)
    use_lm = bool(meta.get("use_landmark_prior", 1))
    ablation = meta.get("ablation", "none")
    is_pixel_draw = ablation.startswith("pixel_draw")
    use_raw_calib = ablation in ("wo_edl", "pixel_draw_wo_edl")
    is_wo_presence = ablation in ("wo_presence", "pixel_draw_wo_presence")

    base_collator = Module1Collator(
        processor,
        num_hypotheses=int(meta.get("num_hypotheses", 8)),
        max_landmarks=4,
        use_landmark_prior=use_lm,
        lm_dropout=0.0,
    )
    collator = IndexedCollator(base_collator)

    def _make_ds(specs: List[SampleSpec], variant: str = "clean") -> Dataset:
        vids = list(range(rank, len(specs), world_size))
        sub = [specs[i] for i in vids]
        if is_pixel_draw:
            return PerturbedPixelDrawDataset(store, sub, vids, variant=variant)
        return IndexedModule1Dataset(Module1Dataset(store, sub), vids)

    ds_seen = _make_ds(seen_specs, "clean")
    ds_unseen = _make_ds(unseen_specs, "clean")

    res_seen = run_sharded_inference(
        model, ds_seen, collator, device, batch_size=batch_size,
        use_raw_p_joint_for_calib=use_raw_calib, is_wo_presence=is_wo_presence,
        ddp=ddp, world_size=world_size, rank=rank
    )
    res_unseen = run_sharded_inference(
        model, ds_unseen, collator, device, batch_size=batch_size,
        use_raw_p_joint_for_calib=use_raw_calib, is_wo_presence=is_wo_presence,
        ddp=ddp, world_size=world_size, rank=rank
    )

    model_dir = out_root / rname
    payload = None
    if rank == 0:
        model_dir.mkdir(parents=True, exist_ok=True)
        m_seen, arr_seen = res_seen
        m_unseen, arr_unseen = res_unseen
        np.savez_compressed(model_dir / "val_seen_preds.npz", **arr_seen)
        np.savez_compressed(model_dir / "val_unseen_preds.npz", **arr_unseen)
        lat = benchmark_latency_b1(model, ds_unseen, collator, device)
        payload = {
            "run_name": rname,
            "ablation": ablation,
            "use_landmark_prior": int(use_lm),
            "val_seen": m_seen,
            "val_unseen": m_unseen,
            "latency": lat,
            "eval_elapsed_s": round(time.time() - t0, 1),
        }
        print(
            f"[{rname}] unseen(n={m_unseen['n_total']}): Loc@20={m_unseen['loc20']:.2f}% Loc@10={m_unseen['loc10']:.2f}% "
            f"MedErr={m_unseen['med_err_m']:.1f}m Joint@20={m_unseen['joint20']:.2f}% "
            f"PresAUC={m_unseen['pres_auroc']:.4f} HN_AUC={m_unseen['hard_neg_auroc']:.4f} N-acc={m_unseen['n_acc']:.1f}% "
            f"PresECE={m_unseen['pres_ece']:.4f} SpECE={m_unseen['spatial_ece']:.4f} NegVmax={m_unseen['neg_v_max']:.3f} "
            f"AURC(evid)={m_unseen['rc_joint_evid']['aurc']:.4f} lat={lat['latency_ms']:.1f}ms ({time.time()-t0:.1f}s)",
            flush=True,
        )

    if run_c_and_d and is_pixel_draw:
        if ddp:
            dist.barrier()
        t_c = time.time()
        probes: Dict[str, object] = {}
        # Deterministic single-run probes
        for vname in ["blank_rgb", "contours_on_blank", "monochrome_no_legend", "swap_legend", "drop_all"]:
            ds_p = _make_ds(unseen_specs, variant=vname)
            r_p = run_sharded_inference(
                model, ds_p, collator, device, batch_size=batch_size,
                use_raw_p_joint_for_calib=use_raw_calib, is_wo_presence=is_wo_presence,
                ddp=ddp, world_size=world_size, rank=rank
            )
            if rank == 0:
                probes[vname] = r_p[0]
                m = r_p[0]
                m2 = m["strat"]["m2plus"]
                print(
                    f"  [Probe {vname:21s}] Loc@20={m['loc20']:.2f}% Joint@20={m['joint20']:.2f}% "
                    f"PresAUC={m['pres_auroc']:.4f} HN_AUC={m['hard_neg_auroc']:.4f} N-acc={m['n_acc']:.1f}% "
                    f"| M>=2: Loc@20={m2['loc20']:.2f}% HN_AUC={m2['hard_neg_auroc']:.4f}",
                    flush=True,
                )

        # 3-seed GIS/GPS shift (10m, 20m, 30m) & 50% landmark drop (sample std ddof=1 + per-seed records)
        seeds = [11, 22, 33]
        agg_keys = ["loc20", "loc10", "med_err_m", "joint20", "pres_auroc", "hard_neg_auroc", "n_acc", "spatial_ece", "neg_v_max"]
        for shift_m in [10.0, 20.0, 30.0]:
            seed_runs = []
            for sd in seeds:
                pspecs = perturb_specs_landmarks(unseen_specs, mode="shift", shift_m=shift_m, seed=sd)
                ds_p = _make_ds(pspecs, variant="clean")
                r_p = run_sharded_inference(
                    model, ds_p, collator, device, batch_size=batch_size,
                    use_raw_p_joint_for_calib=use_raw_calib, is_wo_presence=is_wo_presence,
                    ddp=ddp, world_size=world_size, rank=rank
                )
                if rank == 0:
                    seed_runs.append(r_p[0])
            if rank == 0:
                agg = {
                    k: {"mean": float(np.mean([x[k] for x in seed_runs])), "std": float(np.std([x[k] for x in seed_runs], ddof=1))}
                    for k in agg_keys
                }
                agg["seeds"] = list(seeds)
                agg["per_seed"] = [{k: float(x[k]) for k in agg_keys} for x in seed_runs]
                probes[f"shift_{int(shift_m)}m"] = agg
                print(
                    f"  [Probe shift_{int(shift_m):2d}m (3-seed)] Loc@20={agg['loc20']['mean']:.2f}±{agg['loc20']['std']:.2f}% "
                    f"Joint@20={agg['joint20']['mean']:.2f}±{agg['joint20']['std']:.2f}% "
                    f"HN_AUC={agg['hard_neg_auroc']['mean']:.4f}±{agg['hard_neg_auroc']['std']:.4f}",
                    flush=True,
                )

        drop_runs = []
        for sd in seeds:
            pspecs = perturb_specs_landmarks(unseen_specs, mode="drop", drop_prob=0.5, seed=sd)
            ds_p = _make_ds(pspecs, variant="clean")
            r_p = run_sharded_inference(
                model, ds_p, collator, device, batch_size=batch_size,
                use_raw_p_joint_for_calib=use_raw_calib, is_wo_presence=is_wo_presence,
                ddp=ddp, world_size=world_size, rank=rank
            )
            if rank == 0:
                drop_runs.append(r_p[0])
        if rank == 0:
            agg_d = {
                k: {"mean": float(np.mean([x[k] for x in drop_runs])), "std": float(np.std([x[k] for x in drop_runs], ddof=1))}
                for k in agg_keys
            }
            agg_d["seeds"] = list(seeds)
            agg_d["per_seed"] = [{k: float(x[k]) for k in agg_keys} for x in drop_runs]
            probes["drop_50pct"] = agg_d
            print(
                f"  [Probe drop_50pct (3-seed)] Loc@20={agg_d['loc20']['mean']:.2f}±{agg_d['loc20']['std']:.2f}% "
                f"Joint@20={agg_d['joint20']['mean']:.2f}±{agg_d['joint20']['std']:.2f}% "
                f"HN_AUC={agg_d['hard_neg_auroc']['mean']:.4f}±{agg_d['hard_neg_auroc']['std']:.4f}",
                flush=True,
            )
            payload["probes_unseen"] = probes
            payload["probes_elapsed_s"] = round(time.time() - t_c, 1)

            # Experiment 1D qualitative export
            qual_meta = export_qualitative_pixel_draw(
                model, store, unseen_specs, arr_unseen, collator, device, out_root / "qualitative_assets", per_cat=5
            )
            payload["qualitative_exported"] = len(qual_meta)
            print(f"  [Qual Export] Saved {len(qual_meta)} curated samples to {out_root / 'qualitative_assets'}", flush=True)

        if ddp:
            dist.barrier()

    if rank == 0 and payload is not None:
        with open(model_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    del model
    torch.cuda.empty_cache()
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_root", type=str, default="./runs/m1")
    parser.add_argument("--specs_dir", type=str, default="./runs/eval_specs")
    parser.add_argument("--out_root", type=str, default="./runs/m1_eval")
    parser.add_argument("--models", type=str, nargs="+", required=True)
    parser.add_argument("--model_path", type=str, default=os.environ.get("QWEN_MODEL_PATH", ""), help="Optional backbone override (takes precedence over checkpoint metadata)")
    parser.add_argument("--run_probes_for", type=str, default="lanav_m1")
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = world_size > 1
    if ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=60))
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda:0")

    try:
        store = SceneAssetStore()
        specs_dir = Path(args.specs_dir)
        seen_specs = load_frozen_paired_specs(store, specs_dir / "val_seen_full_paired.json")
        unseen_specs = load_frozen_paired_specs(store, specs_dir / "val_unseen_full_paired.json")
        if rank == 0:
            print(
                f"Loaded frozen Option B paired specs: val_seen={len(seen_specs)}, val_unseen={len(unseen_specs)}, world_size={world_size}",
                flush=True,
            )

        runs_root = Path(args.runs_root)
        out_root = Path(args.out_root)
        for rname in args.models:
            ckpt_p = runs_root / rname / "ckpt_ep1.pt"
            if not ckpt_p.exists():
                if rank == 0:
                    print(f"[SKIP] Missing checkpoint: {ckpt_p}", flush=True)
                continue
            eval_single_model_on_splits(
                rname=rname,
                ckpt_path=ckpt_p,
                store=store,
                seen_specs=seen_specs,
                unseen_specs=unseen_specs,
                out_root=out_root,
                device=device,
                batch_size=args.batch_size,
                ddp=ddp,
                world_size=world_size,
                rank=rank,
                run_c_and_d=(rname == args.run_probes_for),
                model_path_override=args.model_path,
            )
    finally:
        if ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
