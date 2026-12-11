"""
Module 1 Controlled Ablation Trainer (leaves frozen model.py & train_eval.py untouched).

Four 100%-fair controlled ablations on the exact same train_seen 40k (seed=42),
val_seen 1,200 (seed=1001), and val_unseen 1,200 (seed=2002) splits:

  1. --ablation pixel_draw (v4_pixel_draw_40k):
       Replaces 4.1.1 Anchor Geometry Alignment (SlotBoundLandmarkFusion) with direct
       color-coded landmark polygon overlays drawn on the 512x512 RGB image + text legend
       ("Landmarks overlaid on image: Red: <name>; ..."), keeping the exact same 25%
       landmark dropout during training, Qwen3-VL-4B + LoRA r=16, EvidentialGroundingHead,
       and EvidentialGroundingLoss.

  2. --ablation wo_edl (v4_wo_edl_40k):
       Keeps 4.1.1 Anchor Geometry Alignment 100% intact, and replaces 4.1.2/4.1.3
       evidential parameterization & MSE-EDL+KL loss with a strong, calibrated probabilistic
       baseline: L_pres + L_loc + 2.0 * L_bce_spatial on p_joint = p_pres * sigmoid(logit_pos)
       (using the exact same foreground core mask, clean background mask, and top-16 hard
       background mining), with prec_head disabled and fixed e_view = 3.0 for downstream interface.

  3. --ablation wo_anchor_emb (v4_wo_anchor_emb_40k):
       Keeps continuous 6D grid geometry and 4D view-level summary from 4.1.1, but removes
       distinct per-landmark shared anchor embeddings e_m (all landmarks share an identical
       unindexed constant vector on both visual and text sides), testing multi-landmark binding.

  4. --ablation wo_presence (v4_wo_presence_40k):
       Keeps 4.1.1 and EvidentialGroundingLoss intact, but removes the decoupled global presence
       head p_pres (coupled single-branch grounding: p_joint = sigmoid(logit_pos), L_pres=0,
       derived p_pres = max_x sigmoid(logit_pos(x))).

  5. --ablation dual_scale (v4_dual_scale_40k):
       Combines pixel-level visual contour prompting (512x512 thin color-coded contour overlay
       for in-view landmarks entering the frozen ViT) WITH full 4.1.1 continuous relative
       geometry & shared anchor binding (covering both in-view smooth gradients and off-view
       landmarks), with synchronized 25% multimodal landmark dropout during training.
"""

from __future__ import annotations
import sys
from pathlib import Path as _RepoPath
_REPO_ROOT = str(_RepoPath(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

# Prevent Rust tokenizers & OpenCV threadpool fork deadlocks under DDP DataLoader
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoProcessor

from lanav.data.citynav_data import (
    Module1Dataset,
    SceneAssetStore,
    build_target_maps,
    compute_landmark_geo_features,
    sample_viewpoints_from_split,
)
from lanav.data.landmark_prompt import OVERLAY_COLORS, draw_landmarks_on_rgb
from lanav.models.evidence_vlm import EvidentialGroundingLoss, EvidentialLocalGrounder, Module1Collator
from lanav.models.train_utils import compute_nonvisual_shortcut_baselines, evaluate_split, save_trainable_checkpoint


class PixelDrawDataset(Dataset):
    """Dataset that overlays landmark contours directly onto RGB and prepends color legend to description."""

    def __init__(
        self,
        store: SceneAssetStore,
        specs: list,
        lm_dropout: float = 0.0,
        img_size: int = 512,
        patch_grid: int = 16,
        out_grid: int = 32,
        half_size: float = 50.0,
        max_landmarks: int = 4,
    ):
        self.store = store
        self.specs = specs
        self.lm_dropout = float(lm_dropout)
        self.img_size = img_size
        self.patch_grid = patch_grid
        self.out_grid = out_grid
        self.half_size = half_size
        self.max_landmarks = max_landmarks
        self.store.preload_scenes([s.scene for s in specs])

    def __len__(self) -> int:
        return len(self.specs)

    def __getitem__(self, idx: int) -> dict:
        s = self.specs[idx]
        rgb = self.store.crop_north_up(s.scene, s.cx, s.cy, half_size=self.half_size, out_size=self.img_size)
        valid_ratio = float((rgb.sum(axis=-1) > 0).mean())

        dropped = self.lm_dropout > 0.0 and random.random() < self.lm_dropout
        if (not dropped) and len(s.landmarks) > 0:
            rgb_out, legend = draw_landmarks_on_rgb(
                rgb, s.landmarks, s.cx, s.cy, half_size=self.half_size, max_landmarks=self.max_landmarks
            )
            desc = f"Landmarks overlaid on image: {'; '.join(legend)}. {s.description}"
        else:
            rgb_out = rgb
            desc = s.description

        # Still populate lm_geo_summary & lm_valid ONLY for evaluation stratification (lm_in / lm_out);
        # Model has use_landmark_prior=False so it NEVER reads lm_geo_grid or lm_geo_summary!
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
        }


class DualScaleDataset(Dataset):
    """
    Dual-Scale Anchor Geometry Alignment dataset:
      - Pixel scale (pre-ViT): overlays crisp color-coded contours on 512x512 RGB for in-view landmarks
      - Grid & view scale (post-ViT + text): full 6D continuous relative geometry, 4D view summary,
        and shared anchor embeddings (with synchronized landmark dropout across both scales).
    """

    def __init__(
        self,
        store: SceneAssetStore,
        specs: list,
        lm_dropout: float = 0.0,
        img_size: int = 512,
        patch_grid: int = 16,
        out_grid: int = 32,
        half_size: float = 50.0,
        max_landmarks: int = 4,
    ):
        self.store = store
        self.specs = specs
        self.lm_dropout = float(lm_dropout)
        self.img_size = img_size
        self.patch_grid = patch_grid
        self.out_grid = out_grid
        self.half_size = half_size
        self.max_landmarks = max_landmarks
        self.store.preload_scenes([s.scene for s in specs])

    def __len__(self) -> int:
        return len(self.specs)

    def __getitem__(self, idx: int) -> dict:
        s = self.specs[idx]
        rgb = self.store.crop_north_up(s.scene, s.cx, s.cy, half_size=self.half_size, out_size=self.img_size)
        valid_ratio = float((rgb.sum(axis=-1) > 0).mean())

        n_patches = self.patch_grid * self.patch_grid
        lm_geo_grid = np.zeros((self.max_landmarks, n_patches, 6), dtype=np.float32)
        lm_geo_summary = np.zeros((self.max_landmarks, 4), dtype=np.float32)
        lm_valid = np.zeros((self.max_landmarks,), dtype=np.float32)
        lm_names: List[str] = []

        dropped = self.lm_dropout > 0.0 and random.random() < self.lm_dropout
        if (not dropped) and len(s.landmarks) > 0:
            rgb_out, _ = draw_landmarks_on_rgb(
                rgb, s.landmarks, s.cx, s.cy, half_size=self.half_size, max_landmarks=self.max_landmarks
            )
            for l_idx, lm in enumerate(s.landmarks[: self.max_landmarks]):
                g_grid, g_sum = compute_landmark_geo_features(
                    lm.contour, s.cx, s.cy, half_size=self.half_size, grid_size=self.patch_grid
                )
                lm_geo_grid[l_idx] = g_grid
                lm_geo_summary[l_idx] = g_sum
                lm_valid[l_idx] = 1.0
                cname, _ = OVERLAY_COLORS[l_idx % len(OVERLAY_COLORS)]
                # Annotate color tag iff landmark polygon overlaps the 512x512 RGB crop (exact match with draw_landmarks_on_rgb)
                pts = lm.contour
                in_rgb = False
                if pts is not None and len(pts) >= 3:
                    px = ((pts[:, 0] - (s.cx - self.half_size)) / (2.0 * self.half_size)) * self.img_size
                    py = (((s.cy + self.half_size) - pts[:, 1]) / (2.0 * self.half_size)) * self.img_size
                    in_rgb = not (px.max() < 0 or px.min() >= self.img_size or py.max() < 0 or py.min() >= self.img_size)
                if in_rgb:
                    lm_names.append(f"{lm.name} ({cname})")
                else:
                    lm_names.append(lm.name)
        else:
            rgb_out = rgb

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
            "description": s.description,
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
        }


class CalibratedProbabilisticLoss(nn.Module):
    """
    Fair non-evidential baseline loss (w/o EDL):
      L_pres (BCE) + L_loc (positive-only Spatial Softmax KL) + 2.0 * L_bce_spatial
    where L_bce_spatial calibrates p_joint = p_pres * sigmoid(logit_pos) using the exact same
    foreground core mask (y >= 0.5), clean background mask (y < 0.05), and top-16 hard background mining.
    """

    def __init__(self, w_pres: float = 1.0, w_loc: float = 1.0, w_spatial: float = 2.0):
        super().__init__()
        self.w_pres = w_pres
        self.w_loc = w_loc
        self.w_spatial = w_spatial

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: dict,
        global_step: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = outputs["pres_logit"].device
        y_pres = batch["is_present"].to(device, dtype=torch.float32)
        y_mask = batch["target_mask"].to(device, dtype=torch.float32)
        y_dist = batch["target_dist"].to(device, dtype=torch.float32)

        loss_pres = F.binary_cross_entropy_with_logits(outputs["pres_logit"].float(), y_pres)

        pos_idx = y_pres > 0.5
        if pos_idx.any():
            gt_d = y_dist[pos_idx].flatten(1)
            log_p_logit = F.log_softmax(outputs["logit_pos"][pos_idx].float().flatten(1), dim=-1)
            loss_loc = -(gt_d * log_p_logit).sum(dim=-1).mean()
        else:
            loss_loc = outputs["logit_pos"].sum() * 0.0

        # Calibrated spatial BCE on p_joint = p_pres * sigmoid(logit_pos)
        p_joint = (outputs["p_pres"].float()[:, None, None] * torch.sigmoid(outputs["logit_pos"].float())).clamp(
            1e-6, 1.0 - 1e-6
        )
        bce_pos = -torch.log(p_joint)
        bce_neg = -torch.log(1.0 - p_joint)

        core_mask = (y_mask >= 0.5).float()
        bg_mask = (y_mask < 0.05).float()

        neg_mean = (bce_neg * bg_mask).sum() / bg_mask.sum().clamp(min=1.0)
        neg_top16 = torch.topk((bce_neg * bg_mask).flatten(1), k=16, dim=-1).values.mean()
        loss_sp_neg = 0.5 * neg_mean + 0.5 * neg_top16

        if core_mask.sum() > 0.5:
            loss_sp_pos = (bce_pos * core_mask).sum() / core_mask.sum().clamp(min=1.0)
        else:
            loss_sp_pos = loss_sp_neg * 0.0

        loss_spatial = loss_sp_pos + loss_sp_neg
        total = self.w_pres * loss_pres + self.w_loc * loss_loc + self.w_spatial * loss_spatial
        return total, {
            "loss": float(total.detach().item()),
            "l_pres": float(loss_pres.detach().item()),
            "l_loc": float(loss_loc.detach().item()),
            "l_edl_pos": float(loss_sp_pos.detach().item()),
            "l_edl_neg": float(loss_sp_neg.detach().item()),
            "l_edl_kl": 0.0,
        }


def patch_fixed_e_view(model: EvidentialLocalGrounder, const_e: float = 3.0) -> None:
    """Disable prec_head gradients and lock e_view to a constant for the w/o EDL baseline."""
    for p in model.head.prec_head.parameters():
        p.requires_grad = False

    orig_head_forward = model.head.forward

    def _fixed_forward(*args, **kwargs):
        out = orig_head_forward(*args, **kwargs)
        e_const = torch.full_like(out["e_view"], const_e)
        p_joint = out["p_pres"][:, None, None] * torch.sigmoid(out["logit_pos"])
        alpha = e_const[:, None, None] * p_joint
        beta = e_const[:, None, None] * (1.0 - p_joint)
        S_total = alpha + beta + model.head.kappa
        out["e_view"] = e_const
        out["alpha"] = alpha
        out["beta"] = beta
        out["belief"] = alpha / S_total
        out["disbelief"] = beta / S_total
        out["uncertainty"] = model.head.kappa / S_total
        out["expected_prob"] = (alpha + 1.0) / S_total
        return out

    model.head.forward = _fixed_forward


def patch_wo_anchor_emb(model: EvidentialLocalGrounder) -> None:
    """Remove per-landmark identity differentiation: tie all slots to a single shared vector."""
    lf = model.landmark_fusion
    lf.slot_embed.requires_grad = False
    for p in lf.slot_mod.parameters():
        p.requires_grad = False

    def _forward_visual_no_id(lm_geo_grid: torch.Tensor, lm_valid: torch.Tensor) -> torch.Tensor:
        g = lf.geo_mlp(lm_geo_grid)  # (B, L_max, 256, H)
        w = lm_valid[:, :, None, None]
        fused = (g * w).sum(dim=1)
        denom = lm_valid.sum(dim=1, keepdim=True).clamp(min=1.0).sqrt().unsqueeze(-1)
        delta_vis = lf.out_proj(fused / denom)
        has_any = (lm_valid.sum(dim=1) > 0.5).to(delta_vis.dtype)[:, None, None]
        return delta_vis * has_any

    def _get_shared_slot_embeds() -> torch.Tensor:
        # Identical constant slot vector across all landmark slots -> zero identity binding
        shared = lf.slot_embed[0:1].expand_as(lf.slot_embed)
        return lf.slot_to_llm(shared)

    lf.forward_visual = _forward_visual_no_id
    lf.get_slot_llm_embeds = _get_shared_slot_embeds


def patch_wo_presence(model: EvidentialLocalGrounder) -> None:
    """Coupled single-branch grounding without decoupled global presence head p_pres."""
    for p in model.head.pres_head.parameters():
        p.requires_grad = False
    orig_head_forward = model.head.forward

    def _coupled_forward(*args, **kwargs):
        out = orig_head_forward(*args, **kwargs)
        p_tilde = torch.sigmoid(out["logit_pos"])
        # Coupled single-branch: p_joint = sigmoid(logit_pos), global presence derived from spatial peak
        p_max = p_tilde.flatten(1).amax(dim=-1)
        e_view = out["e_view"]
        alpha = e_view[:, None, None] * p_tilde
        beta = e_view[:, None, None] * (1.0 - p_tilde)
        S_total = alpha + beta + model.head.kappa
        out["p_pres"] = p_max
        out["pres_logit"] = out["logit_pos"].flatten(1).amax(dim=-1)
        out["alpha"] = alpha
        out["beta"] = beta
        out["belief"] = alpha / S_total
        out["disbelief"] = beta / S_total
        out["uncertainty"] = model.head.kappa / S_total
        out["expected_prob"] = (alpha + 1.0) / S_total
        return out

    model.head.forward = _coupled_forward


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ablation",
        type=str,
        required=True,
        choices=[
            "pixel_draw",
            "pixel_draw_wo_edl",
            "pixel_draw_wo_presence",
            "wo_edl",
            "wo_anchor_emb",
            "wo_presence",
            "dual_scale",
        ],
    )
    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--model_path", type=str, default=os.environ.get("QWEN_MODEL_PATH", "Qwen/Qwen3-VL-4B-Instruct"))
    parser.add_argument("--lm_dropout", type=float, default=0.25)
    parser.add_argument("--eval_mid", type=int, default=1)
    parser.add_argument("--train_samples", type=int, default=40000)
    parser.add_argument("--val_samples", type=int, default=1200)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--lr_lora", type=float, default=2e-4)
    parser.add_argument("--lr_head", type=float, default=5e-4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--num_hypotheses", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_root", type=str, default="./runs/m1")
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = world_size > 1
    is_main = (rank == 0)

    if ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=45))
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda:0")

    try:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)

        is_pixel_draw = args.ablation.startswith("pixel_draw")
        use_lm = not is_pixel_draw  # pixel_draw variants replace 4.1.1 continuous geo injection entirely
        out_dir = Path(args.out_root) / args.exp_name
        if is_main:
            out_dir.mkdir(parents=True, exist_ok=True)
            eff_bs = args.batch_size * args.grad_accum * world_size
            print(
                f"[{args.exp_name}] ablation={args.ablation} use_lm={use_lm} world_size={world_size} "
                f"bs={args.batch_size}x{args.grad_accum}x{world_size}={eff_bs} train={args.train_samples} val={args.val_samples}",
                flush=True,
            )

        t_data = time.time()
        store = SceneAssetStore()
        train_specs = sample_viewpoints_from_split(store, "train_seen", max_samples=args.train_samples, seed=args.seed)
        val_seen_specs = sample_viewpoints_from_split(store, "val_seen", max_samples=args.val_samples, seed=1001) if is_main else []
        val_unseen_specs = sample_viewpoints_from_split(store, "val_unseen", max_samples=args.val_samples, seed=2002) if is_main else []

        if is_pixel_draw:
            train_ds = PixelDrawDataset(store, train_specs, lm_dropout=args.lm_dropout)
            val_seen_ds = PixelDrawDataset(store, val_seen_specs, lm_dropout=0.0) if is_main else None
            val_unseen_ds = PixelDrawDataset(store, val_unseen_specs, lm_dropout=0.0) if is_main else None
        elif args.ablation == "dual_scale":
            train_ds = DualScaleDataset(store, train_specs, lm_dropout=args.lm_dropout)
            val_seen_ds = DualScaleDataset(store, val_seen_specs, lm_dropout=0.0) if is_main else None
            val_unseen_ds = DualScaleDataset(store, val_unseen_specs, lm_dropout=0.0) if is_main else None
        else:
            train_ds = Module1Dataset(store, train_specs)
            val_seen_ds = Module1Dataset(store, val_seen_specs) if is_main else None
            val_unseen_ds = Module1Dataset(store, val_unseen_specs) if is_main else None

        if is_main:
            print(
                f"Data ready in {time.time()-t_data:.1f}s | train={len(train_ds)} "
                f"val_seen={len(val_seen_ds)} val_unseen={len(val_unseen_ds)}",
                flush=True,
            )

        processor = AutoProcessor.from_pretrained(args.model_path)
        # Note: DualScaleDataset already applies synchronized 25% dropout across both RGB contour & geo tensors!
        collator_drop = 0.0 if args.ablation == "dual_scale" else (args.lm_dropout if use_lm else 0.0)
        train_collator = Module1Collator(
            processor,
            num_hypotheses=args.num_hypotheses,
            max_landmarks=4,
            use_landmark_prior=use_lm,
            lm_dropout=collator_drop,
        )
        val_collator = Module1Collator(
            processor,
            num_hypotheses=args.num_hypotheses,
            max_landmarks=4,
            use_landmark_prior=use_lm,
            lm_dropout=0.0,
        )

        train_sampler = (
            DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
            if ddp
            else None
        )
        dl_gen = torch.Generator()
        dl_gen.manual_seed(args.seed + 1000 * rank)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=train_sampler,
            shuffle=(train_sampler is None),
            num_workers=args.num_workers,
            pin_memory=True,
            collate_fn=train_collator,
            drop_last=True,
            worker_init_fn=_seed_worker,
            generator=dl_gen,
        )
        # Use num_workers=0 for val loaders to avoid POSIX fork() deadlocks after CUDA/NCCL initialization
        val_seen_loader = (
            DataLoader(val_seen_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0, pin_memory=True, collate_fn=val_collator)
            if is_main
            else None
        )
        val_unseen_loader = (
            DataLoader(val_unseen_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0, pin_memory=True, collate_fn=val_collator)
            if is_main
            else None
        )

        raw_model = EvidentialLocalGrounder(
            model_path=args.model_path,
            num_hypotheses=args.num_hypotheses,
            max_landmarks=4,
            use_landmark_prior=use_lm,
            lora_r=args.lora_r,
            lora_alpha=args.lora_r * 2,
        ).to(device)

        kl_warm = max(50, ((len(train_loader) * args.epochs) // args.grad_accum) // 3)
        if args.ablation in ("wo_edl", "pixel_draw_wo_edl"):
            patch_fixed_e_view(raw_model, const_e=3.0)
            criterion = CalibratedProbabilisticLoss(w_pres=1.0, w_loc=1.0, w_spatial=2.0)
        elif args.ablation == "wo_anchor_emb":
            patch_wo_anchor_emb(raw_model)
            criterion = EvidentialGroundingLoss(w_pres=1.0, w_loc=1.0, w_edl=2.0, kl_max_weight=0.20, kl_warmup_steps=kl_warm)
        elif args.ablation in ("wo_presence", "pixel_draw_wo_presence"):
            patch_wo_presence(raw_model)
            criterion = EvidentialGroundingLoss(w_pres=0.0, w_loc=1.0, w_edl=2.0, kl_max_weight=0.20, kl_warmup_steps=kl_warm)
        else:
            criterion = EvidentialGroundingLoss(w_pres=1.0, w_loc=1.0, w_edl=2.0, kl_max_weight=0.20, kl_warmup_steps=kl_warm)

        param_info = raw_model.trainable_parameter_summary()
        if is_main:
            print("Params:", {k: f"{v/1e6:.2f}M" for k, v in param_info.items()}, flush=True)

        # Separate rank RNG for any in-process random dropout after identical model init
        if ddp:
            random.seed(args.seed + 997 * rank)
            np.random.seed(args.seed + 997 * rank)
            model = DDP(raw_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        else:
            model = raw_model

        lora_params = [p for n, p in raw_model.named_parameters() if p.requires_grad and "lora_" in n]
        new_params = [p for n, p in raw_model.named_parameters() if p.requires_grad and "lora_" not in n]
        optimizer = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": args.lr_lora, "weight_decay": 0.01},
                {"params": new_params, "lr": args.lr_head, "weight_decay": 0.01},
            ]
        )

        total_opt_steps = max(1, (len(train_loader) * args.epochs) // args.grad_accum)
        warmup_steps = max(10, int(0.06 * total_opt_steps))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        t_start = time.time()
        global_opt_step = 0
        mid_step = (total_opt_steps // 2) if (args.eval_mid and total_opt_steps >= 600) else -1
        history = []

        meta_save = dict(vars(args))
        meta_save["use_landmark_prior"] = int(use_lm)
        meta_save["world_size"] = world_size
        meta_save["effective_batch_size"] = args.batch_size * args.grad_accum * world_size

        for epoch in range(1, args.epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running = {"loss": 0.0, "l_pres": 0.0, "l_loc": 0.0, "l_edl_pos": 0.0, "l_edl_neg": 0.0}
            count_since_log = 0

            for step_idx, batch in enumerate(train_loader, start=1):
                is_sync_step = (step_idx % args.grad_accum == 0) or (step_idx == len(train_loader))
                sync_ctx = model.no_sync() if (ddp and not is_sync_step) else nullcontext()
                with sync_ctx:
                    out = model(batch)
                    loss, m = criterion(out, batch, global_step=global_opt_step)
                    if ddp and len(new_params) > 0:
                        # Guarantee all trainable fusion/head params stay in autograd graph when all B samples drop landmarks
                        loss = loss + 0.0 * sum(p.sum() for p in new_params)
                    (loss / args.grad_accum).backward()

                for k in running:
                    running[k] += m[k]
                count_since_log += 1

                if is_sync_step:
                    torch.nn.utils.clip_grad_norm_(lora_params + new_params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_opt_step += 1

                    if is_main and (global_opt_step % args.log_every == 0 or global_opt_step == total_opt_steps):
                        elapsed = time.time() - t_start
                        avg = {k: running[k] / max(1, count_since_log) for k in running}
                        lr_cur = scheduler.get_last_lr()[0]
                        vram = torch.cuda.max_memory_allocated(device) / 1024**3
                        print(
                            f"Ep {epoch} | step {global_opt_step:4d}/{total_opt_steps} | "
                            f"loss={avg['loss']:.3f} (pres={avg['l_pres']:.3f}, loc={avg['l_loc']:.3f}, "
                            f"sp+={avg['l_edl_pos']:.3f}, sp-={avg['l_edl_neg']:.3f}) | "
                            f"lr={lr_cur:.2e} | vram={vram:.1f}G | {elapsed/60:.1f}m",
                            flush=True,
                        )
                        history.append({"step": global_opt_step, **avg})
                        running = {k: 0.0 for k in running}
                        count_since_log = 0

                    if global_opt_step == mid_step:
                        if ddp:
                            dist.barrier()
                        if is_main:
                            t_mid = time.time()
                            m_mid_seen = evaluate_split(raw_model, val_seen_loader, device)
                            m_mid_unseen = evaluate_split(raw_model, val_unseen_loader, device)
                            print(
                                f"[MID-EVAL step {global_opt_step}/{total_opt_steps} in {time.time()-t_mid:.1f}s]\n"
                                f"  val_seen  : Loc@20m={m_mid_seen['loc20']:.2f}% (lm_in={m_mid_seen['loc20_lm_in']:.1f}% lm_out={m_mid_seen['loc20_lm_out']:.1f}%) "
                                f"Joint@20m={m_mid_seen['joint20']:.2f}% PresAUC={m_mid_seen['pres_auroc']:.4f} HN_AUC={m_mid_seen['hard_neg_auroc']:.4f} NegVmax={m_mid_seen['neg_v_max']:.3f}\n"
                                f"  val_unseen: Loc@20m={m_mid_unseen['loc20']:.2f}% (lm_in={m_mid_unseen['loc20_lm_in']:.1f}% lm_out={m_mid_unseen['loc20_lm_out']:.1f}%) "
                                f"Joint@20m={m_mid_unseen['joint20']:.2f}% PresAUC={m_mid_unseen['pres_auroc']:.4f} HN_AUC={m_mid_unseen['hard_neg_auroc']:.4f} NegVmax={m_mid_unseen['neg_v_max']:.3f}",
                                flush=True,
                            )
                            save_trainable_checkpoint(raw_model, out_dir / "ckpt_mid.pt", meta=meta_save)
                            with open(out_dir / "metrics_mid.json", "w", encoding="utf-8") as f:
                                json.dump({"step": global_opt_step, "val_seen": m_mid_seen, "val_unseen": m_mid_unseen}, f, indent=2)
                        if ddp:
                            dist.barrier()
                        model.train()

            if ddp:
                dist.barrier()
            if is_main:
                t_ev = time.time()
                m_seen = evaluate_split(raw_model, val_seen_loader, device)
                m_unseen = evaluate_split(raw_model, val_unseen_loader, device)
                diag_blank_rgb = evaluate_split(raw_model, val_unseen_loader, device, perturb="blank_rgb")
                diag_shuffle_lm = evaluate_split(raw_model, val_unseen_loader, device, perturb="shuffle_lm") if use_lm else None

                print(
                    f"[EVAL Ep {epoch} in {time.time()-t_ev:.1f}s]\n"
                    f"  val_seen  : Loc@20m={m_seen['loc20']:.2f}% (lm_in={m_seen['loc20_lm_in']:.1f}% lm_out={m_seen['loc20_lm_out']:.1f}%) "
                    f"Loc@10m={m_seen['loc10']:.2f}% MedErr={m_seen['med_err_m']:.1f}m Joint@20m={m_seen['joint20']:.2f}% | "
                    f"PresAUROC={m_seen['pres_auroc']:.4f} HN_AUROC={m_seen['hard_neg_auroc']:.4f} NegD={m_seen['neg_d_mean']:.3f} NegVmax={m_seen['neg_v_max']:.3f}\n"
                    f"  val_unseen: Loc@20m={m_unseen['loc20']:.2f}% (lm_in={m_unseen['loc20_lm_in']:.1f}% lm_out={m_unseen['loc20_lm_out']:.1f}%) "
                    f"Loc@10m={m_unseen['loc10']:.2f}% MedErr={m_unseen['med_err_m']:.1f}m Joint@20m={m_unseen['joint20']:.2f}% | "
                    f"PresAUROC={m_unseen['pres_auroc']:.4f} HN_AUROC={m_unseen['hard_neg_auroc']:.4f} NegD={m_unseen['neg_d_mean']:.3f} NegVmax={m_unseen['neg_v_max']:.3f}",
                    flush=True,
                )

                results = {
                    "args": meta_save,
                    "params": param_info,
                    "epoch": epoch,
                    "train_time_min": (time.time() - t_start) / 60.0,
                    "val_seen": m_seen,
                    "val_unseen": m_unseen,
                    "diag_blank_rgb_unseen": diag_blank_rgb,
                    "diag_shuffle_lm_unseen": diag_shuffle_lm,
                    "history": history,
                }
                with open(out_dir / f"metrics_ep{epoch}.json", "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2)
                save_trainable_checkpoint(raw_model, out_dir / f"ckpt_ep{epoch}.pt", meta=meta_save)
            if ddp:
                dist.barrier()
    finally:
        if ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
