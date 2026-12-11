"""
Module 1 Training & Offline Evaluation Script (Single GPU, Test Workspace).

Strict split discipline:
- Trains ONLY on viewpoints sampled from `train_seen` (24 scenes).
- Evaluates offline on deterministic held-out viewpoints from `val_seen` and `val_unseen`.
- NEVER touches `test_unseen`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoProcessor

from lanav.data.citynav_data import (
    Module1Dataset,
    SceneAssetStore,
    compute_grid_world_coords,
    compute_landmark_geo_features,
    sample_viewpoints_from_split,
)
from lanav.models.evidence_vlm import EvidentialGroundingLoss, EvidentialLocalGrounder, Module1Collator


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact Mann-Whitney U / ROC-AUC without sklearn dependency."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Rank-based exact AUC handling ties
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = scores[order]
    n = len(scores)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    pos_ranks = ranks[labels == 1].sum()
    n_pos = len(pos)
    n_neg = len(neg)
    return float((pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@torch.no_grad()
def evaluate_split(
    model: EvidentialLocalGrounder,
    loader: DataLoader,
    device: torch.device,
    half_size: float = 50.0,
    out_grid: int = 32,
    perturb: str = "none",
) -> Dict[str, float]:
    model.eval()
    gx, gy = compute_grid_world_coords(0.0, 0.0, half_size, out_grid)  # relative to view center

    all_p_pres = []
    all_y_pres = []
    all_regimes = []
    all_lm_prox = []  # trivial landmark-proximity shortcut baseline
    pos_errs_belief = []
    pos_errs_logit = []
    pos_regimes = []
    pos_p_pres = []
    pos_u_peak = []
    pos_v_peak = []
    pos_lm_in_fov = []
    neg_d_mean = []
    neg_v_max = []

    for batch in loader:
        if perturb == "blank_rgb":
            batch = dict(batch)
            batch["pixel_values"] = torch.zeros_like(batch["pixel_values"])
        elif perturb == "zero_lm":
            batch = dict(batch)
            batch["lm_geo_grid"] = torch.zeros_like(batch["lm_geo_grid"])
            batch["lm_geo_summary"] = torch.zeros_like(batch["lm_geo_summary"])
            batch["lm_valid"] = torch.zeros_like(batch["lm_valid"])
        elif perturb == "shuffle_lm":
            # Cyclically roll landmark geometry tensors across batch (preserves marginal stats, breaks true alignment!)
            batch = dict(batch)
            if batch["lm_geo_grid"].shape[0] > 1:
                batch["lm_geo_grid"] = torch.roll(batch["lm_geo_grid"], shifts=1, dims=0)
                batch["lm_geo_summary"] = torch.roll(batch["lm_geo_summary"], shifts=1, dims=0)
                batch["lm_valid"] = torch.roll(batch["lm_valid"], shifts=1, dims=0)

        out = model(batch)
        p_pres = out["p_pres"].cpu().numpy()
        belief = out["belief"].cpu().numpy()  # (B, 32, 32)
        disbelief = out["disbelief"].cpu().numpy()
        unc = out["uncertainty"].cpu().numpy()
        logit_pos = out["logit_pos"].cpu().numpy()

        y_pres = batch["is_present"].numpy()
        gt_xy = batch["target_rel_xy"].numpy()  # (B, 2)
        regimes = batch["regimes"]
        # Trivial shortcut score: max exp(-center_dist/50) over matched landmarks
        lm_s = batch["lm_geo_summary"].numpy()  # (B, L_max, 4), col 0 = in_fov_frac, col 1 = exp(-d/50)
        lm_v = batch["lm_valid"].numpy()  # (B, L_max)
        lm_prox = (lm_s[:, :, 1] * lm_v).max(axis=1)
        lm_in_fov_any = ((lm_s[:, :, 0] * lm_v).max(axis=1) > 0.01)

        for i in range(len(y_pres)):
            all_p_pres.append(float(p_pres[i]))
            all_y_pres.append(int(y_pres[i] > 0.5))
            all_regimes.append(regimes[i])
            all_lm_prox.append(float(lm_prox[i]))

            if y_pres[i] > 0.5:
                rb, cb = np.unravel_index(np.argmax(belief[i]), belief[i].shape)
                pred_xy_b = np.array([gx[rb, cb], gy[rb, cb]], dtype=np.float32)
                err_b = float(np.linalg.norm(pred_xy_b - gt_xy[i]))

                rl, cl = np.unravel_index(np.argmax(logit_pos[i]), logit_pos[i].shape)
                pred_xy_l = np.array([gx[rl, cl], gy[rl, cl]], dtype=np.float32)
                err_l = float(np.linalg.norm(pred_xy_l - gt_xy[i]))

                pos_errs_belief.append(err_b)
                pos_errs_logit.append(err_l)
                pos_regimes.append(regimes[i])
                pos_p_pres.append(float(p_pres[i]))
                pos_u_peak.append(float(unc[i, rb, cb]))
                pos_v_peak.append(float(belief[i, rb, cb]))
                pos_lm_in_fov.append(bool(lm_in_fov_any[i]))
            else:
                neg_d_mean.append(float(disbelief[i].mean()))
                neg_v_max.append(float(belief[i].max()))

    all_p = np.asarray(all_p_pres, dtype=np.float64)
    all_y = np.asarray(all_y_pres, dtype=np.int64)
    all_reg = np.asarray(all_regimes)
    all_lmp = np.asarray(all_lm_prox, dtype=np.float64)

    # Presence metrics (all + specifically vs hard_neg)
    pres_auroc = compute_auroc(all_p, all_y)
    hn_mask = (all_y == 1) | (all_reg == "hard_neg")
    hard_neg_auroc = compute_auroc(all_p[hn_mask], all_y[hn_mask])
    shortcut_hn_auroc = compute_auroc(all_lmp[hn_mask], all_y[hn_mask])

    pred_pos = (all_p >= 0.5).astype(np.int64)
    tp = int(((pred_pos == 1) & (all_y == 1)).sum())
    fp = int(((pred_pos == 1) & (all_y == 0)).sum())
    fn = int(((pred_pos == 0) & (all_y == 1)).sum())
    pres_f1 = 2.0 * tp / max(2 * tp + fp + fn, 1)
    pos_recall = tp / max(int((all_y == 1).sum()), 1)
    hn_only = all_reg == "hard_neg"
    hard_neg_fpr = float((all_p[hn_only] >= 0.5).mean()) if hn_only.any() else float("nan")

    # Localization metrics on positive views
    errs_b = np.asarray(pos_errs_belief, dtype=np.float64)
    errs_l = np.asarray(pos_errs_logit, dtype=np.float64)
    p_reg = np.asarray(pos_regimes)
    p_prob = np.asarray(pos_p_pres, dtype=np.float64)
    u_pk = np.asarray(pos_u_peak, dtype=np.float64)
    v_pk = np.asarray(pos_v_peak, dtype=np.float64)

    loc20 = float((errs_b <= 20.0).mean()) * 100.0
    loc10 = float((errs_b <= 10.0).mean()) * 100.0
    loc20_logit = float((errs_l <= 20.0).mean()) * 100.0
    med_err = float(np.median(errs_b))
    mean_err = float(np.mean(errs_b))
    joint20 = float(((errs_b <= 20.0) & (p_prob >= 0.5)).mean()) * 100.0

    c_mask = p_reg == "pos_center"
    e_mask = p_reg == "pos_edge"
    loc20_center = float((errs_b[c_mask] <= 20.0).mean()) * 100.0 if c_mask.any() else float("nan")
    loc20_edge = float((errs_b[e_mask] <= 20.0).mean()) * 100.0 if e_mask.any() else float("nan")

    lm_in_m = np.asarray(pos_lm_in_fov, dtype=bool)
    loc20_lm_in = float((errs_b[lm_in_m] <= 20.0).mean()) * 100.0 if lm_in_m.any() else float("nan")
    loc20_lm_out = float((errs_b[~lm_in_m] <= 20.0).mean()) * 100.0 if (~lm_in_m).any() else float("nan")

    # Evidential calibration: higher uncertainty U on wrong predictions & edges?
    wrong = (errs_b > 20.0).astype(np.int64)
    u_err_auroc = compute_auroc(u_pk, wrong) if (wrong.sum() > 0 and (1 - wrong).sum() > 0) else float("nan")
    u_correct = float(u_pk[wrong == 0].mean()) if (wrong == 0).any() else float("nan")
    u_wrong = float(u_pk[wrong == 1].mean()) if (wrong == 1).any() else float("nan")
    v_correct = float(v_pk[wrong == 0].mean()) if (wrong == 0).any() else float("nan")
    v_wrong = float(v_pk[wrong == 1].mean()) if (wrong == 1).any() else float("nan")

    return {
        "n_total": int(len(all_y)),
        "n_pos": int((all_y == 1).sum()),
        "n_hard_neg": int(hn_only.sum()),
        "loc20": loc20,
        "loc10": loc10,
        "loc20_logit": loc20_logit,
        "loc20_center": loc20_center,
        "loc20_edge": loc20_edge,
        "loc20_lm_in": loc20_lm_in,
        "loc20_lm_out": loc20_lm_out,
        "n_pos_lm_out": int((~lm_in_m).sum()),
        "med_err_m": med_err,
        "mean_err_m": mean_err,
        "joint20": joint20,
        "pres_auroc": pres_auroc,
        "hard_neg_auroc": hard_neg_auroc,
        "shortcut_hn_auroc": shortcut_hn_auroc,
        "pres_f1": pres_f1,
        "pos_recall": pos_recall,
        "hard_neg_fpr": hard_neg_fpr,
        "u_err_auroc": u_err_auroc,
        "u_correct": u_correct,
        "u_wrong": u_wrong,
        "v_correct": v_correct,
        "v_wrong": v_wrong,
        "neg_d_mean": float(np.mean(neg_d_mean)) if neg_d_mean else float("nan"),
        "neg_v_max": float(np.mean(neg_v_max)) if neg_v_max else float("nan"),
    }


def _extract_nonvisual_features(ds: Module1Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract non-visual features [valid_ratio, lm_valid (4), lm_geo_summary (16)] for shortcut audit."""
    xs, ys, regs = [], [], []
    for i in range(len(ds)):
        s = ds.specs[i]
        vr = ds.store.valid_pixel_ratio(s.scene, s.cx, s.cy, ds.half_size)
        lm_v = np.zeros((ds.max_landmarks,), dtype=np.float32)
        lm_s = np.zeros((ds.max_landmarks, 4), dtype=np.float32)
        for l_idx, lm in enumerate(s.landmarks[: ds.max_landmarks]):
            _, g_sum = compute_landmark_geo_features(
                lm.contour, s.cx, s.cy, half_size=ds.half_size, grid_size=4
            )
            lm_v[l_idx] = 1.0
            lm_s[l_idx] = g_sum
        feat = np.concatenate([[vr], lm_v, lm_s.reshape(-1)], axis=0)
        xs.append(feat)
        ys.append(int(s.is_present))
        regs.append(s.regime)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64), np.asarray(regs)


def compute_nonvisual_shortcut_baselines(
    train_ds: Module1Dataset,
    val_ds: Module1Dataset,
) -> Dict[str, float]:
    """Fit L2-regularized Logistic Regression on non-visual (valid_ratio + landmark geometry) features on train_seen."""
    x_tr, y_tr, _ = _extract_nonvisual_features(train_ds)
    x_va, y_va, reg_va = _extract_nonvisual_features(val_ds)

    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True) + 1e-6
    x_tr_n = torch.from_numpy((x_tr - mu) / sd)
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32))
    x_va_n = torch.from_numpy((x_va - mu) / sd)

    w = torch.zeros(x_tr_n.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=50)

    def closure():
        opt.zero_grad()
        logits = x_tr_n @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y_tr_t) + 0.01 * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        probs = torch.sigmoid(x_va_n @ w + b).numpy()

    hn_mask = (y_va == 1) | (reg_va == "hard_neg")
    vr_va = x_va[:, 0]
    return {
        "valid_ratio_hn_auroc": compute_auroc(vr_va[hn_mask], y_va[hn_mask]),
        "lr_nonvisual_pres_auroc": compute_auroc(probs, y_va),
        "lr_nonvisual_hn_auroc": compute_auroc(probs[hn_mask], y_va[hn_mask]),
    }


def save_trainable_checkpoint(model: EvidentialLocalGrounder, path: Path, meta: dict) -> None:
    state = {k: v.detach().cpu() for k, v in model.state_dict().items() if any(
        tag in k for tag in ("lora_", "landmark_fusion", "query_tokens", "head.")
    )}
    torch.save({"state_dict": state, "meta": meta}, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--model_path", type=str, default=os.environ.get("QWEN_MODEL_PATH", "Qwen/Qwen3-VL-4B-Instruct"))
    parser.add_argument("--use_landmark_prior", type=int, default=1)
    parser.add_argument("--lm_dropout", type=float, default=0.25)
    parser.add_argument("--eval_mid", type=int, default=1)
    parser.add_argument("--train_samples", type=int, default=10000)
    parser.add_argument("--val_samples", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--lr_lora", type=float, default=2e-4)
    parser.add_argument("--lr_head", type=float, default=5e-4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--num_hypotheses", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_root", type=str, default="./runs/m1")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")
    use_lm = bool(args.use_landmark_prior)

    out_dir = Path(args.out_root) / args.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{args.exp_name}] use_landmark_prior={use_lm} train={args.train_samples} val={args.val_samples} epochs={args.epochs}", flush=True)

    # 1. Data (train strictly from train_seen; deterministic val_seen & val_unseen)
    t_data = time.time()
    store = SceneAssetStore()
    train_specs = sample_viewpoints_from_split(store, "train_seen", max_samples=args.train_samples, seed=args.seed)
    val_seen_specs = sample_viewpoints_from_split(store, "val_seen", max_samples=args.val_samples, seed=1001)
    val_unseen_specs = sample_viewpoints_from_split(store, "val_unseen", max_samples=args.val_samples, seed=2002)

    train_ds = Module1Dataset(store, train_specs)
    val_seen_ds = Module1Dataset(store, val_seen_specs)
    val_unseen_ds = Module1Dataset(store, val_unseen_specs)
    nv_seen = compute_nonvisual_shortcut_baselines(train_ds, val_seen_ds)
    nv_unseen = compute_nonvisual_shortcut_baselines(train_ds, val_unseen_ds)
    print(
        f"Data ready in {time.time() - t_data:.1f}s | train={len(train_ds)} val_seen={len(val_seen_ds)} val_unseen={len(val_unseen_ds)}\n"
        f"  [Non-Visual Shortcut Audit] val_seen:   valid_ratio_HN={nv_seen['valid_ratio_hn_auroc']:.3f} LR_Pres={nv_seen['lr_nonvisual_pres_auroc']:.3f} LR_HN={nv_seen['lr_nonvisual_hn_auroc']:.3f}\n"
        f"  [Non-Visual Shortcut Audit] val_unseen: valid_ratio_HN={nv_unseen['valid_ratio_hn_auroc']:.3f} LR_Pres={nv_unseen['lr_nonvisual_pres_auroc']:.3f} LR_HN={nv_unseen['lr_nonvisual_hn_auroc']:.3f}",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(args.model_path)
    train_collator = Module1Collator(
        processor,
        num_hypotheses=args.num_hypotheses,
        max_landmarks=4,
        use_landmark_prior=use_lm,
        lm_dropout=(args.lm_dropout if use_lm else 0.0),
    )
    val_collator = Module1Collator(
        processor,
        num_hypotheses=args.num_hypotheses,
        max_landmarks=4,
        use_landmark_prior=use_lm,
        lm_dropout=0.0,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=train_collator,
        drop_last=True,
    )
    val_seen_loader = DataLoader(
        val_seen_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=val_collator,
    )
    val_unseen_loader = DataLoader(
        val_unseen_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=val_collator,
    )

    # 2. Model & Optimizer (separate LR for LoRA vs newly initialized fusion/head)
    model = EvidentialLocalGrounder(
        model_path=args.model_path,
        num_hypotheses=args.num_hypotheses,
        max_landmarks=4,
        use_landmark_prior=use_lm,
        lora_r=args.lora_r,
        lora_alpha=args.lora_r * 2,
    ).to(device)
    param_info = model.trainable_parameter_summary()
    print("Params:", {k: f"{v/1e6:.2f}M" for k, v in param_info.items()}, flush=True)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    new_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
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
    criterion = EvidentialGroundingLoss(
        w_pres=1.0,
        w_loc=1.0,
        w_edl=2.0,
        kl_max_weight=0.20,
        kl_warmup_steps=max(50, total_opt_steps // 3),
    )

    # 3. Training Loop
    t_start = time.time()
    global_opt_step = 0
    mid_step = (total_opt_steps // 2) if (args.eval_mid and total_opt_steps >= 600) else -1
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = {"loss": 0.0, "l_pres": 0.0, "l_loc": 0.0, "l_edl_pos": 0.0, "l_edl_neg": 0.0}
        count_since_log = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            out = model(batch)
            loss, m = criterion(out, batch, global_step=global_opt_step)
            (loss / args.grad_accum).backward()

            for k in running:
                running[k] += m[k]
            count_since_log += 1

            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(lora_params + new_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

                if global_opt_step % args.log_every == 0 or global_opt_step == total_opt_steps:
                    elapsed = time.time() - t_start
                    avg = {k: running[k] / max(1, count_since_log) for k in running}
                    lr_cur = scheduler.get_last_lr()[0]
                    vram = torch.cuda.max_memory_allocated() / 1024**3
                    print(
                        f"Ep {epoch} | step {global_opt_step:4d}/{total_opt_steps} | "
                        f"loss={avg['loss']:.3f} (pres={avg['l_pres']:.3f}, loc={avg['l_loc']:.3f}, "
                        f"edl+={avg['l_edl_pos']:.3f}, edl-={avg['l_edl_neg']:.3f}) | "
                        f"lr={lr_cur:.2e} | vram={vram:.1f}G | {elapsed/60:.1f}m",
                        flush=True,
                    )
                    history.append({"step": global_opt_step, **avg})
                    running = {k: 0.0 for k in running}
                    count_since_log = 0

                if global_opt_step == mid_step:
                    t_mid = time.time()
                    m_mid_seen = evaluate_split(model, val_seen_loader, device)
                    m_mid_unseen = evaluate_split(model, val_unseen_loader, device)
                    print(
                        f"[MID-EVAL step {global_opt_step}/{total_opt_steps} in {time.time()-t_mid:.1f}s]\n"
                        f"  val_seen  : Loc@20m={m_mid_seen['loc20']:.2f}% (lm_in={m_mid_seen['loc20_lm_in']:.1f}% lm_out={m_mid_seen['loc20_lm_out']:.1f}%) "
                        f"Joint@20m={m_mid_seen['joint20']:.2f}% PresAUC={m_mid_seen['pres_auroc']:.4f} HN_AUC={m_mid_seen['hard_neg_auroc']:.4f} "
                        f"U_err_AUC={m_mid_seen['u_err_auroc']:.3f} V_ok={m_mid_seen['v_correct']:.3f} NegVmax={m_mid_seen['neg_v_max']:.3f}\n"
                        f"  val_unseen: Loc@20m={m_mid_unseen['loc20']:.2f}% (lm_in={m_mid_unseen['loc20_lm_in']:.1f}% lm_out={m_mid_unseen['loc20_lm_out']:.1f}%) "
                        f"Joint@20m={m_mid_unseen['joint20']:.2f}% PresAUC={m_mid_unseen['pres_auroc']:.4f} HN_AUC={m_mid_unseen['hard_neg_auroc']:.4f} "
                        f"U_err_AUC={m_mid_unseen['u_err_auroc']:.3f} V_ok={m_mid_unseen['v_correct']:.3f} NegVmax={m_mid_unseen['neg_v_max']:.3f}",
                        flush=True,
                    )
                    save_trainable_checkpoint(model, out_dir / "ckpt_mid.pt", meta=vars(args))
                    with open(out_dir / "metrics_mid.json", "w", encoding="utf-8") as f:
                        json.dump({"step": global_opt_step, "val_seen": m_mid_seen, "val_unseen": m_mid_unseen}, f, indent=2)
                    model.train()

        # Evaluate on val_seen & val_unseen after each epoch
        t_ev = time.time()
        m_seen = evaluate_split(model, val_seen_loader, device)
        m_unseen = evaluate_split(model, val_unseen_loader, device)

        # Anti-shortcut perturbation diagnostics on val_unseen (proves genuine RGB + Landmark capability)
        diag_blank_rgb = evaluate_split(model, val_unseen_loader, device, perturb="blank_rgb")
        diag_shuffle_lm = evaluate_split(model, val_unseen_loader, device, perturb="shuffle_lm") if use_lm else None

        print(
            f"[EVAL Ep {epoch} in {time.time()-t_ev:.1f}s]\n"
            f"  val_seen  : Loc@20m={m_seen['loc20']:.2f}% (logit={m_seen['loc20_logit']:.2f}%, ctr={m_seen['loc20_center']:.1f}% edge={m_seen['loc20_edge']:.1f}%, lm_in={m_seen['loc20_lm_in']:.1f}% lm_out={m_seen['loc20_lm_out']:.1f}%) "
            f"Loc@10m={m_seen['loc10']:.2f}% MedErr={m_seen['med_err_m']:.1f}m Joint@20m={m_seen['joint20']:.2f}% | "
            f"PresAUROC={m_seen['pres_auroc']:.4f} HN_AUROC={m_seen['hard_neg_auroc']:.4f} (shortcut={m_seen['shortcut_hn_auroc']:.3f}) HN_FPR={m_seen['hard_neg_fpr']*100:.1f}% | "
            f"U_err_AUC={m_seen['u_err_auroc']:.3f} (U_ok={m_seen['u_correct']:.3f} vs U_err={m_seen['u_wrong']:.3f}; V_ok={m_seen['v_correct']:.3f} vs V_err={m_seen['v_wrong']:.3f}) NegD={m_seen['neg_d_mean']:.3f} NegVmax={m_seen['neg_v_max']:.3f}\n"
            f"  val_unseen: Loc@20m={m_unseen['loc20']:.2f}% (logit={m_unseen['loc20_logit']:.2f}%, ctr={m_unseen['loc20_center']:.1f}% edge={m_unseen['loc20_edge']:.1f}%, lm_in={m_unseen['loc20_lm_in']:.1f}% lm_out={m_unseen['loc20_lm_out']:.1f}%) "
            f"Loc@10m={m_unseen['loc10']:.2f}% MedErr={m_unseen['med_err_m']:.1f}m Joint@20m={m_unseen['joint20']:.2f}% | "
            f"PresAUROC={m_unseen['pres_auroc']:.4f} HN_AUROC={m_unseen['hard_neg_auroc']:.4f} (shortcut={m_unseen['shortcut_hn_auroc']:.3f}) HN_FPR={m_unseen['hard_neg_fpr']*100:.1f}% | "
            f"U_err_AUC={m_unseen['u_err_auroc']:.3f} (U_ok={m_unseen['u_correct']:.3f} vs U_err={m_unseen['u_wrong']:.3f}; V_ok={m_unseen['v_correct']:.3f} vs V_err={m_unseen['v_wrong']:.3f}) NegD={m_unseen['neg_d_mean']:.3f} NegVmax={m_unseen['neg_v_max']:.3f}\n"
            f"  [Diagnostics val_unseen] Blank-RGB: Loc@20m={diag_blank_rgb['loc20']:.2f}% HN_AUROC={diag_blank_rgb['hard_neg_auroc']:.4f}"
            + (
                f" | Shuffled-LM: Loc@20m={diag_shuffle_lm['loc20']:.2f}% HN_AUROC={diag_shuffle_lm['hard_neg_auroc']:.4f}"
                if diag_shuffle_lm is not None
                else ""
            ),
            flush=True,
        )

        results = {
            "args": vars(args),
            "params": param_info,
            "epoch": epoch,
            "train_time_min": (time.time() - t_start) / 60.0,
            "nonvisual_shortcut_seen": nv_seen,
            "nonvisual_shortcut_unseen": nv_unseen,
            "val_seen": m_seen,
            "val_unseen": m_unseen,
            "diag_blank_rgb_unseen": diag_blank_rgb,
            "diag_shuffle_lm_unseen": diag_shuffle_lm,
            "history": history,
        }
        with open(out_dir / f"metrics_ep{epoch}.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        save_trainable_checkpoint(model, out_dir / f"ckpt_ep{epoch}.pt", meta=results["args"])


if __name__ == "__main__":
    main()
