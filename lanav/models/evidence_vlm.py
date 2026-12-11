"""
Module 1: Landmark-Anchored Evidential Local Grounding on Qwen3-VL-4B.

Architecture:
1. Frozen Qwen3-VL ViT encodes 512x512 local RGB -> 16x16 (256) bidirectional visual tokens
   (keeping Qwen3-VL's native ViT DeepStack multi-scale features intact).
2. Slot-Bound Landmark Geometry Alignment (pre-LLM, zero-init residual):
   - Spatial side: continuous 6D polygon geometry on 16x16 grid modulated by orthogonal
     learned landmark slot embeddings [L1..L4], added via zero-init MLP to `image_embeds`.
   - Semantic side: explicit `[slot_l] <landmark_name> [geo_summary_l]` anchors placed
     immediately after the image tokens before the full instruction.
3. Native causal Qwen3-VL-4B LLM (with LoRA) in a single prefill pass:
   [256 landmark-enhanced visual tokens] -> [Landmark anchors] -> [Full instruction]
   -> [K learnable hypothesis queries <H_1..H_K> + 1 <NO_TGT> presence query]
4. Thin Decoupled Evidential Readout Head (inspired by ReLA + SAM 3 decoupling + EDL):
   - Uses bidirectional 2D visual grid (upsampled 16x16 -> 32x32) + K competing queries
   - Outputs coupled non-negative positive/negative evidence fields (alpha_t, beta_t)
     and global presence probability p_pres.
"""

from __future__ import annotations
import os
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration, Qwen3VLModel


def build_2d_sincos_pos_embed(h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return (1, h*w, dim) 2D sinusoidal positional embedding."""
    assert dim % 4 == 0
    quarter = dim // 4
    omega = torch.arange(quarter, device=device, dtype=torch.float32) / quarter
    omega = 1.0 / (10000.0**omega)

    grid_y = torch.arange(h, device=device, dtype=torch.float32)
    grid_x = torch.arange(w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
    out_y = yy.reshape(-1, 1) * omega.unsqueeze(0)
    out_x = xx.reshape(-1, 1) * omega.unsqueeze(0)
    pe = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1)
    return pe.unsqueeze(0).to(dtype=dtype)


class Module1Collator:
    """
    Constructs Qwen3-VL batched inputs with exact token index tracking for:
      - 256 visual pad tokens (fixed prefix positions across batch),
      - per-sample landmark slot & geo-summary placeholder positions,
      - per-sample trailing K hypothesis + 1 presence query positions.
    """

    def __init__(
        self,
        processor: AutoProcessor,
        num_hypotheses: int = 8,
        max_landmarks: int = 4,
        use_landmark_prior: bool = True,
        max_text_tokens: int = 160,
        lm_dropout: float = 0.0,
    ):
        self.processor = processor
        self.tok = processor.tokenizer
        self.num_hypotheses = num_hypotheses
        self.max_landmarks = max_landmarks
        self.use_landmark_prior = use_landmark_prior
        self.max_text_tokens = max_text_tokens
        self.lm_dropout = float(lm_dropout)

        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.image_pad_id = self.tok.convert_tokens_to_ids("<|image_pad|>")

        # Fixed prefix: `<|im_start|>user\n<|vision_start|>` + 256 * `<|image_pad|>` + `<|vision_end|>`
        self.prefix_head = self.tok.encode("<|im_start|>user\n<|vision_start|>", add_special_tokens=False)
        self.vis_start = len(self.prefix_head)
        self.prefix_tail = self.tok.encode("<|vision_end|>", add_special_tokens=False)
        self.lm_hdr_ids = self.tok.encode("Landmarks:", add_special_tokens=False)
        self.semi_ids = self.tok.encode(";", add_special_tokens=False)
        self.nl_ids = self.tok.encode("\n", add_special_tokens=False)
        self.inst_prefix_ids = self.tok.encode(
            "Locate the target described in this top-down view: ", add_special_tokens=False
        )
        self.asst_suffix_ids = self.tok.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)

    def __call__(self, batch: List[dict]) -> dict:
        images = [b["image"] for b in batch]
        # Process images through Qwen3-VL image processor -> pixel_values & image_grid_thw
        img_out = self.processor.image_processor(images=images, return_tensors="pt")
        pixel_values = img_out["pixel_values"]
        image_grid_thw = img_out["image_grid_thw"]

        # Verify every image gives exact 16x16 = 256 merged tokens
        n_vis = int((image_grid_thw[0, 1] * image_grid_thw[0, 2]).item() // 4)
        assert n_vis == 256, f"Expected 256 visual tokens for 512x512, got {n_vis} ({image_grid_thw[0].tolist()})"

        seqs: List[List[int]] = []
        slot_positions: List[List[Tuple[int, int]]] = []  # per sample: list of (seq_pos, lm_idx)
        geo_positions: List[List[Tuple[int, int]]] = []  # per sample: list of (seq_pos, lm_idx)
        query_starts: List[int] = []
        drop_flags: List[bool] = [
            (self.use_landmark_prior and self.lm_dropout > 0.0 and random.random() < self.lm_dropout)
            for _ in batch
        ]

        for b_i, b in enumerate(batch):
            seq = list(self.prefix_head) + [self.image_pad_id] * n_vis + list(self.prefix_tail)
            s_pos: List[Tuple[int, int]] = []
            g_pos: List[Tuple[int, int]] = []

            if self.use_landmark_prior and (not drop_flags[b_i]) and len(b["lm_names"]) > 0:
                seq.extend(self.lm_hdr_ids)
                for l_idx, nm in enumerate(b["lm_names"][: self.max_landmarks]):
                    s_pos.append((len(seq), l_idx))
                    seq.append(self.pad_id)  # replaced by slot_to_llm(slot_embed[l_idx])
                    seq.extend(self.tok.encode(f" {nm}", add_special_tokens=False))
                    g_pos.append((len(seq), l_idx))
                    seq.append(self.pad_id)  # replaced by geo_summary_proj(lm_geo_summary[b, l_idx])
                    seq.extend(self.semi_ids)
                seq.extend(self.nl_ids)

            inst_ids = self.tok.encode(b["description"], add_special_tokens=False)[: self.max_text_tokens]
            seq.extend(self.inst_prefix_ids)
            seq.extend(inst_ids)
            seq.extend(self.asst_suffix_ids)

            q_start = len(seq)
            seq.extend([self.pad_id] * (self.num_hypotheses + 1))  # K hypotheses + 1 presence query

            seqs.append(seq)
            slot_positions.append(s_pos)
            geo_positions.append(g_pos)
            query_starts.append(q_start)

        max_len = max(len(s) for s in seqs)
        B = len(batch)
        input_ids = torch.full((B, max_len), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B, max_len), dtype=torch.long)
        for i, s in enumerate(seqs):
            L = len(s)
            input_ids[i, :L] = torch.tensor(s, dtype=torch.long)
            attention_mask[i, :L] = 1

        lm_geo_grid = torch.stack([b["lm_geo_grid"] for b in batch], dim=0)
        lm_geo_summary = torch.stack([b["lm_geo_summary"] for b in batch], dim=0)
        lm_valid = torch.stack([b["lm_valid"] for b in batch], dim=0)
        for i, dropped in enumerate(drop_flags):
            if dropped:
                lm_geo_grid[i].zero_()
                lm_geo_summary[i].zero_()
                lm_valid[i].zero_()

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "vis_start": self.vis_start,
            "slot_positions": slot_positions,
            "geo_positions": geo_positions,
            "query_starts": torch.tensor(query_starts, dtype=torch.long),
            "lm_geo_grid": lm_geo_grid,  # (B, L_max, 256, 6)
            "lm_geo_summary": lm_geo_summary,  # (B, L_max, 4)
            "lm_valid": lm_valid,  # (B, L_max)
            "target_mask": torch.stack([b["target_mask"] for b in batch], dim=0),  # (B, 32, 32)
            "target_dist": torch.stack([b["target_dist"] for b in batch], dim=0),  # (B, 32, 32)
            "is_present": torch.stack([b["is_present"] for b in batch], dim=0),  # (B,)
            "valid_ratio": torch.stack([b["valid_ratio"] for b in batch], dim=0),  # (B,)
            "target_rel_xy": torch.stack([b["target_rel_xy"] for b in batch], dim=0),  # (B, 2)
            "regimes": [b["regime"] for b in batch],
            "scenes": [b["scene"] for b in batch],
            "episode_idxs": [b["episode_idx"] for b in batch],
        }


class SlotBoundLandmarkFusion(nn.Module):
    """
    Slot-Bound Landmark Geometry Alignment:
      - Learns L_max orthogonal slot vectors shared between the 2D visual grid and the
        text-side landmark anchor tokens.
      - Zero-initialized output residual projection on visual tokens (SpatialStack trick)
        so step 0 preserves Qwen3-VL's exact pretrained visual representation.
    """

    def __init__(self, llm_dim: int = 2560, hidden_dim: int = 256, max_landmarks: int = 4):
        super().__init__()
        self.max_landmarks = max_landmarks
        self.hidden_dim = hidden_dim
        self.llm_dim = llm_dim

        # Orthogonal initialization for landmark slot embeddings
        slot_init = torch.empty(max_landmarks, hidden_dim)
        nn.init.orthogonal_(slot_init)
        self.slot_embed = nn.Parameter(slot_init * 0.25)

        # Spatial side: 6D continuous polygon geometry -> hidden_dim
        self.geo_mlp = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.slot_mod = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, llm_dim),
        )
        # Zero-initialize final residual linear layer (no-op at step 0)
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)

        # Anchor-token side (scaled cleanly to match Qwen3 embed_tokens std ~0.02)
        self.slot_to_llm = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, llm_dim),
        )
        self.geo_summary_proj = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, llm_dim),
        )
        nn.init.normal_(self.slot_to_llm[-1].weight, std=0.02)
        nn.init.zeros_(self.slot_to_llm[-1].bias)
        nn.init.normal_(self.geo_summary_proj[-1].weight, std=0.02)
        nn.init.zeros_(self.geo_summary_proj[-1].bias)

    def forward_visual(
        self,
        lm_geo_grid: torch.Tensor,  # (B, L_max, 256, 6)
        lm_valid: torch.Tensor,  # (B, L_max)
    ) -> torch.Tensor:
        g = self.geo_mlp(lm_geo_grid)  # (B, L_max, 256, H)
        s = self.slot_mod(self.slot_embed)[None, :, None, :]  # (1, L_max, 1, H)
        w = lm_valid[:, :, None, None]  # (B, L_max, 1, 1)
        fused = (g * s * w).sum(dim=1)  # (B, 256, H)
        denom = lm_valid.sum(dim=1, keepdim=True).clamp(min=1.0).sqrt().unsqueeze(-1)
        delta_vis = self.out_proj(fused / denom)  # (B, 256, llm_dim)
        # Zero out strictly when no landmarks are present
        has_any = (lm_valid.sum(dim=1) > 0.5).to(delta_vis.dtype)[:, None, None]
        return delta_vis * has_any

    def get_slot_llm_embeds(self) -> torch.Tensor:
        return self.slot_to_llm(self.slot_embed)  # (L_max, llm_dim)

    def forward_geo_summary(self, lm_geo_summary: torch.Tensor) -> torch.Tensor:
        return self.geo_summary_proj(lm_geo_summary)  # (B, L_max, llm_dim)


class ReLADecoderBlock(nn.Module):
    """Lightweight ReLA-style query competition (self-attn) + visual-landmark cross-attn + FFN."""

    def __init__(self, d_model: int = 256, nhead: int = 8, dropout: float = 0.05):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor, kv_pos: torch.Tensor) -> torch.Tensor:
        q_n = self.norm1(q)
        q = q + self.self_attn(q_n, q_n, q_n, need_weights=False)[0]
        q_n = self.norm2(q)
        q = q + self.cross_attn(q_n, kv + kv_pos, kv, need_weights=False)[0]
        q = q + self.ffn(self.norm3(q))
        return q


class EvidentialGroundingHead(nn.Module):
    """
    Thin Two-Way Decoupled Evidential Readout Head (v2):
      1. Bidirectional 2D visual+landmark grid attends to LLM Layer-35 contextualized
         text/landmark/query tokens (Two-Way Grounding: every spatial cell reads the full
         instruction & landmark anchors directly!).
      2. K reasoned hypothesis queries compete via 2 ReLA-style decoder blocks.
      3. Mean-Precision Evidential Parameterization (fixes belief-vs-logit_pos peak warp!):
         - Spatial localization probability: p_tilde = sigmoid(logit_pos)
         - Spatial evidential strength (precision): e_tot = softplus(strength_logit)
         - Coupled outputs:
             alpha = p_pres * e_tot * p_tilde
             beta  = e_tot * (1 - p_tilde) + (1 - p_pres) * gamma_empty
    """

    def __init__(
        self,
        llm_dim: int = 2560,
        d_model: int = 256,
        num_hypotheses: int = 8,
        patch_grid: int = 16,
        out_grid: int = 32,
        kappa: float = 2.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_hypotheses = num_hypotheses
        self.patch_grid = patch_grid
        self.out_grid = out_grid
        self.kappa = kappa

        self.vit_proj = nn.Sequential(nn.LayerNorm(llm_dim), nn.Linear(llm_dim, d_model))
        self.llm_vis_proj = nn.Sequential(nn.LayerNorm(llm_dim), nn.Linear(llm_dim, d_model))
        self.llm_vis_gate = nn.Parameter(torch.tensor(0.1))

        # Two-way cross-attention: spatial grid reads LLM Layer-35 text + landmark + query context
        self.ctx_proj = nn.Sequential(nn.LayerNorm(llm_dim), nn.Linear(llm_dim, d_model))
        self.v2t_norm_q = nn.LayerNorm(d_model)
        self.v2t_norm_kv = nn.LayerNorm(d_model)
        self.v2t_attn = nn.MultiheadAttention(d_model, num_heads=8, dropout=0.05, batch_first=True)
        self.v2t_ffn_norm = nn.LayerNorm(d_model)
        self.v2t_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(d_model * 4, d_model),
        )

        self.q_proj = nn.Sequential(nn.LayerNorm(llm_dim), nn.Linear(llm_dim, d_model))
        self.nt_proj = nn.Sequential(nn.LayerNorm(llm_dim), nn.Linear(llm_dim, d_model))

        self.dec_layers = nn.ModuleList([ReLADecoderBlock(d_model=d_model, nhead=8) for _ in range(2)])
        self.q_out_norm = nn.LayerNorm(d_model)

        # 16x16 -> 32x32 smooth spatial upsampler
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(d_model, d_model, kernel_size=2, stride=2),
            nn.GroupNorm(16, d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
            nn.GroupNorm(16, d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
            nn.GroupNorm(16, d_model),
            nn.GELU(),
        )

        # Hypothesis-to-space localization head
        self.mask_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.pos_vote = nn.Linear(d_model, 1)
        self.pos_bg_conv = nn.Conv2d(d_model, 1, kernel_size=1)
        nn.init.constant_(self.pos_bg_conv.bias, -2.0)

        # Global presence head (receives query + spatial logit summary)
        self.pres_head = nn.Sequential(
            nn.Linear(d_model * 2 + 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

        # View-level epistemic precision (evidence strength) head:
        # Scalar e_view per view guarantees exact argmax(belief) == argmax(logit_pos) AND belief < p_pres!
        self.prec_head = nn.Sequential(
            nn.Linear(d_model * 2 + 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        nn.init.constant_(self.prec_head[-1].bias, 1.0)

    def forward(
        self,
        v_bidir: torch.Tensor,  # (B, 256, llm_dim) bidirectional ViT + landmark delta
        v_llm: torch.Tensor,  # (B, 256, llm_dim) LLM final visual hidden states
        ctx_hidden: torch.Tensor,  # (B, L_ctx, llm_dim) LLM post-vision text + landmark + query hidden states
        ctx_pad_mask: torch.Tensor,  # (B, L_ctx) bool True where PADDED
        q_hyp: torch.Tensor,  # (B, K, llm_dim)
        q_nt: torch.Tensor,  # (B, llm_dim)
    ) -> Dict[str, torch.Tensor]:
        B = v_bidir.shape[0]
        v_bidir = v_bidir.float()
        v_llm = v_llm.float()
        ctx_hidden = ctx_hidden.float()
        q_hyp = q_hyp.float()
        q_nt = q_nt.float()

        v_feat = self.vit_proj(v_bidir) + torch.tanh(self.llm_vis_gate) * self.llm_vis_proj(v_llm)  # (B, 256, D)
        pos_16 = build_2d_sincos_pos_embed(self.patch_grid, self.patch_grid, self.d_model, v_feat.device, v_feat.dtype)

        # Two-way grounding: every spatial cell attends to LLM Layer-35 instruction + landmark + query tokens
        ctx_feat = self.ctx_proj(ctx_hidden)
        v_q = self.v2t_norm_q(v_feat + pos_16)
        ctx_kv = self.v2t_norm_kv(ctx_feat)
        v_feat = v_feat + self.v2t_attn(v_q, ctx_kv, ctx_kv, key_padding_mask=ctx_pad_mask, need_weights=False)[0]
        v_feat = v_feat + self.v2t_ffn(self.v2t_ffn_norm(v_feat))

        q = self.q_proj(q_hyp)  # (B, K, D)
        for layer in self.dec_layers:
            q = layer(q, v_feat, pos_16)
        q = self.q_out_norm(q)

        # Upsample 16x16 -> 32x32
        v_map = (v_feat + pos_16).transpose(1, 2).reshape(B, self.d_model, self.patch_grid, self.patch_grid)
        u_map = self.upsample(v_map)  # (B, D, 32, 32)

        # Dot-product affinity maps for K hypotheses
        mask_emb = self.mask_mlp(q)  # (B, K, D)
        S = torch.einsum("bkc,bchw->bkhw", mask_emb, u_map) / math.sqrt(self.d_model)  # (B, K, 32, 32)

        w_pos = self.pos_vote(q).unsqueeze(-1)  # (B, K, 1, 1)
        logit_pos = (S * w_pos).sum(dim=1) + self.pos_bg_conv(u_map).squeeze(1)  # (B, 32, 32)

        # Spatial summary statistics (peak, mean, std, normalized softmax entropy)
        flat_pos = logit_pos.flatten(1)  # (B, 1024)
        pos_max = flat_pos.amax(dim=-1, keepdim=True)
        pos_mean = flat_pos.mean(dim=-1, keepdim=True)
        pos_std = flat_pos.std(dim=-1, keepdim=True)
        prob_sm = F.softmax(flat_pos, dim=-1)
        log_sm = F.log_softmax(flat_pos, dim=-1)
        pos_ent = (-(prob_sm * log_sm).sum(dim=-1, keepdim=True)) / math.log(flat_pos.shape[-1])

        nt_feat = self.nt_proj(q_nt)  # (B, D)
        q_pool = q.mean(dim=1)  # (B, D)
        global_feat = torch.cat([nt_feat, q_pool, pos_max, pos_mean, pos_std, pos_ent], dim=-1)

        pres_logit = self.pres_head(global_feat).squeeze(-1)  # (B,)
        p_pres = torch.sigmoid(pres_logit)
        e_view = F.softplus(self.prec_head(global_feat).squeeze(-1)).clamp(min=0.1, max=20.0)  # (B,)

        # Exact factorized Beta evidence:
        #   p_joint(x) = p_pres * sigmoid(logit_pos(x))
        #   alpha(x)   = e_view * p_joint(x),   beta(x) = e_view * (1 - p_joint(x))
        # Guarantees: (1) argmax(belief) == argmax(logit_pos) identically; (2) belief(x) < p_pres always!
        p_tilde = torch.sigmoid(logit_pos)
        p_joint = p_pres[:, None, None] * p_tilde
        alpha = e_view[:, None, None] * p_joint
        beta = e_view[:, None, None] * (1.0 - p_joint)

        S_total = alpha + beta + self.kappa
        belief = alpha / S_total
        disbelief = beta / S_total
        uncertainty = self.kappa / S_total
        expected_prob = (alpha + 1.0) / S_total

        return {
            "logit_pos": logit_pos,
            "pres_logit": pres_logit,
            "p_pres": p_pres,
            "e_view": e_view,
            "alpha": alpha,
            "beta": beta,
            "belief": belief,
            "disbelief": disbelief,
            "uncertainty": uncertainty,
            "expected_prob": expected_prob,
        }


class EvidentialLocalGrounder(nn.Module):
    """Complete Module 1 model wrapping Qwen3-VL-4B (frozen ViT + LoRA LLM)."""

    def __init__(
        self,
        model_path: str = os.environ.get("QWEN_MODEL_PATH", "Qwen/Qwen3-VL-4B-Instruct"),
        num_hypotheses: int = 8,
        max_landmarks: int = 4,
        use_landmark_prior: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        gradient_checkpointing: bool = True,
    ):
        super().__init__()
        self.num_hypotheses = num_hypotheses
        self.max_landmarks = max_landmarks
        self.use_landmark_prior = use_landmark_prior

        full_model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        self.backbone = full_model.model
        del full_model
        llm_dim = int(self.backbone.config.text_config.hidden_size)
        self.llm_dim = llm_dim

        # 1. Freeze ViT & token embeddings completely
        for p in self.backbone.visual.parameters():
            p.requires_grad = False
        self.backbone.visual.eval()
        for p in self.backbone.language_model.embed_tokens.parameters():
            p.requires_grad = False

        # Bit-exact fast linear replacement for Qwen3-VL ViT Conv3d patch_embed
        # (avoids 18.6s cuDNN Conv3d slowdown on PyTorch 2.9+cu128 RTX 3090 -> 0.2ms, mathematically identical!)
        pe = self.backbone.visual.patch_embed
        def _fast_patch_embed_forward(hidden_states: torch.Tensor) -> torch.Tensor:
            w = pe.proj.weight.reshape(pe.embed_dim, -1)
            return F.linear(hidden_states.to(dtype=w.dtype), w, pe.proj.bias)
        pe.forward = _fast_patch_embed_forward

        # Enable gradient checkpointing on base LLM BEFORE wrapping with PEFT LoRA
        if gradient_checkpointing:
            self.backbone.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        # 2. Apply LoRA to LLM attention + MLP linear layers
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        self.backbone.language_model = get_peft_model(self.backbone.language_model, lora_cfg)

        # 3. Pre-LLM Slot-Bound Landmark Fusion
        self.landmark_fusion = SlotBoundLandmarkFusion(
            llm_dim=llm_dim, hidden_dim=256, max_landmarks=max_landmarks
        )

        # 4. Learnable trailing query tokens: K hypotheses + 1 presence query (std=0.02 matching Qwen embed scale)
        self.query_tokens = nn.Parameter(torch.randn(num_hypotheses + 1, llm_dim) * 0.02)

        # 5. Thin Decoupled Evidential Readout Head
        self.head = EvidentialGroundingHead(
            llm_dim=llm_dim,
            d_model=256,
            num_hypotheses=num_hypotheses,
            patch_grid=16,
            out_grid=32,
            kappa=2.0,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        # Always keep frozen ViT in eval mode
        self.backbone.visual.eval()
        return self

    def trainable_parameter_summary(self) -> Dict[str, int]:
        lora_p = sum(p.numel() for n, p in self.named_parameters() if p.requires_grad and "lora_" in n)
        lm_p = sum(p.numel() for n, p in self.landmark_fusion.named_parameters() if p.requires_grad)
        head_p = sum(p.numel() for n, p in self.head.named_parameters() if p.requires_grad) + self.query_tokens.numel()
        total_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total_all = sum(p.numel() for p in self.parameters())
        return {
            "lora": lora_p,
            "landmark_fusion": lm_p,
            "head_and_queries": head_p,
            "total_trainable": total_train,
            "total_all": total_all,
        }

    def forward(self, batch: dict) -> Dict[str, torch.Tensor]:
        device = next(self.head.parameters()).device
        llm_dtype = torch.bfloat16

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pixel_values = batch["pixel_values"].to(device, dtype=llm_dtype)
        image_grid_thw = batch["image_grid_thw"].to(device)
        lm_geo_grid = batch["lm_geo_grid"].to(device, dtype=torch.float32)
        lm_geo_summary = batch["lm_geo_summary"].to(device, dtype=torch.float32)
        lm_valid = batch["lm_valid"].to(device, dtype=torch.float32)
        query_starts = batch["query_starts"].to(device)
        vis_start = int(batch["vis_start"])
        B = input_ids.shape[0]

        # 1. Frozen ViT forward (extracts image_embeds + Qwen3-VL native deepstack_image_embeds)
        with torch.no_grad():
            image_embeds_list, deepstack_image_embeds = self.backbone.get_image_features(pixel_values, image_grid_thw)
            image_embeds_raw = torch.cat(image_embeds_list, dim=0).reshape(B, 256, self.llm_dim).to(device, llm_dtype)
            # Base token embeddings for text
            base_embeds = self.backbone.get_input_embeddings()(input_ids).to(llm_dtype)

        # 2. Pre-LLM Slot-Bound Landmark Fusion
        if self.use_landmark_prior:
            delta_vis = self.landmark_fusion.forward_visual(lm_geo_grid, lm_valid).to(llm_dtype)
            v_bidir = image_embeds_raw + delta_vis
            slot_llm_all = self.landmark_fusion.get_slot_llm_embeds().to(llm_dtype)  # (L_max, D)
            geo_sum_all = self.landmark_fusion.forward_geo_summary(lm_geo_summary).to(llm_dtype)  # (B, L_max, D)
        else:
            v_bidir = image_embeds_raw

        # Build inputs_embeds cleanly without in-place autograd violation
        inputs_embeds = base_embeds.clone()
        inputs_embeds[:, vis_start : vis_start + 256, :] = v_bidir

        # Inject landmark anchor embeddings & trailing query tokens
        q_toks = self.query_tokens.to(llm_dtype)  # (K+1, D)
        slot_positions = batch["slot_positions"]
        geo_positions = batch["geo_positions"]
        for b_idx in range(B):
            if self.use_landmark_prior:
                for seq_pos, l_idx in slot_positions[b_idx]:
                    inputs_embeds[b_idx, seq_pos, :] = slot_llm_all[l_idx]
                for seq_pos, l_idx in geo_positions[b_idx]:
                    inputs_embeds[b_idx, seq_pos, :] = geo_sum_all[b_idx, l_idx]
            qs = int(query_starts[b_idx].item())
            inputs_embeds[b_idx, qs : qs + self.num_hypotheses + 1, :] = q_toks

        # 3. Exact Qwen3-VL 3D mRoPE position_ids & visual_pos_masks for native DeepStack
        position_ids, _ = self.backbone.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
        )
        visual_pos_masks = input_ids == self.backbone.config.image_token_id

        # 4. Single-prefill forward through Qwen3-VL-4B LLM (with LoRA + native DeepStack)
        llm_out = self.backbone.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            use_cache=False,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_image_embeds,
        )
        hidden = llm_out.last_hidden_state  # (B, L, llm_dim)

        v_llm = hidden[:, vis_start : vis_start + 256, :]  # (B, 256, llm_dim)
        ctx_start = vis_start + 256
        ctx_hidden = hidden[:, ctx_start:, :]  # (B, L_ctx, llm_dim): landmarks + instruction + queries
        ctx_pad_mask = attention_mask[:, ctx_start:] == 0  # (B, L_ctx) bool True where padded
        q_gathered = torch.stack(
            [hidden[b_idx, int(query_starts[b_idx].item()) : int(query_starts[b_idx].item()) + self.num_hypotheses + 1]
             for b_idx in range(B)],
            dim=0,
        )  # (B, K+1, llm_dim)
        q_hyp = q_gathered[:, : self.num_hypotheses, :]
        q_nt = q_gathered[:, self.num_hypotheses, :]

        # 5. Thin Two-Way Decoupled Evidential Readout Head
        return self.head(
            v_bidir=v_bidir,
            v_llm=v_llm,
            ctx_hidden=ctx_hidden,
            ctx_pad_mask=ctx_pad_mask,
            q_hyp=q_hyp,
            q_nt=q_nt,
        )


def beta_kl_to_uniform(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Analytic KL(Beta(a, b) || Beta(1, 1)) >= 0."""
    s = a + b
    kl = (
        torch.lgamma(s)
        - torch.lgamma(a)
        - torch.lgamma(b)
        + (a - 1.0) * (torch.digamma(a) - torch.digamma(s))
        + (b - 1.0) * (torch.digamma(b) - torch.digamma(s))
    )
    return kl.clamp(min=0.0)


class EvidentialGroundingLoss(nn.Module):
    """
    Decoupled Evidential Loss (FP32, Sensoy NeurIPS 2018 MSE-EDL):
      1. L_pres: BCE on global presence p_pres (all positive + negative views).
      2. L_loc : Spatial Softmax KL on `logit_pos` ONLY on positive views (exact argmax(V) == argmax(logit_pos)).
      3. L_edl : Sensoy Expected Squared Error Risk (MSE-EDL) + class-balanced misleading-evidence Beta KL:
                   risk = (y - p_hat)^2 + p_hat * (1 - p_hat) / (S + 1)
                 Variance gradient decays as 1/S^2 (prevents e_view saturation!), while wrong peaks & missed
                 targets actively pull e_view down -> calibrated higher U on hard/wrong views!
    """

    def __init__(
        self,
        w_pres: float = 1.0,
        w_loc: float = 1.0,
        w_edl: float = 2.0,
        kl_max_weight: float = 0.20,
        kl_warmup_steps: int = 300,
    ):
        super().__init__()
        self.w_pres = w_pres
        self.w_loc = w_loc
        self.w_edl = w_edl
        self.kl_max_weight = kl_max_weight
        self.kl_warmup_steps = kl_warmup_steps

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: dict,
        global_step: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = outputs["pres_logit"].device
        y_pres = batch["is_present"].to(device, dtype=torch.float32)  # (B,)
        y_mask = batch["target_mask"].to(device, dtype=torch.float32)  # (B, 32, 32)
        y_dist = batch["target_dist"].to(device, dtype=torch.float32)  # (B, 32, 32)

        # 1. Global Presence Loss
        loss_pres = F.binary_cross_entropy_with_logits(outputs["pres_logit"].float(), y_pres)

        # 2. Decoupled Positive-Only Spatial Distribution Loss
        # Since e_view is spatially shared, argmax(belief) == argmax(logit_pos) is guaranteed identically!
        pos_idx = y_pres > 0.5
        if pos_idx.any():
            gt_d = y_dist[pos_idx].flatten(1)
            log_p_logit = F.log_softmax(outputs["logit_pos"][pos_idx].float().flatten(1), dim=-1)
            loss_loc = -(gt_d * log_p_logit).sum(dim=-1).mean()
        else:
            loss_loc = outputs["logit_pos"].sum() * 0.0

        # 3. Sensoy MSE-EDL Risk + Class-Balanced Misleading-Evidence KL
        #    Use binary core foreground (y_mask >= 0.5 -> 1.0) vs clean distant background (y_mask < 0.05 -> 0.0),
        #    ignoring the fuzzy [0.05, 0.5) Gaussian transition ring so true target peaks achieve crisp V_ok ~ 0.65
        #    while distant false peaks & negative views are strongly suppressed (NegVmax < 0.16)!
        a = outputs["alpha"].float() + 1.0
        b = outputs["beta"].float() + 1.0
        S = a + b
        p_hat = a / S
        var_term = (p_hat * (1.0 - p_hat)) / (S + 1.0)
        risk_pos = (1.0 - p_hat) ** 2 + var_term
        risk_neg = (p_hat ** 2) + var_term

        core_mask = (y_mask >= 0.5).float()
        bg_mask = (y_mask < 0.05).float()

        # Background cells: global mean + top-16 hard background cells per view (penalizes false peaks directly!)
        neg_mean = (risk_neg * bg_mask).sum() / bg_mask.sum().clamp(min=1.0)
        neg_risk_flat = (risk_neg * bg_mask).flatten(1)
        neg_top16 = torch.topk(neg_risk_flat, k=16, dim=-1).values.mean()
        loss_edl_neg = 0.5 * neg_mean + 0.5 * neg_top16

        if core_mask.sum() > 0.5:
            loss_edl_pos = (risk_pos * core_mask).sum() / core_mask.sum().clamp(min=1.0)
        else:
            loss_edl_pos = loss_edl_neg * 0.0

        # Misleading evidence KL regularizer (binary targets on core & clean bg)
        ones = torch.ones_like(a)
        kl_pos_map = beta_kl_to_uniform(ones, b)  # penalize false disbelief b on true target core
        kl_neg_map = beta_kl_to_uniform(a, ones)  # penalize false belief a on clean background
        kl_neg = (kl_neg_map * bg_mask).sum() / bg_mask.sum().clamp(min=1.0)
        kl_neg_top16 = torch.topk((kl_neg_map * bg_mask).flatten(1), k=16, dim=-1).values.mean()
        if core_mask.sum() > 0.5:
            kl_pos = (kl_pos_map * core_mask).sum() / core_mask.sum().clamp(min=1.0)
            loss_edl_kl = 0.5 * kl_pos + 0.25 * kl_neg + 0.25 * kl_neg_top16
        else:
            loss_edl_kl = 0.5 * kl_neg + 0.5 * kl_neg_top16

        kl_weight = self.kl_max_weight * min(1.0, float(global_step) / max(1, self.kl_warmup_steps))
        loss_edl = loss_edl_pos + loss_edl_neg + kl_weight * loss_edl_kl

        total = self.w_pres * loss_pres + self.w_loc * loss_loc + self.w_edl * loss_edl
        metrics = {
            "loss": float(total.detach().item()),
            "l_pres": float(loss_pres.detach().item()),
            "l_loc": float(loss_loc.detach().item()),
            "l_edl_pos": float(loss_edl_pos.detach().item()),
            "l_edl_neg": float(loss_edl_neg.detach().item()),
            "l_edl_kl": float(loss_edl_kl.detach().item()),
        }
        return total, metrics
