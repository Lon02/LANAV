"""
Fair Zero-Shot Qwen3-VL-4B-Instruct baseline on Module 1 offline benchmark
(exact same val_seen seed=1001 and val_unseen seed=2002 1,200-viewpoint splits).

Gives Qwen3-VL-4B a fair visual-prompting interface:
  - Draws matched landmark contours in high-contrast colors on the 512x512 RGB view
  - Lists color legend + landmark names + full natural-language instruction
  - Requests JSON output: {"present": true/false, "confidence": 0.0-1.0, "x": 0-1000, "y": 0-1000}
"""

from __future__ import annotations
import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


OVERLAY_COLORS: List[Tuple[str, Tuple[int, int, int]]] = [
    ("Red", (235, 50, 50)),
    ("Blue", (40, 120, 245)),
    ("Yellow", (245, 210, 30)),
    ("Cyan", (30, 220, 220)),
]


def draw_landmarks_on_rgb(
    rgb: np.ndarray,
    landmarks: list,
    cx: float,
    cy: float,
    half_size: float = 50.0,
    max_landmarks: int = 4,
) -> Tuple[np.ndarray, List[str]]:
    """Overlay landmark contours on a 512x512 north-up RGB crop and return color legend entries."""
    H, W = rgb.shape[:2]
    canvas = rgb.copy()
    overlay = rgb.copy()
    legend: List[str] = []

    for l_idx, lm in enumerate(landmarks[:max_landmarks]):
        cname, color = OVERLAY_COLORS[l_idx % len(OVERLAY_COLORS)]
        legend.append(f"{cname}: {lm.name}")
        pts = lm.contour
        if pts is None or len(pts) < 3:
            continue
        px = ((pts[:, 0] - (cx - half_size)) / (2.0 * half_size)) * W
        py = (((cy + half_size) - pts[:, 1]) / (2.0 * half_size)) * H
        poly = np.stack([px, py], axis=-1).round().astype(np.int32)
        # Skip drawing if completely outside image bounds with margin
        if poly[:, 0].max() < 0 or poly[:, 0].min() >= W or poly[:, 1].max() < 0 or poly[:, 1].min() >= H:
            continue
        cv2.fillPoly(overlay, [poly], color)
        cv2.polylines(canvas, [poly], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)

    blended = cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0)
    return blended, legend


def _parse_bool_strict(val) -> Optional[bool]:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "yes", "1"):
            return True
        if s in ("false", "no", "0"):
            return False
    return None


def parse_json_response(text: str) -> Tuple[bool, bool, float, float, float, bool]:
    """
    Strictly parse JSON response requiring all keys: present, confidence, x, y.
    Returns (parsed_ok, present, p_pres_raw, x_norm_0_1000, y_norm_0_1000, flag_contradiction).
    Never flips or imputes confidence; parse failures return parsed_ok=False with neutral p_pres=0.5.
    """
    m = re.search(r"\{[^{}]*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if (
                isinstance(obj, dict)
                and ("present" in obj)
                and ("confidence" in obj)
                and ("x" in obj)
                and ("y" in obj)
            ):
                pres = _parse_bool_strict(obj["present"])
                conf_raw = obj["confidence"]
                if pres is not None and not isinstance(conf_raw, bool):
                    conf = float(conf_raw)
                    x_raw, y_raw = obj["x"], obj["y"]
                    if (
                        not isinstance(x_raw, bool)
                        and not isinstance(y_raw, bool)
                        and math.isfinite(conf)
                        and (0.0 <= conf <= 1.0)
                    ):
                        x, y = float(x_raw), float(y_raw)
                        if math.isfinite(x) and math.isfinite(y):
                            # Only rescale unit-interval floats (never integers like (1, 1))
                            is_unit_float = (
                                (isinstance(x_raw, float) or isinstance(y_raw, float))
                                and (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0)
                                and ((0.0 < x < 1.0) or (0.0 < y < 1.0))
                            )
                            if is_unit_float:
                                x *= 1000.0
                                y *= 1000.0
                            if 0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0:
                                contradiction = bool((pres and conf < 0.5) or ((not pres) and conf >= 0.5))
                                return True, pres, float(conf), float(x), float(y), contradiction
        except Exception:
            pass

    # Parse failure: counted strictly as task failure downstream; p_pres=0.5 is neutral chance placeholder
    return False, False, 0.5, float("nan"), float("nan"), False


from lanav.models.train_utils import compute_auroc  # exact (scores, labels) signature


def build_zero_shot_prompt(desc: str, legend: List[str], variant: str = "anchor") -> str:
    """Build the deterministic Zero-Shot Qwen3-VL-4B prompt matching Supplementary Section S1.2."""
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
