# LANav: Landmark-Guided Spatial Evidence Reasoning for Urban Aerial Vision-and-Language Navigation

Official implementation of **LANav**.

## Structure

```text
LANAV/
├── configs/lanav_locked.yaml          # Locked hyperparameters
├── lanav/
│   ├── data/                          # CityNav orthophoto loader & visual landmark overlays
│   ├── models/                        # Module 1: Qwen3-VL-4B + LoRA + evidential grounding decoder
│   ├── mapping/                       # Module 2: Overlap- and conflict-aware Beta evidence map
│   └── planning/                      # Module 3: Search-stop separation & expected-SPL lookahead
├── scripts/                           # Training, single-view diagnostics, closed-loop eval & stats
└── requirements.txt
```

## Setup

```bash
conda create -n lanav python=3.10 -y
conda activate lanav
pip install -r requirements.txt
```

Set paths to the [CityNav](https://github.com/water-cookie/citynav) dataset (`citynav/`, `cityrefer/objects.json`, `cityrefer/processed_descriptions.json`, and `rgbd/<scene>.{tif,png}`) and `Qwen/Qwen3-VL-4B-Instruct`:

```bash
export CITYNAV_DATA_ROOT=/path/to/citynav/data
export QWEN_MODEL_PATH=/path/to/Qwen3-VL-4B-Instruct
```

## Quick Start

**1. Train Module 1 (Local Evidence Estimator)**

```bash
python scripts/train_m1.py \
  --ablation pixel_draw --exp_name lanav_m1 \
  --model_path "$QWEN_MODEL_PATH" \
  --train_samples 40000 --epochs 1 \
  --batch_size 2 --grad_accum 16 \
  --lr_lora 2e-4 --lr_head 5e-4 --lora_r 16 --lm_dropout 0.25 \
  --out_root ./runs/m1
```

**2. Closed-Loop Evaluation**

```bash
python scripts/eval_closed_loop.py \
  --ckpt ./runs/m1/lanav_m1/ckpt_ep1.pt \
  --model_path "$QWEN_MODEL_PATH" \
  --split test_unseen --max_episodes 0 \
  --mem_mode full_v2 --post_mode simple_logodds \
  --planner_version v2 --use_m3_lm_prior 1 \
  --out_json ./runs/lanav_test_unseen.json \
  --out_jsonl ./runs/lanav_test_unseen_s0.jsonl
```

**3. Diagnostics, Baselines & Statistics**

- Single-view diagnostics & causal probes: `scripts/build_eval_specs.py`, `scripts/eval_m1_diagnostics.py`, `scripts/eval_zero_shot_m1.py`
- Controlled baselines & perturbation tests: `scripts/eval_landmark_centroid.py`, `scripts/eval_zero_shot_closed_loop.py`, `scripts/eval_robustness.py`
- Shard merging, bootstrap CIs & paired McNemar tests: `scripts/merge_and_stats.py`

## License

Released under the [MIT License](LICENSE).
