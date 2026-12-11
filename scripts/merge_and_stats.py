"""
Merge sharded per-episode JSONL evaluation logs into a verified full-split summary
with 95% Bootstrap confidence intervals (10,000 resamples), by-difficulty and by-scene breakdowns.
"""

from __future__ import annotations
import os
import sys
from pathlib import Path as _RepoPath
_REPO_ROOT = str(_RepoPath(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import argparse
import glob
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def bootstrap_ci(arr: np.ndarray, n_boot: int = 10000, scale: float = 1.0, seed: int = 42) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(arr)
    mean_v = float(arr.mean()) * scale
    if n <= 1:
        return {"mean": mean_v, "ci_lo": mean_v, "ci_hi": mean_v}
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = arr[idx].mean(axis=1) * scale
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": mean_v, "ci_lo": float(lo), "ci_hi": float(hi)}


def summarize_records(records: List[dict], n_boot: int = 10000) -> dict:
    ne = np.array([r["ne"] for r in records], dtype=np.float64)
    sr = np.array([r["sr"] for r in records], dtype=np.float64)
    osr = np.array([r["osr"] for r in records], dtype=np.float64)
    spl = np.array([r["spl"] for r in records], dtype=np.float64)
    steps = np.array([r["steps"] for r in records], dtype=np.float64)
    views = np.array([r["n_views"] for r in records], dtype=np.float64)

    stop_reasons: Dict[str, int] = {}
    for r in records:
        rsn = str(r.get("reason", "unknown"))
        stop_reasons[rsn] = stop_reasons.get(rsn, 0) + 1

    # Stopping-behavior diagnostics (aligned with EIKNav PR 2026 Table 5)
    has_exec_stop = all("executed_stop" in r for r in records) and len(records) > 0
    exec_stop_rate = (
        float(np.mean([1.0 if r["executed_stop"] else 0.0 for r in records])) * 100.0
        if has_exec_stop
        else None
    )
    is_non_visual = len(records) > 0 and all(float(r.get("n_views", 0.0)) == 0.0 for r in records)
    active_stop_reasons = ("clean_voi_stop", "dp_h1_stop", "dp_h2_stop", "greedy_stop", "enbv_stop", "zs_detect_stop")
    budget_stop_reasons = ("budget_commit", "budget_stop", "zs_detect_budget_commit", "budget_exhausted")
    if is_non_visual:
        # Pure geographic baselines have no visual confirmation stop; keep visual active-stop metrics as N/A (None)
        active_stop_rate = None
        active_stop_prec = None
    else:
        active_stop_mask = np.array([str(r.get("reason", "")) in active_stop_reasons for r in records], dtype=bool)
        active_stop_rate = float(active_stop_mask.mean()) * 100.0 if len(records) > 0 else 0.0
        active_stop_prec = float(sr[active_stop_mask].mean()) * 100.0 if active_stop_mask.any() else None
    budget_stop_mask = np.array([str(r.get("reason", "")) in budget_stop_reasons for r in records], dtype=bool)
    budget_stop_rate = float(budget_stop_mask.mean()) * 100.0 if len(records) > 0 else 0.0
    osr_to_sr = (float(sr.mean()) / max(float(osr.mean()), 1e-8)) * 100.0 if len(records) > 0 else 0.0

    by_diff = {}
    for diff in ("easy", "medium", "hard"):
        sub = [r for r in records if r["difficulty"] == diff]
        if sub:
            by_diff[diff] = {
                "n": len(sub),
                "NE": float(np.mean([r["ne"] for r in sub])),
                "SR": float(np.mean([r["sr"] for r in sub])) * 100.0,
                "OSR": float(np.mean([r["osr"] for r in sub])) * 100.0,
                "SPL": float(np.mean([r["spl"] for r in sub])) * 100.0,
            }

    by_scene = {}
    for sc in sorted({r["scene"] for r in records}):
        sub = [r for r in records if r["scene"] == sc]
        by_scene[sc] = {
            "n": len(sub),
            "NE": float(np.mean([r["ne"] for r in sub])),
            "SR": float(np.mean([r["sr"] for r in sub])) * 100.0,
            "OSR": float(np.mean([r["osr"] for r in sub])) * 100.0,
            "SPL": float(np.mean([r["spl"] for r in sub])) * 100.0,
        }

    return {
        "n_episodes": len(records),
        "NE": float(ne.mean()),
        "SR": float(sr.mean()) * 100.0,
        "OSR": float(osr.mean()) * 100.0,
        "SPL": float(spl.mean()) * 100.0,
        "ci95": {
            "NE": bootstrap_ci(ne, n_boot=n_boot, scale=1.0),
            "SR": bootstrap_ci(sr, n_boot=n_boot, scale=100.0),
            "OSR": bootstrap_ci(osr, n_boot=n_boot, scale=100.0),
            "SPL": bootstrap_ci(spl, n_boot=n_boot, scale=100.0),
        },
        "avg_steps": float(steps.mean()),
        "avg_views": float(views.mean()),
        "executed_stop_rate": exec_stop_rate,
        "active_stop_rate": active_stop_rate,
        "active_stop_precision": active_stop_prec,
        "budget_stop_rate": budget_stop_rate,
        "osr_to_sr_conversion": osr_to_sr,
        "by_difficulty": by_diff,
        "by_scene": by_scene,
        "stop_reasons": stop_reasons,
    }


def _expected_episode_ids(split: str, max_episodes: int, seed: int) -> List[int]:
    split_sizes = {"val_seen": 2498, "val_unseen": 2826, "test_unseen": 5311}
    if split not in split_sizes:
        raise ValueError(f"Unsupported split for merge ID verification: {split!r}")
    n_all = split_sizes[split]
    if max_episodes > 0 and max_episodes < n_all:
        rng = np.random.default_rng(seed)
        sel = rng.choice(n_all, size=max_episodes, replace=False)
        sel.sort()
        return [int(i) for i in sel]
    return list(range(n_all))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--glob", type=str, required=True, help="Glob pattern for shard JSONL files")
    parser.add_argument("--expected_n", type=int, default=0, help="Expected total episode count (0 = skip check)")
    parser.add_argument("--split", type=str, default="", choices=["", "val_seen", "val_unseen", "test_unseen"], help="Verify exact episode ID set for this split")
    parser.add_argument("--max_episodes", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require_meta", action="store_true", help="Require companion .meta.json on every shard")
    parser.add_argument("--compare_glob", type=str, default="", help="Optional baseline JSONL glob for paired exact McNemar test on SR")
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--out_jsonl", type=str, default="", help="Optional merged sorted JSONL output")
    args = parser.parse_args()

    paths = sorted(glob.glob(args.glob))
    assert paths, f"No files matched glob: {args.glob}"

    # Verify companion shard metadata consistency (reject mixed meta/meta-less shards!)
    meta_files = [Path(p).with_suffix(".meta.json") for p in paths]
    present_flags = [mp.exists() for mp in meta_files]
    if args.require_meta:
        assert all(present_flags), f"Missing companion .meta.json for shard(s): {[str(mp) for mp, ok in zip(meta_files, present_flags) if not ok]}"
    elif any(present_flags) and not all(present_flags):
        raise AssertionError(
            f"Mixed shards with and without .meta.json: {[str(mp) for mp, ok in zip(meta_files, present_flags) if not ok]}"
        )
    ref_cfg = None
    metas_by_path: Dict[str, dict] = {}
    if all(present_flags):
        seen_shard_ids = set()
        expected_num_shards = None
        for p, mp in zip(paths, meta_files):
            md = json.loads(mp.read_text(encoding="utf-8"))
            metas_by_path[p] = md
            cfg = md.get("effective_config")
            if ref_cfg is None:
                ref_cfg = cfg
            else:
                assert cfg == ref_cfg, f"Shard config mismatch in {mp}:\n  ref={ref_cfg}\n  got={cfg}"
            if args.split and isinstance(cfg, dict):
                assert cfg.get("split") == args.split, (
                    f"Shard split mismatch in {mp}: meta has {cfg.get('split')!r}, merge requested {args.split!r}"
                )
            if "num_shards" in md and "shard_id" in md:
                ns = int(md["num_shards"])
                sid = int(md["shard_id"])
                if expected_num_shards is None:
                    expected_num_shards = ns
                else:
                    assert ns == expected_num_shards, f"Inconsistent num_shards in {mp}: {ns} vs {expected_num_shards}"
                assert 0 <= sid < ns, f"Out-of-range shard_id={sid} for num_shards={ns} in {mp}"
                assert sid not in seen_shard_ids, f"Duplicate shard_id={sid} in {mp}"
                seen_shard_ids.add(sid)
        if expected_num_shards is not None:
            assert len(paths) == expected_num_shards, (
                f"Shard count mismatch: found {len(paths)} files, metadata expects num_shards={expected_num_shards}"
            )
            assert seen_shard_ids == set(range(expected_num_shards)), (
                f"Incomplete shard_id set: got {sorted(seen_shard_ids)}, expected 0..{expected_num_shards - 1}"
            )

    by_id: Dict[int, dict] = {}
    for p in paths:
        shard_ids_this_file = set()
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                eid = int(rec["ep_idx"])
                assert eid not in by_id, f"Duplicate ep_idx {eid} in {p}"
                by_id[eid] = rec
                shard_ids_this_file.add(eid)
        if p in metas_by_path and "expected_ep_ids" in metas_by_path[p]:
            exp_shard_set = {int(x) for x in metas_by_path[p]["expected_ep_ids"]}
            assert shard_ids_this_file == exp_shard_set, (
                f"Per-shard ep_idx mismatch in {p}: got {len(shard_ids_this_file)} ids, "
                f"expected {len(exp_shard_set)} ids from companion .meta.json "
                f"(extra={sorted(shard_ids_this_file - exp_shard_set)[:5]}, "
                f"missing={sorted(exp_shard_set - shard_ids_this_file)[:5]})"
            )

    got_ids = sorted(by_id.keys())
    records = [by_id[k] for k in got_ids]
    if args.expected_n > 0:
        assert len(records) == args.expected_n, f"Expected {args.expected_n} episodes, got {len(records)} from {paths}"
    if args.split:
        exp_ids = _expected_episode_ids(args.split, args.max_episodes, args.seed)
        assert got_ids == exp_ids, (
            f"Episode ID set mismatch for split={args.split} max_episodes={args.max_episodes} seed={args.seed}: "
            f"got {len(got_ids)} ids (min={got_ids[0] if got_ids else None}, max={got_ids[-1] if got_ids else None}), "
            f"expected {len(exp_ids)} ids"
        )

    summary = summarize_records(records)
    summary["source_files"] = paths
    if ref_cfg is not None:
        summary["effective_config"] = ref_cfg

    if args.compare_glob:
        from scipy.stats import binomtest
        cmp_paths = sorted(glob.glob(args.compare_glob))
        assert cmp_paths, f"No files matched --compare_glob: {args.compare_glob}"
        cmp_by_id: Dict[int, dict] = {}
        for cp in cmp_paths:
            with open(cp, "r", encoding="utf-8") as cf:
                for line in cf:
                    line = line.strip()
                    if line:
                        rec = json.loads(line)
                        cmp_by_id[int(rec["ep_idx"])] = rec
        shared_ids = sorted(set(by_id.keys()) & set(cmp_by_id.keys()))
        n10 = sum(1 for k in shared_ids if by_id[k]["sr"] > 0.5 and cmp_by_id[k]["sr"] <= 0.5)
        n01 = sum(1 for k in shared_ids if by_id[k]["sr"] <= 0.5 and cmp_by_id[k]["sr"] > 0.5)
        n_disc = n10 + n01
        p_val = float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
        summary["paired_mcnemar_vs_compare"] = {
            "n_shared": len(shared_ids),
            "n10": n10,
            "n01": n01,
            "delta_sr": round(100.0 * (n10 - n01) / max(len(shared_ids), 1), 4),
            "p_value": p_val,
        }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if args.out_jsonl:
        Path(args.out_jsonl).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_jsonl, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

    ci = summary["ci95"]
    print(
        f"[MERGED {summary['n_episodes']} eps from {len(paths)} shards]\n"
        f"  NE  = {summary['NE']:.2f} m  (95% CI: [{ci['NE']['ci_lo']:.2f}, {ci['NE']['ci_hi']:.2f}])\n"
        f"  SR  = {summary['SR']:.2f}%  (95% CI: [{ci['SR']['ci_lo']:.2f}%, {ci['SR']['ci_hi']:.2f}%])\n"
        f"  OSR = {summary['OSR']:.2f}%  (95% CI: [{ci['OSR']['ci_lo']:.2f}%, {ci['OSR']['ci_hi']:.2f}%])\n"
        f"  SPL = {summary['SPL']:.2f}%  (95% CI: [{ci['SPL']['ci_lo']:.2f}%, {ci['SPL']['ci_hi']:.2f}%])\n"
        f"  avg_steps = {summary['avg_steps']:.1f} | avg_views = {summary['avg_views']:.1f} | stops = {summary['stop_reasons']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
