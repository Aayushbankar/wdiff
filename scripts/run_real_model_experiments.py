#!/usr/bin/env python3
"""Real-model weight differencing & cross-domain validation suite.

Evaluates:
1. Qwen2.5-1.5B-Instruct (Q4_K_M, 338 tensors) vs:
   - Same-lineage Qwen2.5-1.5B-Uncensored-Abliterated (Q4_K_M, 338 tensors)
   - Unmatched-lineage DeepSeek-R1-Distill-Qwen-1.5B (Q4_K_M, 339 tensors;
     distilled from Qwen/Qwen2.5-Math-1.5B with explicit output.weight)
2. Same-lineage LFM3-1.7B Pair (Q4_K_M, 287 tensors):
   - Base: LFM3-1.7B (Q4_K_M)
   - Uncensored: LFM3-1.7B-Uncensored-AD (Q4_K_M)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import resource
import time
from collections import Counter
from pathlib import Path

import numpy as np

from wdiff.engine.cross_domain import (
    delta_matrix_correlation,
    frobenius_alignment,
    magnitude_normalized_delta,
    per_neuron_displacement,
    row_col_l1_discrepancy,
    uncertainty_threshold,
)
from wdiff.engine.metrics import compute_all_metrics
from wdiff.engine.spectral import compute_spectral_bundle, compute_subspace_geometry
from wdiff.engine.taxonomy import classify_weight_delta
from wdiff.readers import align_tensor_names, get_reader

DEFAULT_OUT_PATH = Path("FINAL_REVISION/EXPERIMENTS/corrected_results/real_cross_domain_corrected.json")

QWEN_BASE = "/mnt/legion/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
QWEN_ABL = (
    "/home/legion/.local/share/kinetic/models/captainNemasis/"
    "Qwen2.5-1.5B-Uncensored-Abliterated-GGUF/"
    "Qwen2.5-1.5B-Uncensored-Abliterated-Q4_K_M.gguf"
)
QWEN_R1 = "/mnt/legion/models/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf"

LFM3_BASE = "/home/legion/.local/share/kinetic/models/LiquidAI/LFM3-1.7B-GGUF/LFM3-1.7B-Q4_K_M.gguf"
LFM3_UNC = (
    "/home/legion/.local/share/kinetic/models/AtomicChat/"
    "LFM3-1.7B-Uncensored-GGUF/LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf"
)

QWEN_DEEP_LAYERS = [
    "blk.0.attn_q.weight",
    "blk.0.ffn_down.weight",
    "blk.7.ffn_down.weight",
    "blk.14.attn_q.weight",
    "blk.14.attn_k.weight",
    "blk.14.ffn_gate.weight",
    "blk.14.ffn_down.weight",
    "blk.21.ffn_down.weight",
    "blk.27.attn_q.weight",
    "blk.27.ffn_down.weight",
]

LFM3_DEEP_LAYERS = [
    "blk.0.ffn_down.weight",
    "blk.2.attn_q.weight",
    "blk.6.ffn_down.weight",
    "blk.11.ffn_down.weight",
    "blk.12.attn_q.weight",
    "blk.12.ffn_down.weight",
    "blk.13.ffn_down.weight",
    "blk.14.ffn_down.weight",
    "blk.15.ffn_down.weight",
    "blk.23.ffn_down.weight",
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def analyze_pair(
    label: str,
    path_a: str,
    path_b: str,
    deep_layers: list[str],
) -> dict:
    t0 = time.perf_counter()
    reader_a = get_reader(path_a)
    reader_b = get_reader(path_b)
    deep_set = set(deep_layers)

    try:
        names_a = list(reader_a.tensor_names())
        names_b = list(reader_b.tensor_names())
        alignment = align_tensor_names(names_a, names_b)

        shallow_rows: list[dict] = []
        deep_rows: list[dict] = []

        for canonical_name, raw_a, raw_b in alignment.matched_pairs:
            info_a = reader_a.tensor_info(raw_a)
            info_b = reader_b.tensor_info(raw_b)
            if info_a.shape != info_b.shape:
                continue

            w_a = reader_a.get_tensor(raw_a)
            w_b = reader_b.get_tensor(raw_b)
            metrics = compute_all_metrics(w_a, w_b)
            delta_w = w_a - w_b
            sparsity_zero = float(np.mean(np.abs(delta_w) < 1e-7))

            row_basic = {
                "name": canonical_name,
                "shape": list(info_a.shape),
                "ndim": int(w_a.ndim),
                "relative_frobenius": float(metrics.relative_frobenius),
                "cosine_similarity": float(metrics.cosine_similarity),
                "max_element_delta": float(metrics.max_element_delta),
                "mean_element_delta": float(metrics.mean_element_delta),
                "sparsity_zero": sparsity_zero,
            }

            if w_a.ndim >= 2:
                unc = uncertainty_threshold(delta_w, k_sigma=3.0)
                row_basic["uncertainty_signal_fraction"] = float(unc.signal_fraction)
                row_basic["uncertainty_noise_std"] = float(unc.noise_std)
                row_basic["uncertainty_threshold"] = float(unc.uncertainty_threshold)

            shallow_rows.append(row_basic)

            if canonical_name in deep_set and w_a.ndim >= 2:
                t_layer = time.perf_counter()
                frob = float(np.linalg.norm(delta_w.astype(np.float64, copy=False)))
                spectral = compute_spectral_bundle(delta_w, k=16, frobenius_norm=frob)
                taxonomy = classify_weight_delta(delta_w, metrics=metrics, spectral=spectral)
                subspace = compute_subspace_geometry(w_a, w_b, k=16)
                mag_norm = magnitude_normalized_delta(delta_w, w_a)
                disp_rows = per_neuron_displacement(delta_w, axis=0, top_k=10)
                disp_cols = per_neuron_displacement(delta_w, axis=1, top_k=10)

                deep_rows.append(
                    {
                        **row_basic,
                        "layer_time_s": round(time.perf_counter() - t_layer, 2),
                        "signal_rank": int(spectral.signal_rank),
                        "stable_rank": float(spectral.stable_rank),
                        "effective_rank": float(spectral.effective_rank),
                        "primary_direction_energy": float(spectral.primary_direction_energy),
                        "retained_k_energy_ratio": float(spectral.retained_k_energy_ratio)
                        if spectral.retained_k_energy_ratio is not None
                        else None,
                        "signal_energy_ratio": float(spectral.signal_energy_ratio),
                        "rmt_noise_std": float(spectral.rmt_noise_std)
                        if spectral.rmt_noise_std is not None
                        else None,
                        "null_edge_mean": float(spectral.marcenko_pastur_edge),
                        "rmt_p_values_top5": [
                            float(x) for x in spectral.rmt_p_values[:5]
                        ]
                        if spectral.rmt_p_values is not None
                        else None,
                        "taxonomy_badge": taxonomy.badge.value,
                        "taxonomy_confidence": float(taxonomy.confidence),
                        "max_principal_angle_deg": float(subspace.max_principal_angle)
                        if subspace
                        else None,
                        "uhlmann_fidelity": float(subspace.uhlmann_fidelity) if subspace else None,
                        "mag_norm_mean": float(mag_norm.mean_normalized_delta),
                        "mag_norm_median": float(mag_norm.median_normalized_delta),
                        "mag_norm_sparsity_gt10pct": float(mag_norm.sparsity_normalized),
                        "neuron_disp_row_mean": float(disp_rows.mean_displacement),
                        "neuron_disp_row_std": float(disp_rows.std_displacement),
                        "neuron_disp_row_max": float(np.max(disp_rows.displacement_magnitude)),
                        "neuron_disp_col_mean": float(disp_cols.mean_displacement),
                        "neuron_disp_row_top5": [int(x) for x in disp_rows.top_k_neurons[:5]],
                    }
                )
                print(
                    f"  [{label}] {canonical_name}: ΔF={metrics.relative_frobenius:.4f}, "
                    f"sig_rank={spectral.signal_rank}, r_s={spectral.stable_rank:.1f}, "
                    f"E1={spectral.primary_direction_energy:.3f}, "
                    f"badge={taxonomy.badge.value} ({time.perf_counter() - t_layer:.1f}s)",
                    flush=True,
                )

            del w_a, w_b, delta_w
        gc.collect()

        badges = Counter(r["taxonomy_badge"] for r in deep_rows)
        rel_frobs = [r["relative_frobenius"] for r in shallow_rows]
        cosines = [r["cosine_similarity"] for r in shallow_rows]
        unc_fracs = [
            r["uncertainty_signal_fraction"]
            for r in shallow_rows
            if "uncertainty_signal_fraction" in r
        ]

        return {
            "label": label,
            "model_a": path_a,
            "model_b": path_b,
            "matched_count": len(shallow_rows),
            "only_in_a_count": len(alignment.only_in_a),
            "only_in_b_count": len(alignment.only_in_b),
            "wall_s": round(time.perf_counter() - t0, 2),
            "shallow_summary": {
                "mean_relative_frobenius": float(np.mean(rel_frobs)),
                "max_relative_frobenius": float(np.max(rel_frobs)),
                "min_cosine_similarity": float(np.min(cosines)),
                "mean_sparsity_zero": float(np.mean([r["sparsity_zero"] for r in shallow_rows])),
                "mean_uncertainty_signal_fraction": float(np.mean(unc_fracs)),
            },
            "deep_summary": {
                "n_layers": len(deep_rows),
                "taxonomy_distribution": dict(badges),
                "mean_signal_rank": float(np.mean([r["signal_rank"] for r in deep_rows])),
                "median_signal_rank": float(np.median([r["signal_rank"] for r in deep_rows])),
                "mean_stable_rank": float(np.mean([r["stable_rank"] for r in deep_rows])),
                "mean_primary_energy": float(
                    np.mean([r["primary_direction_energy"] for r in deep_rows])
                ),
                "mean_mag_norm_delta": float(np.mean([r["mag_norm_mean"] for r in deep_rows])),
                "mean_neuron_disp_row": float(
                    np.mean([r["neuron_disp_row_mean"] for r in deep_rows])
                ),
            },
            "deep_layers": deep_rows,
            "shallow_layers": shallow_rows,
        }
    finally:
        reader_a.close()
        reader_b.close()


def analyze_triplet_alignment(
    base_path: str,
    abl_path: str,
    dist_path: str,
    cut_layers: list[str],
) -> dict:
    """Compute Frobenius alignment & DDM correlation across all shared 2-D tensors."""
    t0 = time.perf_counter()
    r_base = get_reader(base_path)
    r_abl = get_reader(abl_path)
    r_dist = get_reader(dist_path)
    cut_set = set(cut_layers)

    try:
        names_base = set(r_base.tensor_names())
        names_abl = set(r_abl.tensor_names())
        names_dist = set(r_dist.tensor_names())
        shared = sorted(names_base & names_abl & names_dist)

        per_layer: list[dict] = []
        for name in shared:
            if not name.startswith("blk."):
                continue
            info = r_base.tensor_info(name)
            if len(info.shape) < 2:
                continue
            w_base = r_base.get_tensor(name)
            w_abl = r_abl.get_tensor(name)
            w_dist = r_dist.get_tensor(name)
            d_abl = w_base - w_abl
            d_dist = w_base - w_dist

            align = frobenius_alignment(d_abl, d_dist)
            corr_pearson = delta_matrix_correlation(d_abl, d_dist, method="pearson")

            entry = {
                "name": name,
                "shape": list(info.shape),
                "frobenius_cosine": float(align.cosine_similarity),
                "alignment_quality": align.alignment_quality,
                "pearson_corr": float(corr_pearson),
            }

            if name in cut_set:
                flat_a = d_abl.ravel()
                flat_b = d_dist.ravel()
                if flat_a.size > 50_000:
                    stride = flat_a.size // 50_000
                    corr_spearman = delta_matrix_correlation(
                        flat_a[::stride], flat_b[::stride], method="spearman"
                    )
                else:
                    corr_spearman = delta_matrix_correlation(d_abl, d_dist, method="spearman")
                entry["spearman_corr"] = float(corr_spearman)
                n_perms = 10 if max(info.shape) <= 1536 else 0
                disc = row_col_l1_discrepancy(
                    d_abl, d_dist, n_permutations=n_perms, random_state=42
                )
                entry["row_col_l1_discrepancy"] = float(disc.max_l1_discrepancy)
                entry["discrepancy_p_value"] = disc.p_value

            per_layer.append(entry)
            del w_base, w_abl, w_dist, d_abl, d_dist
        gc.collect()

        cos_vals = [x["frobenius_cosine"] for x in per_layer]
        pear_vals = [x["pearson_corr"] for x in per_layer]
        spear_vals = [x["spearman_corr"] for x in per_layer if "spearman_corr" in x]
        qualities = Counter(x["alignment_quality"] for x in per_layer)

        return {
            "n_2d_layers": len(per_layer),
            "wall_s": round(time.perf_counter() - t0, 2),
            "mean_frobenius_cosine": float(np.mean(cos_vals)),
            "abs_mean_frobenius_cosine": float(np.mean(np.abs(cos_vals))),
            "max_abs_frobenius_cosine": float(np.max(np.abs(cos_vals))),
            "mean_pearson_corr": float(np.mean(pear_vals)),
            "mean_spearman_corr": float(np.mean(spear_vals)) if spear_vals else 0.0,
            "alignment_quality_counts": dict(qualities),
            "layers": per_layer,
        }
    finally:
        r_base.close()
        r_abl.close()
        r_dist.close()


def _run_or_load_stage(out_path: Path, stage_name: str, fn, use_cache: bool = True) -> dict:
    stage_path = out_path.parent / f"stage_{stage_name}.json"
    if use_cache and stage_path.exists():
        print(f"  [cache] Loaded {stage_path}", flush=True)
        return json.loads(stage_path.read_text(encoding="utf-8"))
    res = fn()
    stage_path.parent.mkdir(parents=True, exist_ok=True)
    stage_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real-model wdiff cross-domain experiments.")
    parser.add_argument(
        "--stage",
        choices=["all", "qwen_ablation", "qwen_distillation", "lfm3_ablation", "triplet", "merge"],
        default="all",
        help="Run a single cached stage or all stages.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Destination JSON path for aggregated results.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Force recomputation instead of loading stage_*.json cache.",
    )
    args = parser.parse_args()
    out_path: Path = args.out
    use_cache = not args.no_cache

    t_start = time.perf_counter()
    print("=== Real-Model Weight Diff & Cross-Domain Suite ===", flush=True)

    sha256 = _run_or_load_stage(
        out_path,
        "sha256",
        lambda: {
            "qwen_base": sha256_file(QWEN_BASE),
            "qwen_abliterated": sha256_file(QWEN_ABL),
            "qwen_r1_distill": sha256_file(QWEN_R1),
            "lfm3_base": sha256_file(LFM3_BASE),
            "lfm3_uncensored": sha256_file(LFM3_UNC),
        },
        use_cache=use_cache,
    )

    res_qwen_abl = None
    res_qwen_dist = None
    res_lfm3 = None
    res_triplet = None

    if args.stage in ("all", "qwen_ablation", "merge"):
        print("\n[1/4] Analyzing Qwen2.5-1.5B-Instruct -> Abliterated...", flush=True)
        res_qwen_abl = _run_or_load_stage(
            out_path,
            "qwen_ablation",
            lambda: analyze_pair("qwen_ablation", QWEN_BASE, QWEN_ABL, QWEN_DEEP_LAYERS),
            use_cache=use_cache,
        )

    if args.stage in ("all", "qwen_distillation", "merge"):
        print("\n[2/4] Analyzing Qwen2.5-1.5B-Instruct -> R1-Distill (cross-checkpoint)...", flush=True)
        res_qwen_dist = _run_or_load_stage(
            out_path,
            "qwen_distillation",
            lambda: analyze_pair("qwen_distill", QWEN_BASE, QWEN_R1, QWEN_DEEP_LAYERS),
            use_cache=use_cache,
        )

    if args.stage in ("all", "lfm3_ablation", "merge"):
        print("\n[3/4] Analyzing LFM3-1.7B -> Uncensored-AD...", flush=True)
        res_lfm3 = _run_or_load_stage(
            out_path,
            "lfm3_ablation",
            lambda: analyze_pair("lfm3_ablation", LFM3_BASE, LFM3_UNC, LFM3_DEEP_LAYERS),
            use_cache=use_cache,
        )

    if args.stage in ("all", "triplet", "merge"):
        print("\n[4/4] Computing Qwen Cross-Checkpoint Frobenius Alignment & DDM Corr...", flush=True)
        res_triplet = _run_or_load_stage(
            out_path,
            "qwen_triplet_alignment",
            lambda: analyze_triplet_alignment(QWEN_BASE, QWEN_ABL, QWEN_R1, QWEN_DEEP_LAYERS),
            use_cache=use_cache,
        )

    if args.stage not in ("all", "merge"):
        print(f"\nStage '{args.stage}' complete in {round(time.perf_counter() - t_start, 2)}s", flush=True)
        return

    peak_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    payload = {
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "peak_ram_mb": peak_mb,
        "comparison_metadata": {
            "qwen_ablation": "Same-lineage base Qwen2.5-1.5B-Instruct (338 matched tensors, Q4_K_M)",
            "qwen_distillation": "Unmatched-lineage comparison: Qwen2.5-1.5B-Instruct (338 tensors) vs DeepSeek-R1-Distill-Qwen-1.5B (339 tensors; distilled from Qwen/Qwen2.5-Math-1.5B with explicit output.weight)",
            "lfm3_ablation": "Same-lineage base LFM3-1.7B -> LFM3-1.7B-Uncensored-AD (287 matched tensors, Q4_K_M)",
        },
        "sha256": sha256,
        "qwen_ablation": res_qwen_abl,
        "qwen_distillation": res_qwen_dist,
        "lfm3_ablation": res_lfm3,
        "qwen_triplet_alignment": res_triplet,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nDone in {payload['total_wall_s']}s (peak RSS {peak_mb} MB) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
