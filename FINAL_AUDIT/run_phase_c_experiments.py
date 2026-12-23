#!/usr/bin/env python3
"""
Phase C Experimental Suite for WeightDiff (wdiff) Audit.
Runs synthetic RMT, BBP phase transition, permutation calibration,
ground-truth injection on SmolLM2-360M, layer-selection triage, and memory profiling.
"""

import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
from scipy.stats import beta

from wdiff.engine.metrics import compute_all_metrics
from wdiff.engine.rmt import rmt_signal_rank, rmt_signal_rank_permutation
from wdiff.engine.spectral import compute_spectral_bundle
from wdiff.engine.taxonomy import TaxonomyBadge, classify_weight_delta
from wdiff.readers.gguf_reader import GGUFReader

OUT_PATH = Path("FINAL_AUDIT/repro_logs/phase_c_results.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
MODEL_PATH = "/mnt/legion/models/SmolLM2-360M-Instruct-Q4_K_M.gguf"


def exp_synthetic_rmt_and_qq():
    rng = np.random.default_rng(123)
    shapes = [(128, 256), (256, 256), (256, 512)]
    null_results = {}
    bulk_scores_sample = []
    for sh in shapes:
        fps = 0
        for t in range(100):
            X = rng.standard_normal(sh).astype(np.float32) * 0.01
            res = rmt_signal_rank(X, alpha=0.05)
            if res.signal_rank > 0:
                fps += 1
            if sh == (256, 256) and t < 5:
                bulk_scores_sample.extend(res.p_values.tolist())
        ci_hi = float(beta.ppf(0.975, fps + 1, 100 - fps))
        null_results[f"{sh[0]}x{sh[1]}"] = {"trials": 100, "fp_count": fps, "ci95_hi": round(ci_hi, 4)}

    # Empirical QQ quantiles of bulk scores vs Uniform(0,1)
    q_grid = [0.1, 0.25, 0.5, 0.75, 0.9]
    emp_q = [round(float(np.quantile(bulk_scores_sample, q)), 4) for q in q_grid]
    return {"null_shapes": null_results, "bulk_score_quantiles_vs_uniform": dict(zip(q_grid, emp_q))}


def exp_phase_transition():
    rng = np.random.default_rng(42)
    m, n = 128, 256
    sigma = 0.01
    # Normalized rank-r spike: sum_{j=1}^r sc * (u_j v_j^T) with ||u_j||=||v_j||=1
    scales = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    curves = {}
    for r in [1, 4, 16]:
        pts = []
        for sc in scales:
            det_cnt = 0
            exact_cnt = 0
            for _ in range(10):
                noise = rng.standard_normal((m, n)).astype(np.float32) * sigma
                U, _ = np.linalg.qr(rng.standard_normal((m, r)))
                V, _ = np.linalg.qr(rng.standard_normal((n, r)))
                sig = (U @ V.T).astype(np.float32) * sc
                sr = rmt_signal_rank(noise + sig, alpha=0.05).signal_rank
                if sr > 0:
                    det_cnt += 1
                if sr == r:
                    exact_cnt += 1
            pts.append({"scale": sc, "det_rate": det_cnt / 10.0, "exact_rate": exact_cnt / 10.0})
        curves[f"r={r}"] = pts
    # Theoretical BBP singular-value threshold for unit-norm spike: sigma * (mn)^{1/4}
    bbp_unit = sigma * ((m * n) ** 0.25)
    return {"shape": [m, n], "sigma": sigma, "bbp_unit_threshold": round(bbp_unit, 4), "curves": curves}


def exp_permutation_calibration():
    rng = np.random.default_rng(7)
    m, n = 64, 128
    # (a) Null under Gaussian and Laplace
    fp_gauss = 0
    fp_lap = 0
    fp_closed_lap = 0
    for i in range(40):
        xg = rng.standard_normal((m, n)).astype(np.float32) * 0.01
        xl = rng.laplace(0.0, 0.01 / np.sqrt(2), size=(m, n)).astype(np.float32)
        if rmt_signal_rank_permutation(xg, n_permutations=50, alpha=0.05, random_state=i).signal_rank > 0:
            fp_gauss += 1
        if rmt_signal_rank_permutation(xl, n_permutations=50, alpha=0.05, random_state=i).signal_rank > 0:
            fp_lap += 1
        if rmt_signal_rank(xl, alpha=0.05).signal_rank > 0:
            fp_closed_lap += 1

    # (b) Rank-4 signal + Laplace noise (20 trials)
    det_perm = 0
    exact_perm = 0
    for i in range(20):
        xl = rng.laplace(0.0, 0.01 / np.sqrt(2), size=(m, n)).astype(np.float32)
        U, _ = np.linalg.qr(rng.standard_normal((m, 4)))
        V, _ = np.linalg.qr(rng.standard_normal((n, 4)))
        mat = xl + (U @ V.T).astype(np.float32) * 0.35
        sr = rmt_signal_rank_permutation(mat, n_permutations=50, alpha=0.05, random_state=i).signal_rank
        if sr > 0:
            det_perm += 1
        if sr == 4:
            exact_perm += 1

    return {
        "n_permutations": 50,
        "null_gauss_fwer": f"{fp_gauss}/40",
        "null_laplace_perm_fwer": f"{fp_lap}/40",
        "null_laplace_closed_form_fp": f"{fp_closed_lap}/40",
        "rank4_laplace_det": f"{det_perm}/20",
        "rank4_laplace_exact": f"{exact_perm}/20",
    }


def exp_ground_truth_injection_and_triage():
    rng = np.random.default_rng(2026)
    reader = GGUFReader(MODEL_PATH)
    layers = [
        "blk.1.attn_q.weight", "blk.1.ffn_down.weight",
        "blk.15.attn_q.weight", "blk.15.ffn_down.weight",
        "blk.28.attn_q.weight", "blk.28.ffn_down.weight",
    ]
    confusion = {}
    rank_errors = []
    df_errors = []
    total = 0
    correct = 0

    for lname in layers:
        W = reader.get_tensor(lname).astype(np.float32)
        m, n = W.shape
        norm_w = float(np.linalg.norm(W))

        cases = []
        # 1. Exact Rank-1 orthogonalization (Arditi-style): W - (W v) v^T
        v = rng.standard_normal((n, 1)).astype(np.float32)
        v /= np.linalg.norm(v)
        W_r1 = W - (W @ v) @ v.T
        cases.append((TaxonomyBadge.RANK1_ABLATION, 1, W_r1))

        # 2. Synthetic LoRA r=8
        A = rng.standard_normal((m, 8)).astype(np.float32)
        B = rng.standard_normal((8, n)).astype(np.float32)
        delta_lora = (A @ B) * (0.05 * norm_w / (np.linalg.norm(A @ B) + 1e-12))
        cases.append((TaxonomyBadge.LOW_RANK_ADAPTER, 8, W - delta_lora))

        # 3. Magnitude pruning (75% sparse delta)
        mask = rng.random((m, n)) < 0.25
        delta_sp = (rng.standard_normal((m, n)).astype(np.float32) * 0.02) * mask
        cases.append((TaxonomyBadge.SPARSE_UPDATE, None, W - delta_sp))

        # 4. Dense i.i.d. Gaussian noise (Delta F ~ 0.02)
        noise = rng.standard_normal((m, n)).astype(np.float32) * (0.02 * norm_w / np.sqrt(m * n))
        cases.append((TaxonomyBadge.STOCHASTIC_NOISE, 0, W - noise))

        # 5. Unmodified
        cases.append((TaxonomyBadge.UNMODIFIED, 0, W.copy()))

        for expected_badge, true_r, W_mod in cases:
            delta = W - W_mod
            true_df = float(np.linalg.norm(delta) / (norm_w + 1e-12))
            met = compute_all_metrics(W, W_mod)
            df_errors.append(abs(met.relative_frobenius - true_df))
            spec = compute_spectral_bundle(delta, k=16, frobenius_norm=float(np.linalg.norm(delta)))
            pred_badge = classify_weight_delta(delta, met, spec).badge

            key = f"{expected_badge.name}->{pred_badge.name}"
            confusion[key] = confusion.get(key, 0) + 1
            total += 1
            if pred_badge == expected_badge:
                correct += 1
            if true_r is not None and expected_badge in (TaxonomyBadge.RANK1_ABLATION, TaxonomyBadge.LOW_RANK_ADAPTER, TaxonomyBadge.STOCHASTIC_NOISE):
                rank_errors.append(abs(spec.signal_rank - true_r))

    # Exp 10.6: Layer-selection triage recall@k on all 30 ffn_down layers (3 injected, 27 noise)
    ffn_layers = [f"blk.{i}.ffn_down.weight" for i in range(30)]
    target_set = {"blk.5.ffn_down.weight", "blk.15.ffn_down.weight", "blk.25.ffn_down.weight"}
    scores = []
    for lname in ffn_layers:
        W = reader.get_tensor(lname).astype(np.float32)
        m, n = W.shape
        norm_w = float(np.linalg.norm(W))
        if lname in target_set:
            v = rng.standard_normal((n, 1)).astype(np.float32)
            v /= np.linalg.norm(v)
            W_mod = W - (W @ v) @ v.T
        else:
            noise = rng.standard_normal((m, n)).astype(np.float32) * (0.005 * norm_w / np.sqrt(m * n))
            W_mod = W - noise
        met = compute_all_metrics(W, W_mod)
        scores.append((met.relative_frobenius, lname))
    scores.sort(reverse=True)
    recalls = {}
    for k in [3, 6, 12]:
        top_k = {name for _, name in scores[:k]}
        recalls[f"recall@{k}"] = round(len(top_k & target_set) / len(target_set), 4)

    return {
        "total_cases": total,
        "accuracy": round(correct / total, 4),
        "confusion": confusion,
        "mean_rank_error": round(float(np.mean(rank_errors)), 4),
        "max_df_error": float(np.max(df_errors)),
        "triage_policy": recalls,
    }


def exp_memory_profile():
    tracemalloc.start()
    t0 = time.perf_counter()
    reader = GGUFReader(MODEL_PATH)
    W = reader.get_tensor("blk.15.ffn_down.weight")
    delta = W - (W * 0.99)
    _ = compute_spectral_bundle(delta, k=16, frobenius_norm=float(np.linalg.norm(delta)))
    dt = time.perf_counter() - t0
    curr_b, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_anon_kb = 0
    for line in open("/proc/self/status"):
        if line.startswith("RssAnon:"):
            rss_anon_kb = int(line.split()[1])
    return {
        "tensor_shape": list(W.shape),
        "tensor_mb": round(W.nbytes / (1024 * 1024), 2),
        "tracemalloc_peak_mb": round(peak_b / (1024 * 1024), 2),
        "rss_anon_mb": round(rss_anon_kb / 1024, 2),
        "duration_s": round(dt, 3),
    }


if __name__ == "__main__":
    results = {
        "exp_10_1_synthetic_rmt": exp_synthetic_rmt_and_qq(),
        "exp_10_2_phase_transition": exp_phase_transition(),
        "exp_10_3_permutation": exp_permutation_calibration(),
        "exp_8_1_and_10_6_injection_triage": exp_ground_truth_injection_and_triage(),
        "exp_10_7_memory_profile": exp_memory_profile(),
    }
    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
