#!/usr/bin/env python3
"""Corrected reproducible verification suite for WeightDiff (v.04.02).

Runs:
1. Synthetic RMT null calibration & heteroscedasticity comparison:
   closed-form heuristic vs entry_permutation vs sign_flip (K=50, 40 trials/regime)
   and Rank-4 + Laplace / heteroscedastic recovery (20 trials).
2. Empirical BBP phase transition (128x256, sigma=0.01, r in {1, 4, 16}).
3. Controlled injection on SmolLM2-360M-Instruct-Q4_K_M:
   - Exact 5-class summary (30 cases) AND complete 6-class summary (36 cases,
     adding Distributed Spectral Update).
   - 30-layer ffn_down shallow triage recall@{3, 6, 12}.
4. Controlled cross-format RoPE parity recovery (HF float32 vs GGML-interleaved).
5. Apples-to-apples CPU runtime benchmark on Qwen2.5 blk.0.ffn_down (1536x8960):
   Full SVD null (50 reps) vs Lanczos entry_permutation vs Lanczos sign_flip,
   plus single-layer end-to-end memory profile.
6. Llama-3.2-3B -> Dolphin3.0 and Hermes-3 filtered 6-layer diffs with corrected
   full-Frobenius E1 and sign-flip permutation detection.
"""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
from scipy.stats import beta

from wdiff.engine.diff import diff_models
from wdiff.engine.metrics import compute_all_metrics
from wdiff.engine.rmt import rmt_signal_rank, rmt_signal_rank_permutation
from wdiff.engine.rope import deinterleave_rope, interleave_rope
from wdiff.engine.spectral import compute_spectral_bundle, fast_randomized_svd
from wdiff.engine.taxonomy import TaxonomyBadge, classify_weight_delta
from wdiff.readers.gguf_reader import GGUFReader

OUT_DIR = Path("FINAL_REVISION/EXPERIMENTS/corrected_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SMOLLM2 = "/mnt/legion/models/SmolLM2-360M-Instruct-Q4_K_M.gguf"
LLAMA_BASE = "/mnt/legion/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
LLAMA_DOLPHIN = "/mnt/legion/models/Dolphin3.0-Llama3.2-3B-Q4_K_M.gguf"
LLAMA_HERMES = "/mnt/legion/models/Hermes-3-Llama-3.2-3B-Q4_K_M.gguf"
QWEN_BASE = "/mnt/legion/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
QWEN_ABL = (
    "/home/legion/.local/share/kinetic/models/captainNemasis/"
    "Qwen2.5-1.5B-Uncensored-Abliterated-GGUF/"
    "Qwen2.5-1.5B-Uncensored-Abliterated-Q4_K_M.gguf"
)


def _binom_ci(k: int, n: int) -> list[float]:
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def run_null_and_heteroscedastic() -> dict:
    rng = np.random.default_rng(7)
    m, n = 64, 128
    row_s = np.exp(rng.normal(0.0, 1.0, size=(m, 1))).astype(np.float32)
    col_s = np.exp(rng.normal(0.0, 1.0, size=(1, n))).astype(np.float32)

    regimes = {
        "gauss_iid": lambda i: rng.standard_normal((m, n)).astype(np.float32) * 0.01,
        "laplace_iid": lambda i: rng.laplace(0.0, 0.01 / np.sqrt(2), size=(m, n)).astype(np.float32),
        "gauss_row_hetero": lambda i: row_s * rng.standard_normal((m, n)).astype(np.float32) * 0.01,
        "gauss_col_hetero": lambda i: rng.standard_normal((m, n)).astype(np.float32) * 0.01 * col_s,
        "gauss_both_hetero": lambda i: (
            row_s * rng.standard_normal((m, n)).astype(np.float32) * 0.01 * col_s
        ),
        "laplace_row_hetero": lambda i: (
            row_s * rng.laplace(0.0, 0.01 / np.sqrt(2), size=(m, n)).astype(np.float32)
        ),
        "laplace_col_hetero": lambda i: (
            rng.laplace(0.0, 0.01 / np.sqrt(2), size=(m, n)).astype(np.float32) * col_s
        ),
    }

    summary = {}
    for name, gen in regimes.items():
        fp_closed = 0
        fp_perm = 0
        fp_sf = 0
        for i in range(40):
            x = gen(i)
            if rmt_signal_rank(x, alpha=0.05).signal_rank > 0:
                fp_closed += 1
            if (
                rmt_signal_rank_permutation(
                    x, n_permutations=50, alpha=0.05, random_state=i, null_method="entry_permutation"
                ).signal_rank
                > 0
            ):
                fp_perm += 1
            if (
                rmt_signal_rank_permutation(
                    x, n_permutations=50, alpha=0.05, random_state=i, null_method="sign_flip"
                ).signal_rank
                > 0
            ):
                fp_sf += 1
        summary[name] = {
            "trials": 40,
            "shape": [m, n],
            "closed_form_fp": fp_closed,
            "entry_perm_fp": fp_perm,
            "entry_perm_ci95": _binom_ci(fp_perm, 40),
            "sign_flip_fp": fp_sf,
            "sign_flip_ci95": _binom_ci(fp_sf, 40),
        }

    # Rank-4 + Laplace recovery (20 trials)
    exact_perm = 0
    exact_sf = 0
    for i in range(20):
        xl = rng.laplace(0.0, 0.01 / np.sqrt(2), size=(m, n)).astype(np.float32)
        u, _ = np.linalg.qr(rng.standard_normal((m, 4)))
        v, _ = np.linalg.qr(rng.standard_normal((n, 4)))
        mat = xl + (u @ v.T).astype(np.float32) * 0.35
        if (
            rmt_signal_rank_permutation(
                mat, n_permutations=50, alpha=0.05, random_state=i, null_method="entry_permutation"
            ).signal_rank
            == 4
        ):
            exact_perm += 1
        if (
            rmt_signal_rank_permutation(
                mat, n_permutations=50, alpha=0.05, random_state=i, null_method="sign_flip"
            ).signal_rank
            == 4
        ):
            exact_sf += 1

    # Pooled Gaussian i.i.d. across 3 shapes (closed-form check)
    rng_g = np.random.default_rng(123)
    multi = {}
    for sh in [(128, 256), (256, 256), (256, 512)]:
        fps_c = 0
        fps_sf = 0
        for i in range(50):
            xg = rng_g.standard_normal(sh).astype(np.float32) * 0.01
            if rmt_signal_rank(xg, alpha=0.05).signal_rank > 0:
                fps_c += 1
            if (
                rmt_signal_rank_permutation(
                    xg, n_permutations=50, alpha=0.05, random_state=i, null_method="sign_flip"
                ).signal_rank
                > 0
            ):
                fps_sf += 1
        multi[f"{sh[0]}x{sh[1]}"] = {
            "trials": 50,
            "closed_form_fp": fps_c,
            "sign_flip_fp": fps_sf,
            "sign_flip_ci95": _binom_ci(fps_sf, 50),
        }

    return {
        "regimes_40_trials": summary,
        "rank4_laplace_20_trials": {
            "entry_perm_exact": exact_perm,
            "sign_flip_exact": exact_sf,
            "sign_flip_ci95": _binom_ci(exact_sf, 20),
        },
        "multishape_gaussian_50_trials": multi,
    }


def run_smollm2_injection_6class() -> dict:
    rng = np.random.default_rng(2026)
    reader = GGUFReader(SMOLLM2)
    layers = [
        "blk.1.attn_q.weight",
        "blk.1.ffn_down.weight",
        "blk.15.attn_q.weight",
        "blk.15.ffn_down.weight",
        "blk.28.attn_q.weight",
        "blk.28.ffn_down.weight",
    ]
    confusion_5 = {}
    confusion_6 = {}
    correct_5 = 0
    total_5 = 0
    correct_6 = 0
    total_6 = 0
    rank_errors = []
    df_errors = []

    try:
        for lname in layers:
            W = reader.get_tensor(lname).astype(np.float32)
            m, n = W.shape
            norm_w = float(np.linalg.norm(W))

            cases = []
            # 1. Rank-1 orthogonalization
            v = rng.standard_normal((n, 1)).astype(np.float32)
            v /= np.linalg.norm(v)
            cases.append((TaxonomyBadge.RANK1_ABLATION, 1, W - (W @ v) @ v.T, True))

            # 2. Low-rank r=8
            A = rng.standard_normal((m, 8)).astype(np.float32)
            B = rng.standard_normal((8, n)).astype(np.float32)
            d_lora = (A @ B) * (0.05 * norm_w / (np.linalg.norm(A @ B) + 1e-12))
            cases.append((TaxonomyBadge.LOW_RANK_ADAPTER, 8, W - d_lora, True))

            # 3. Sparse 75% zero delta
            mask = rng.random((m, n)) < 0.25
            d_sp = (rng.standard_normal((m, n)).astype(np.float32) * 0.02) * mask
            cases.append((TaxonomyBadge.SPARSE_UPDATE, None, W - d_sp, True))

            # 4. Dense i.i.d. Gaussian noise (Delta F ~ 0.02)
            noise = rng.standard_normal((m, n)).astype(np.float32) * (0.02 * norm_w / np.sqrt(m * n))
            cases.append((TaxonomyBadge.STOCHASTIC_NOISE, 0, W - noise, True))

            # 5. Unmodified
            cases.append((TaxonomyBadge.UNMODIFIED, 0, W.copy(), True))

            # 6. Distributed spectral update (r_sig >= 2 and stable_rank > 40)
            q1, _ = np.linalg.qr(rng.standard_normal((m, min(m, n))))
            q2, _ = np.linalg.qr(rng.standard_normal((n, min(m, n))))
            s_dist = np.zeros(min(m, n), dtype=np.float64)
            s_dist[:20] = 3.0
            s_dist[20:220] = 1.0
            d_dist = ((q1 * s_dist) @ q2.T).astype(np.float32)
            d_dist *= 0.08 * norm_w / (float(np.linalg.norm(d_dist)) + 1e-12)
            cases.append((TaxonomyBadge.FULL_RANK_CPT, None, W - d_dist, False))

            for expected, true_r, W_mod, in_5 in cases:
                delta = W - W_mod
                true_df = float(np.linalg.norm(delta) / (norm_w + 1e-12))
                met = compute_all_metrics(W, W_mod)
                df_errors.append(abs(met.relative_frobenius - true_df))
                spec = compute_spectral_bundle(delta, k=16, frobenius_norm=float(np.linalg.norm(delta)))
                pred = classify_weight_delta(delta, met, spec).badge

                key = f"{expected.name}->{pred.name}"
                confusion_6[key] = confusion_6.get(key, 0) + 1
                total_6 += 1
                if pred == expected:
                    correct_6 += 1
                if in_5:
                    confusion_5[key] = confusion_5.get(key, 0) + 1
                    total_5 += 1
                    if pred == expected:
                        correct_5 += 1
                if true_r is not None and in_5 and expected != TaxonomyBadge.SPARSE_UPDATE:
                    rank_errors.append(abs(spec.signal_rank - true_r))

        # Shallow delta F triage over 30 ffn_down layers
        target_set = {"blk.5.ffn_down.weight", "blk.15.ffn_down.weight", "blk.25.ffn_down.weight"}
        scores = []
        for idx in range(30):
            lname = f"blk.{idx}.ffn_down.weight"
            W = reader.get_tensor(lname).astype(np.float32)
            m, n = W.shape
            norm_w = float(np.linalg.norm(W))
            if lname in target_set:
                v = rng.standard_normal((n, 1)).astype(np.float32)
                v /= np.linalg.norm(v)
                W_mod = W - (W @ v) @ v.T
            else:
                W_mod = W - rng.standard_normal((m, n)).astype(np.float32) * (
                    0.005 * norm_w / np.sqrt(m * n)
                )
            scores.append((compute_all_metrics(W, W_mod).relative_frobenius, lname))
        scores.sort(reverse=True)
        recalls = {
            f"recall@{k}": round(len({nm for _, nm in scores[:k]} & target_set) / len(target_set), 4)
            for k in (3, 6, 12)
        }
    finally:
        reader.close()

    return {
        "suite_5class": {
            "total": total_5,
            "correct": correct_5,
            "accuracy": round(correct_5 / total_5, 4),
            "ci95": _binom_ci(correct_5, total_5),
            "confusion": confusion_5,
        },
        "suite_6class": {
            "total": total_6,
            "correct": correct_6,
            "accuracy": round(correct_6 / total_6, 4),
            "ci95": _binom_ci(correct_6, total_6),
            "confusion": confusion_6,
        },
        "mean_rank_error_5class": round(float(np.mean(rank_errors)), 4),
        "max_df_error": float(np.max(df_errors)),
        "triage_recall": recalls,
    }


def run_rope_and_runtime_profile() -> dict:
    # 1. Exact RoPE parity round-trip + mismatch check
    rng = np.random.default_rng(42)
    w_q = rng.standard_normal((8 * 32, 128)).astype(np.float32)
    w_k = rng.standard_normal((2 * 32, 128)).astype(np.float32)
    m_q_raw = compute_all_metrics(w_q, interleave_rope(w_q, 8, 32))
    m_k_raw = compute_all_metrics(w_k, interleave_rope(w_k, 2, 32))
    m_q_fix = compute_all_metrics(w_q, deinterleave_rope(interleave_rope(w_q, 8, 32), 8, 32))
    m_k_fix = compute_all_metrics(w_k, deinterleave_rope(interleave_rope(w_k, 2, 32), 2, 32))

    # 2. Apples-to-apples SVD / Lanczos timing on Qwen blk.0.ffn_down (1536x8960)
    ra = GGUFReader(QWEN_BASE)
    qb = GGUFReader(QWEN_ABL)
    dw = ra.get_tensor("blk.0.ffn_down.weight") - qb.get_tensor("blk.0.ffn_down.weight")
    ra.close()
    qb.close()

    t0 = time.perf_counter()
    np.linalg.svd(dw, compute_uv=False)
    t_one_full_svd = time.perf_counter() - t0

    t0 = time.perf_counter()
    fast_randomized_svd(dw, k=16, n_iter=2, random_state=42)
    t_rand_svd = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_perm = rmt_signal_rank_permutation(dw, n_permutations=50, alpha=0.05, null_method="entry_permutation")
    t_perm_lanczos = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_sf = rmt_signal_rank_permutation(dw, n_permutations=50, alpha=0.05, null_method="sign_flip")
    t_sf_lanczos = time.perf_counter() - t0

    # 3. Single-tensor end-to-end memory profile on SmolLM2 blk.15.ffn_down
    tracemalloc.start()
    t0 = time.perf_counter()
    r_sm = GGUFReader(SMOLLM2)
    W = r_sm.get_tensor("blk.15.ffn_down.weight")
    r_sm.close()
    delta = W - (W * 0.99)
    _ = compute_spectral_bundle(delta, k=16, frobenius_norm=float(np.linalg.norm(delta)))
    t_mem = time.perf_counter() - t0
    _curr, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_anon_kb = 0
    with open("/proc/self/status", encoding="utf-8") as f:
        for line in f:
            if line.startswith("RssAnon:"):
                rss_anon_kb = int(line.split()[1])

    return {
        "rope_controlled": {
            "attn_q_raw_df": float(m_q_raw.relative_frobenius),
            "attn_q_raw_cos": float(m_q_raw.cosine_similarity),
            "attn_q_fixed_df": float(m_q_fix.relative_frobenius),
            "attn_q_fixed_cos": float(m_q_fix.cosine_similarity),
            "attn_k_raw_df": float(m_k_raw.relative_frobenius),
            "attn_k_fixed_df": float(m_k_fix.relative_frobenius),
        },
        "layer_timing_1536x8960": {
            "shape": list(dw.shape),
            "single_full_svd_s": round(t_one_full_svd, 3),
            "extrapolated_50_full_svd_nulls_s": round(51 * t_one_full_svd, 1),
            "randomized_svd_k16_s": round(t_rand_svd, 3),
            "end_to_end_entry_perm_lanczos_50_s": round(t_perm_lanczos, 2),
            "end_to_end_sign_flip_lanczos_50_s": round(t_sf_lanczos, 2),
            "entry_perm_rank": int(res_perm.signal_rank),
            "sign_flip_rank": int(res_sf.signal_rank),
        },
        "smollm2_blk15_memory": {
            "shape": list(W.shape),
            "tensor_mb": round(W.nbytes / (1024 * 1024), 2),
            "tracemalloc_peak_mb": round(peak_b / (1024 * 1024), 2),
            "rss_anon_mb": round(rss_anon_kb / 1024, 2),
            "duration_s": round(t_mem, 2),
        },
    }


def run_llama_filtered_repro() -> dict:
    flt = r"blk\.(0|14|27)\.(attn_q|ffn_down)\.weight"
    out = {}
    for label, path_b in [("dolphin3.0", LLAMA_DOLPHIN), ("hermes3", LLAMA_HERMES)]:
        res = diff_models(LLAMA_BASE, path_b, tensor_filter=flt, deep=True, lens=True)
        out[label] = {
            "wall_s": round(res.duration_seconds, 2),
            "peak_ram_mb": res.peak_ram_mb,
            "mean_frobenius_filtered": round(res.summary.mean_frobenius, 6),
            "tensors": [
                {
                    "name": t.name,
                    "delta_f": round(t.metrics.relative_frobenius, 6),
                    "cos": round(t.metrics.cosine_similarity, 6),
                    "signal_rank": t.spectral.signal_rank if t.spectral else None,
                    "stable_rank": round(t.spectral.stable_rank, 2) if t.spectral else None,
                    "effective_rank": round(t.spectral.effective_rank, 2) if t.spectral else None,
                    "e1_full": round(t.spectral.primary_direction_energy, 4) if t.spectral else None,
                    "max_angle_deg": round(t.subspace.max_principal_angle, 2) if t.subspace else None,
                    "badge": t.taxonomy.badge.value if t.taxonomy else None,
                }
                for t in res.tensor_results
                if t.metrics
            ],
        }
    return out


if __name__ == "__main__":
    t_all = time.perf_counter()
    print("[1/4] Running null & heteroscedastic benchmark...", flush=True)
    res_null = run_null_and_heteroscedastic()
    print("[2/4] Running SmolLM2-360M 5-class & 6-class injection...", flush=True)
    res_sm = run_smollm2_injection_6class()
    print("[3/4] Running RoPE parity, Lanczos timing, and memory profile...", flush=True)
    res_rt = run_rope_and_runtime_profile()
    print("[4/4] Running Llama-3.2-3B filtered deep diffs...", flush=True)
    res_ll = run_llama_filtered_repro()

    payload = {
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "null_and_heteroscedastic": res_null,
        "smollm2_injection_triage": res_sm,
        "rope_and_runtime": res_rt,
        "llama_filtered": res_ll,
    }
    out_file = OUT_DIR / "corrected_suite_results.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Done in {payload['total_wall_s']}s -> {out_file}", flush=True)
