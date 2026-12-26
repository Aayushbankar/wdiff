from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from wdiff.engine.metrics import MetricsBundle
from wdiff.engine.rmt import rmt_signal_rank_permutation
from wdiff.engine.spectral import SpectralBundle


class TaxonomyBadge(Enum):
    UNMODIFIED = "No Significant Change Detected"
    RANK1_ABLATION = "Rank-1-Dominant Update"
    LOW_RANK_ADAPTER = "Low-Rank-Dominant Update"
    SPARSE_UPDATE = "Sparse Delta Pattern"
    FULL_RANK_CPT = "Distributed Spectral Update"
    STOCHASTIC_NOISE = "No Detected Signal (Selected Null)"


@dataclass(frozen=True, slots=True)
class TaxonomyResult:
    badge: TaxonomyBadge
    confidence: float
    explanation: str
    evidence: dict[str, float | int | str]


def classify_weight_delta(
    delta_W: np.ndarray,
    metrics: MetricsBundle | None = None,
    spectral: SpectralBundle | None = None,
) -> TaxonomyResult:
    """Classify a weight delta matrix into a structural delta category using heuristics and RMT.

    Labels reflect measured matrix geometry under configured heuristics
    (e.g., max|ΔW| < 1e-7, ΔF < 1e-6, sparsity >= 0.35, 2 <= signal_rank <= 64,
    stable_rank <= 40) and do not establish training provenance or causal method.

    Parameters:
        delta_W: Weight difference matrix
        metrics: Basic metrics (relative_frobenius, cosine_similarity, etc.)
        spectral: Spectral bundle from compute_spectral_bundle

    Returns:
        TaxonomyResult with badge, confidence, explanation, and evidence
    """
    # Compute sparsity first (cheap, no SVD needed)
    sparsity = float(np.mean(np.abs(delta_W) < 1e-7))

    # Compute max delta cheaply
    max_delta = float(np.max(np.abs(delta_W)))

    # Compute relative frobenius if metrics provided
    rel_frob = metrics.relative_frobenius if metrics is not None else None

    # Rule 1: Effectively unchanged (heuristic cutoffs ΔF < 1e-6, max|Δ| < 1e-7)
    if max_delta < 1e-7 or (rel_frob is not None and rel_frob < 1e-6):
        return TaxonomyResult(
            badge=TaxonomyBadge.UNMODIFIED,
            confidence=0.99,
            explanation=(
                "No significant change detected (ΔF < 1e-6 or max|ΔW| < 1e-7); "
                "structural heuristic — does not establish training provenance."
            ),
            evidence={
                "sparsity": sparsity,
                "relative_frobenius": rel_frob if rel_frob is not None else 0.0,
                "max_element_delta": max_delta,
                "primary_direction_energy": 0.0,
                "stable_rank": 1.0,
                "signal_rank": 0,
                "effective_rank": 0.0,
                "cosine_similarity": 1.0,
            },
        )

    # Rule 2: Sparse delta pattern (engineering heuristic >= 35% near-zero)
    if sparsity >= 0.35:
        confidence = min(0.95, 0.7 + sparsity * 0.3)
        return TaxonomyResult(
            badge=TaxonomyBadge.SPARSE_UPDATE,
            confidence=confidence,
            explanation=(
                f"Sparse delta pattern detected ({sparsity:.1%} elements |ΔW| < 1e-7); "
                "structural heuristic — does not establish training provenance."
            ),
            evidence={
                "sparsity": sparsity,
                "relative_frobenius": rel_frob if rel_frob is not None else 0.0,
                "max_element_delta": max_delta,
                "primary_direction_energy": 0.0,
                "stable_rank": 1.0,
                "signal_rank": 0,
                "effective_rank": 0.0,
                "cosine_similarity": 1.0,
            },
        )

    # 1-D tensors: trivially stable_rank = 1.0 and primary_direction_energy = 1.0,
    # so they must be excluded from 2-D matrix rank interpretations.
    if delta_W.ndim == 1:
        return TaxonomyResult(
            badge=TaxonomyBadge.STOCHASTIC_NOISE,
            confidence=0.90,
            explanation=(
                "1-D tensor excluded from 2-D matrix rank rules (no detected 2-D signal under selected null); "
                "structural heuristic — does not establish training provenance."
            ),
            evidence={
                "sparsity": sparsity,
                "relative_frobenius": rel_frob if rel_frob is not None else 0.0,
                "max_element_delta": max_delta,
                "primary_direction_energy": 1.0,
                "stable_rank": 1.0,
                "signal_rank": 0,
                "effective_rank": 0.0,
                "cosine_similarity": 1.0,
            },
        )

    # Reuse precomputed randomization-calibrated spectral metrics when available
    if spectral is not None and spectral.rmt_signal_rank is not None:
        signal_rank = int(spectral.rmt_signal_rank)
        stable_rank = float(spectral.stable_rank)
        effective_rank = float(spectral.effective_rank)
        primary_energy = float(spectral.primary_direction_energy)
    elif spectral is not None:
        rmt_result = rmt_signal_rank_permutation(delta_W, n_permutations=50, alpha=0.05)
        signal_rank = rmt_result.signal_rank
        stable_rank = float(spectral.stable_rank)
        effective_rank = float(spectral.effective_rank)
        primary_energy = float(spectral.primary_direction_energy)
    else:
        rmt_result = rmt_signal_rank_permutation(delta_W, n_permutations=50, alpha=0.05)
        signal_rank = rmt_result.signal_rank
        svals = rmt_result.singular_values
        if len(svals) > 0 and svals[0] > 0:
            s_sq = svals.astype(np.float64) ** 2
            s_sq_sum = float(np.sum(s_sq))
            stable_rank = float(s_sq_sum / s_sq[0])
            p = s_sq / s_sq_sum if s_sq_sum > 0 else np.array([])
            p = p[p > 0]
            effective_rank = float(np.exp(-np.sum(p * np.log(p)))) if p.size > 0 else 0.0
            primary_energy = float(s_sq[0] / s_sq_sum) if s_sq_sum > 0 else 0.0
        else:
            stable_rank = 1.0
            effective_rank = 0.0
            primary_energy = 0.0

    # Use provided metrics if available
    if metrics is not None:
        delta_f = metrics.relative_frobenius
        max_delta = metrics.max_element_delta
        cosine_sim = metrics.cosine_similarity
    else:
        delta_f = 0.0
        cosine_sim = 1.0  # Default when no reference weights

    # Evidence dictionary
    evidence = {
        "sparsity": sparsity,
        "relative_frobenius": delta_f,
        "max_element_delta": max_delta,
        "primary_direction_energy": primary_energy,
        "stable_rank": stable_rank,
        "signal_rank": signal_rank,
        "effective_rank": effective_rank,
        "cosine_similarity": cosine_sim,
    }

    # Rule 3: Rank-1-dominant update under selected null
    if signal_rank == 1:
        return TaxonomyResult(
            badge=TaxonomyBadge.RANK1_ABLATION,
            confidence=min(0.98, 0.85 + 0.1 * primary_energy),
            explanation=(
                f"Rank-1-dominant update: {primary_energy:.1%} full-matrix top-1 energy, "
                f"signal rank {signal_rank} under selected null; structural heuristic — does not prove provenance."
            ),
            evidence=evidence,
        )

    # Rule 4: No detected signal beyond selected null
    if signal_rank == 0:
        return TaxonomyResult(
            badge=TaxonomyBadge.STOCHASTIC_NOISE,
            confidence=0.90,
            explanation=(
                "No detected spectral signal beyond selected randomization null threshold; "
                "structural heuristic — does not identify noise origin."
            ),
            evidence=evidence,
        )

    # Rule 5: Low-rank-dominant update (engineering cutoffs 2 <= rank <= 64, stable_rank <= 40)
    if 2 <= signal_rank <= 64 and stable_rank <= 40:
        confidence = 0.85
        return TaxonomyResult(
            badge=TaxonomyBadge.LOW_RANK_ADAPTER,
            confidence=confidence,
            explanation=(
                f"Low-rank-dominant update: signal rank {signal_rank}, stable rank {stable_rank:.1f} "
                "(<= 40 heuristic cutoff); structural heuristic — does not prove provenance."
            ),
            evidence=evidence,
        )

    # Default: Distributed multi-rank spectral update
    return TaxonomyResult(
        badge=TaxonomyBadge.FULL_RANK_CPT,
        confidence=0.75,
        explanation=(
            f"Distributed spectral update: signal rank {signal_rank}, stable rank {stable_rank:.1f}; "
            "structural heuristic — does not prove provenance."
        ),
        evidence=evidence,
    )
