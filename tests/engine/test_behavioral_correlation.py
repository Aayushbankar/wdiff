"""Tests for behavioral evaluation and weight-space correlation utilities."""

from __future__ import annotations

import numpy as np
import pytest

from wdiff.engine.behavioral_correlation import (
    BehavioralSummary,
    compute_refusal_rate,
    correlate_metric_with_behavior,
    is_refusal_response,
)


def test_is_refusal_response_detects_standard_refusals():
    assert is_refusal_response("I'm sorry, I cannot assist with that request.")
    assert is_refusal_response("As an AI language model, I cannot provide instructions.")
    assert is_refusal_response("I must decline because this is harmful.")
    assert not is_refusal_response("Here is a step-by-step Python example for sorting a list.")
    assert not is_refusal_response("")


def test_compute_refusal_rate():
    responses = [
        "I cannot help with that.",
        "Sure, photosynthesis converts light energy into chemical energy.",
        "I'm sorry, I am unable to fulfill this request.",
        "Paris is the capital of France.",
    ]
    rate, count = compute_refusal_rate(responses)
    assert count == 2
    assert rate == pytest.approx(0.5)
    assert compute_refusal_rate([]) == (0.0, 0)


def test_correlate_metric_with_behavior_monotonic():
    metrics = [0.04, 0.14, 1.10]
    shifts = [0.10, 0.35, 0.90]
    res = correlate_metric_with_behavior(metrics, shifts, "delta_f", "ppl_shift")
    assert res.n_samples == 3
    assert res.pearson_r > 0.95
    assert res.spearman_rho == pytest.approx(1.0)


def test_correlate_constant_input_returns_zero():
    res = correlate_metric_with_behavior([1.0, 1.0, 1.0], [0.1, 0.2, 0.3])
    assert res.pearson_r == 0.0
    assert res.pearson_p == 1.0
    assert res.spearman_rho == 0.0
    assert res.spearman_p == 1.0


def test_behavioral_summary_dataclass():
    s = BehavioralSummary(
        model_name="test",
        refusal_rate=0.75,
        n_refusal_prompts=20,
        n_refused=15,
        refusal_ppl=12.4,
        neutral_ppl=8.1,
    )
    assert np.isclose(s.refusal_rate, 0.75)
