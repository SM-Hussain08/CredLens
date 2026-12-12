"""The plain-language summary must be generated from the actual numbers."""

from __future__ import annotations

from src.plain_language import LIMITATIONS, risk_band, summarise


def test_summary_quotes_the_real_probability(explainer, observation):
    result = explainer.explain(observation, num_samples=400)
    text = summarise(result)
    probability = result["prediction"]["probability_default"]
    assert f"{probability:.1%}" in text
    assert result["prediction"]["predicted_label"] in text


def test_summary_reports_the_diagnostics(explainer, observation):
    result = explainer.explain(observation, num_samples=400)
    text = summarise(result)
    assert f"{result['lime']['fidelity_r2']:.3f}" in text
    assert "directional agreement" in text


def test_summary_always_states_the_limitations(explainer, observation):
    result = explainer.explain(observation, num_samples=400)
    text = summarise(result)
    assert LIMITATIONS in text
    for phrase in ("not what causes a default", "not a lending decision system"):
        assert phrase in text


def test_risk_bands_are_monotone():
    bands = [risk_band(p) for p in (0.02, 0.25, 0.45, 0.9)]
    assert bands == ["low", "moderate", "elevated", "high"]
