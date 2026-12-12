"""Stand-ins for LIME and SHAP, so the wrapper logic is testable anywhere.

These are not reimplementations of LIME or SHAP for use in the project. They
mimic the small part of each library's interface that src/explainability.py
reads, and they compute real (if crude) numbers, so the tests exercise the
wrapper rather than asserting against constants. The real libraries are used
everywhere else; tests that need them call pytest.importorskip.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class FakeLimeExplanation:
    def __init__(self, label, weights, intervals, intercept, score, local_pred):
        self._label = label
        self._weights = weights            # list[(feature_index, weight)]
        self._intervals = intervals        # list[str], same order
        self.intercept = {label: float(intercept)}
        self.score = float(score)
        self.local_pred = np.array([float(local_pred)])

    def as_map(self):
        return {self._label: list(self._weights)}

    def as_list(self, label=None):
        return [(text, weight) for text, (_, weight)
                in zip(self._intervals, self._weights)]


class FakeLimeTabularExplainer:
    """Weighted local linear fit on perturbed copies - the shape of LIME."""

    def __init__(self, training_data, feature_names, class_names=None,
                 categorical_features=None, mode="classification",
                 discretize_continuous=True, random_state=0, **kwargs):
        self.training_data = np.asarray(training_data, dtype=float)
        self.feature_names = list(feature_names)
        self.categorical_features = list(categorical_features or [])
        self.random_state = np.random.default_rng(
            random_state if isinstance(random_state, int) else 0)
        self.scale = np.std(self.training_data, axis=0)
        self.scale[self.scale == 0] = 1.0
        self.discretizer = type("D", (), {"random_state": self.random_state})()
        self.base = type("B", (), {"random_state": self.random_state})()

    def explain_instance(self, data_row, predict_fn, labels=(1,), num_features=None,
                         num_samples=500, **kwargs):
        label = int(labels[0])
        row = np.asarray(data_row, dtype=float)
        n_features = row.size
        num_features = num_features or n_features

        noise = self.random_state.normal(0, 1, size=(num_samples, n_features))
        samples = row + noise * self.scale
        for index in self.categorical_features:
            keep = self.random_state.random(num_samples) < 0.7
            column = self.training_data[:, index]
            drawn = self.random_state.choice(column, size=num_samples)
            samples[:, index] = np.where(keep, row[index], np.round(drawn))
        samples[0] = row

        y = np.asarray(predict_fn(samples), dtype=float)[:, label]
        distance = np.sqrt(((samples - row) / self.scale) ** 2).sum(axis=1)
        weights = np.exp(-(distance ** 2) / (2 * (0.75 * np.sqrt(n_features)) ** 2))

        design = np.column_stack([np.ones(num_samples), (samples - row) / self.scale])
        sqrt_w = np.sqrt(weights)[:, None]
        coefficients, *_ = np.linalg.lstsq(design * sqrt_w, y * sqrt_w[:, 0],
                                           rcond=None)
        fitted = design @ coefficients
        residual = float(np.sum(weights * (y - fitted) ** 2))
        total = float(np.sum(weights * (y - np.average(y, weights=weights)) ** 2))
        score = 1.0 - residual / total if total > 0 else 0.0

        beta = coefficients[1:]
        order = np.argsort(-np.abs(beta))[:num_features]
        pairs = [(int(i), float(beta[i])) for i in order]
        intervals = [f"{self.feature_names[i]} ~ {row[i]:.2f}" for i, _ in pairs]
        return FakeLimeExplanation(label, pairs, intervals, coefficients[0],
                                   score, float(fitted[0]))


class FakeShapExplanation:
    def __init__(self, values, base_values):
        self.values = np.asarray(values, dtype=float)
        self.base_values = np.asarray(base_values, dtype=float)


class FakeShapExplainer:
    """Additive-by-construction contributions on the probability scale."""

    def __init__(self, probability_fn, background, feature_names):
        self.probability_fn = probability_fn
        self.background = np.asarray(background, dtype=float)
        self.feature_names = list(feature_names)
        self.expected_value = float(np.mean(probability_fn(self.background)))

    def __call__(self, observation):
        frame = observation if isinstance(observation, pd.DataFrame) else \
            pd.DataFrame(np.asarray(observation, dtype=float),
                         columns=self.feature_names)
        row = frame.to_numpy(dtype=float)[0]
        target = float(self.probability_fn(row.reshape(1, -1))[0])

        raw = np.zeros(len(self.feature_names))
        for index in range(len(self.feature_names)):
            swapped = np.repeat(row.reshape(1, -1), len(self.background), axis=0)
            swapped[:, index] = self.background[:, index]
            raw[index] = target - float(np.mean(self.probability_fn(swapped)))

        gap = target - self.expected_value
        total = raw.sum()
        values = raw * (gap / total) if abs(total) > 1e-12 else \
            np.full(len(raw), gap / len(raw))
        return FakeShapExplanation(values[None, :], np.array([self.expected_value]))
