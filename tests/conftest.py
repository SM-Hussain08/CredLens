"""Shared test fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.ensemble import RandomForestClassifier     # noqa: E402

from src import config                                  # noqa: E402
from src.explainability import (                        # noqa: E402
    CredLensExplainer, ShapEngine, make_default_probability_fn,
    make_predict_fn, positive_class_index,
)
from src.preprocessing import (                         # noqa: E402
    build_feature_matrix, clean_frame, make_split,
)
from tests.doubles import FakeLimeTabularExplainer, FakeShapExplainer  # noqa: E402
from tests.synthetic import make_frame                  # noqa: E402


@pytest.fixture(scope="session")
def raw_frame():
    return make_frame(n=1200, seed=7)


@pytest.fixture(scope="session")
def split(raw_frame):
    cleaned, _ = clean_frame(raw_frame)
    X, y = build_feature_matrix(cleaned)
    X_train, X_test, y_train, y_test = make_split(X, y)
    return {"X_train": X_train, "X_test": X_test,
            "y_train": y_train, "y_test": y_test}


@pytest.fixture(scope="session")
def model(split):
    estimator = RandomForestClassifier(
        n_estimators=60, max_depth=8, random_state=config.RANDOM_SEED, n_jobs=1)
    estimator.fit(split["X_train"], split["y_train"])
    return estimator


@pytest.fixture(scope="session")
def explainer(model, split):
    """CredLensExplainer wired to the test doubles.

    The wrapper under test is identical to the one the app uses; only the two
    third-party explainers are substituted so these tests run anywhere.
    """
    X_train = split["X_train"]
    features = list(X_train.columns)
    background = X_train.sample(n=40, random_state=config.RANDOM_SEED)
    class_index = positive_class_index(model)

    fake_shap = FakeShapExplainer(
        make_default_probability_fn(model, features),
        background.to_numpy(dtype=float), features)
    engine = ShapEngine(fake_shap, "FakeShapExplainer(probability)",
                        features, class_index)
    return CredLensExplainer(
        model=model, feature_names=features,
        lime_explainer=FakeLimeTabularExplainer(
            X_train.to_numpy(dtype=float), features,
            categorical_features=[features.index(c)
                                  for c in config.REPAYMENT_FEATURES],
            random_state=config.RANDOM_SEED),
        shap_engine=engine, class_index=class_index,
        predict_fn=make_predict_fn(model, features),
    )


@pytest.fixture
def observation(split):
    return split["X_test"].iloc[[0]]


@pytest.fixture
def valid_values(observation):
    return {name: float(value) for name, value in observation.iloc[0].items()}
