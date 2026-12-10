#!/usr/bin/env python3
"""Train three baseline classifiers on iris and report honest metrics.

The split is fixed with random_state=42 so the numbers are reproducible.
Cross-validation is reported next to the hold-out score, because a single
split on 150 samples is noisy.

Run:  python src/train_baseline.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "iris_model.joblib"


def build_models() -> dict[str, object]:
    return {
        "dummy (most frequent)": DummyClassifier(strategy="most_frequent"),
        "logistic regression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=200, random_state=RANDOM_STATE)),
        ]),
        "decision tree (depth 3)": DecisionTreeClassifier(
            max_depth=3, random_state=RANDOM_STATE),
        "k nearest neighbours (k=5)": Pipeline([
            ("scale", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]),
    }


def main() -> None:
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y)

    print("=" * 66)
    print("iris: baseline comparison")
    print("=" * 66)
    print(f"train {len(X_train)} samples, test {len(X_test)} samples, "
          f"stratified, random_state={RANDOM_STATE}")
    print(f"chance level: {1 / 3 * 100:.1f} % (three balanced classes)")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}

    print(f"\n{'model':<28}{'train':>7}{'test':>7}{'cv mean':>9}{'cv std':>8}")
    print("-" * 66)

    for name, model in build_models().items():
        model.fit(X_train, y_train)
        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
        results[name] = {
            "model": model,
            "train": train_score,
            "test": test_score,
            "cv": cv_scores,
        }
        print(f"{name:<28}{train_score * 100:6.1f}%{test_score * 100:6.1f}%"
              f"{cv_scores.mean() * 100:8.1f}%{cv_scores.std() * 100:7.1f}%")

    # Detailed report for the best non-dummy model.
    best_name = max(
        (n for n in results if not n.startswith("dummy")),
        key=lambda n: results[n]["cv"].mean(),
    )
    best = results[best_name]
    print(f"\nbest model by cross-validation: {best_name}")

    predictions = best["model"].predict(X_test)
    print("\nclassification report on the hold-out set")
    print(classification_report(y_test, predictions, target_names=iris.target_names,
                                digits=3, zero_division=0))

    print("confusion matrix, rows = true, columns = predicted")
    matrix = confusion_matrix(y_test, predictions)
    print(f"  {'':<12}" + "".join(f"{n[:10]:>12}" for n in iris.target_names))
    for i, name in enumerate(iris.target_names):
        row = "".join(f"{v:12d}" for v in matrix[i])
        print(f"  {name:<12}{row}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best["model"], "features": iris.feature_names,
                 "classes": iris.target_names, "cv_mean": float(best["cv"].mean())},
                MODEL_PATH)
    print(f"\nsaved {MODEL_PATH.relative_to(MODEL_PATH.parents[2])}")

    print("\nwhat this shows")
    print("  The dataset is small and clean. Every reasonable model scores high.")
    print("  A high score here does not show that the method works on real sensor")
    print("  data, where features are noisy and classes are not balanced.")
    print("  The dummy row is the number to beat, not zero.")
    print(f"  The gap between train and cv is the useful signal: "
          f"{best['train'] * 100:.1f} % vs {best['cv'].mean() * 100:.1f} %.")
    print(f"  Test set size is {len(X_test)} samples, so one error is "
          f"{100 / len(X_test):.1f} percentage points.")


if __name__ == "__main__":
    main()
