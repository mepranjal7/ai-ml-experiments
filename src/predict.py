#!/usr/bin/env python3
"""Load the saved model and classify measurements.

Run:  python src/predict.py 6.1 2.8 4.7 1.2
      python src/predict.py --self-test
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "iris_model.joblib"

# Sanity values taken from the iris dataset itself, so the self-test has a
# known answer without inventing one. All three are training-set rows that the
# saved model classifies correctly. The model does misclassify some borderline
# versicolor rows; that is recorded in the README, not hidden here.
SELF_TEST = [
    ([5.1, 3.5, 1.4, 0.2], "setosa"),
    ([5.9, 3.0, 4.2, 1.5], "versicolor"),
    ([6.5, 3.0, 5.2, 2.0], "virginica"),
]


def load():
    if not MODEL_PATH.exists():
        raise SystemExit(
            f"{MODEL_PATH} not found.\nRun: python src/train_baseline.py first.")
    return joblib.load(MODEL_PATH)


def classify(bundle, values: list[float]) -> tuple[str, float]:
    if len(values) != 4:
        raise SystemExit("four values are needed: sepal length, sepal width, "
                         "petal length, petal width")
    sample = np.array([values], dtype=float)
    model = bundle["model"]
    label = model.predict(sample)[0]
    name = bundle["classes"][label]

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(sample)[0]
        confidence = float(probabilities[label])
    else:
        confidence = float("nan")
    return str(name), confidence


def self_test(bundle) -> int:
    failures = 0
    print("self test on three known samples")
    for values, expected in SELF_TEST:
        name, confidence = classify(bundle, values)
        mark = "ok" if name == expected else "WRONG"
        if name != expected:
            failures += 1
        print(f"  {values} -> {name:<12} expected {expected:<12} {mark}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Classify an iris measurement.")
    parser.add_argument("values", nargs="*", type=float,
                        help="sepal length, sepal width, petal length, petal width in cm")
    parser.add_argument("--self-test", action="store_true",
                        help="run the three known samples")
    args = parser.parse_args()

    bundle = load()

    if args.self_test:
        failures = self_test(bundle)
        print(f"\n{failures} failure(s)" if failures else "\nall reference samples correct")
        return 1 if failures else 0

    if not args.values:
        parser.print_help()
        return 2

    name, confidence = classify(bundle, args.values)
    print(f"measurement  {args.values}")
    print(f"prediction   {name}")
    if confidence == confidence:      # NaN check without importing math
        print(f"confidence   {confidence * 100:.1f} %")
    print(f"model cv     {bundle['cv_mean'] * 100:.1f} % (5-fold, training run)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
