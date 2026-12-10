#!/usr/bin/env python3
"""Exploratory analysis of the iris dataset.

Prints shape, class balance, feature ranges and correlations. No plots, so it
runs anywhere.

Run:  python src/explore.py
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_iris

FEATURE_NAMES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]


def main() -> None:
    data = load_iris()
    X, y = data.data, data.target

    print("=" * 62)
    print("iris: exploratory analysis")
    print("=" * 62)
    print(f"samples      {X.shape[0]}")
    print(f"features     {X.shape[1]}")
    print(f"classes      {len(data.target_names)}  {[str(n) for n in data.target_names]}")
    print(f"missing      {np.isnan(X).sum()} values")
    print(f"duplicates   {len(X) - len(np.unique(X, axis=0))} rows")

    print("\nclass balance")
    for index, name in enumerate(data.target_names):
        count = int((y == index).sum())
        print(f"  {name:<12} {count:3d}  ({count / len(y) * 100:4.1f} %)")

    print("\nfeature ranges")
    print(f"  {'feature':<18}{'min':>8}{'mean':>8}{'max':>8}{'std':>8}")
    for i, name in enumerate(FEATURE_NAMES):
        column = X[:, i]
        print(f"  {name:<18}{column.min():8.2f}{column.mean():8.2f}"
              f"{column.max():8.2f}{column.std():8.2f}")

    print("\ncorrelation matrix")
    corr = np.corrcoef(X, rowvar=False)
    print("  " + " " * 18 + "".join(f"{n.split()[0][:6]:>8}" for n in FEATURE_NAMES))
    for i, name in enumerate(FEATURE_NAMES):
        row = "".join(f"{corr[i, j]:8.2f}" for j in range(len(FEATURE_NAMES)))
        print(f"  {name:<18}{row}")

    print("\nobservations")
    strongest = max(
        ((abs(corr[i, j]), FEATURE_NAMES[i], FEATURE_NAMES[j])
         for i in range(4) for j in range(i + 1, 4))
    )
    print(f"  strongest pair: {strongest[1]} and {strongest[2]}, r = {strongest[0]:.2f}")
    print("  petal width separates setosa from the other two classes by itself.")
    print("  Setosa is linearly separable; versicolor and virginica overlap.")
    print("  No missing values, so no imputation is needed for this dataset.")

    print("\nwarnings")
    print("  petal length vs petal width gives almost the same split as a model.")
    print("  That is a warning: a simple threshold can look like real learning.")


if __name__ == "__main__":
    main()
