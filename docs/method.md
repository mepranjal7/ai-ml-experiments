# Method

Why the scripts are written the way they are.

## One seed, used everywhere

`RANDOM_STATE = 42` is passed to the split, the cross-validation folds and every model that takes a seed.
Without that, two runs of the same code give different numbers, and no result can be checked.

## 70/30 stratified split

150 rows → 105 train, 45 test.

- 70/30 keeps enough rows in the test set to see individual errors. A 90/10 split would leave 15 test rows,
  where one error is 6.7 percentage points — too coarse to read.
- Stratified, so each class appears 15 times in the test set. A random split can put 12 of one class in test
  and 18 in train, which makes the score depend on luck.
- The test set is used once. Model selection uses cross-validation on the training data, not the test set.
  Looking at the test score to choose a model turns it into a training signal.

## Why cross-validation as well

A single hold-out score on 45 rows is noisy. Five-fold cross-validation on the whole set uses every row for
validation exactly once and reports a mean and a standard deviation. The standard deviation is the important
number: a model at 95.3 % ± 4.5 % is not clearly better than one at 96.0 % ± 2.5 %.

## Why a dummy classifier

`DummyClassifier(strategy="most_frequent")` predicts the commonest class every time. It scores 33.3 % here.
Any model that cannot beat the dummy has learned nothing. Reporting accuracy without the dummy is common and
misleading.

## Why these three models

| Model | Why it is here |
| :-- | :-- |
| Logistic regression | Linear baseline. If a linear model already scores well, a complex model needs a reason. |
| Decision tree, depth 3 | Shows a non-linear boundary. The depth limit prevents a tree that memorises the data. |
| k-NN, k=5 | No training phase, so it makes the cost of the scaler obvious. Distance-based models need scaled features. |

The scaler sits inside a `Pipeline`, so fitting happens on the training fold only. Scaling before the split
leaks test statistics into training and inflates the score.

## What is deliberately missing

- **No hyper-parameter grid search.** With 150 rows, a search mostly fits noise. The next version should use
  nested cross-validation if a search is added.
- **No deep learning.** Four features and 150 rows do not justify it.
- **No accuracy in the README that was not printed by a script.** Every number is copied from output.

## Reproducing

```bash
python src/train_baseline.py
```

Expect the same table, because the seed is fixed. If a library update changes a default, the numbers may
move; the printed library versions belong in the report when that happens.
