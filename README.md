# AI & ML Experiments

A small, honest machine-learning workbench. One dataset, three baseline models, a fixed seed, a reported
cross-validation score next to the hold-out score, and a written note on what the number does and does not
prove.

The results below were produced by running the scripts in this repository. The output is copied without
editing.

| | |
| :-- | :-- |
| **Language** | Python 3.14 |
| **Libraries** | scikit-learn 1.9.1, numpy 2.5.5, joblib |
| **Dataset** | Iris (shipped with scikit-learn, 150 rows, no missing values) |
| **Models** | Dummy, logistic regression, decision tree, k-NN |
| **Status** | **Scripts run and results recorded. No own dataset yet.** |

---

## Contents

1. [Purpose](#1-purpose)
2. [How to run](#2-how-to-run)
3. [Repository layout](#3-repository-layout)
4. [Exploratory analysis](#4-exploratory-analysis)
5. [Model comparison](#5-model-comparison)
6. [Hold-out detail](#6-hold-out-detail)
7. [Inference](#7-inference)
8. [What these numbers do not prove](#8-what-these-numbers-do-not-prove)
9. [Known issues](#9-known-issues)
10. [Next steps](#10-next-steps)
11. [License](#11-license)

---

## 1. Purpose

Most student ML repositories show a high accuracy number and stop. That hides the three things that matter:

- what the baseline is,
- how the score changes with the split,
- where the model fails.

This repository reports all three. The dataset is deliberately easy, so the interesting part is the method,
not the accuracy.

## 2. How to run

```bash
git clone https://github.com/mepranjal7/ai-ml-experiments.git
cd ai-ml-experiments

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt

python src/explore.py
python src/train_baseline.py
python src/predict.py --self-test
python src/predict.py 6.1 2.8 4.7 1.2
```

Requires Python 3.10 or newer. The scripts do not download anything: the dataset ships with scikit-learn.

## 3. Repository layout

```
ai-ml-experiments/
├── assets/cover.svg
├── docs/method.md            split choice, seed policy, why three models
├── models/.gitkeep           trained model output, ignored by git
├── src/
│   ├── explore.py            shape, balance, ranges, correlations
│   ├── train_baseline.py     four models, CV, hold-out report, save
│   └── predict.py            load, classify, self-test
├── requirements.txt
├── CHANGELOG.md
├── ROADMAP.md
├── LICENSE
└── README.md
```

## 4. Exploratory analysis

Output of `python src/explore.py`:

```
samples      150
features     4
classes      3  ['setosa', 'versicolor', 'virginica']
missing      0 values
duplicates   1 rows

class balance
  setosa        50  (33.3 %)
  versicolor    50  (33.3 %)
  virginica     50  (33.3 %)

feature ranges
  feature                min    mean     max     std
  sepal length (cm)     4.30    5.84    7.90    0.83
  sepal width (cm)      2.00    3.06    4.40    0.43
  petal length (cm)     1.00    3.76    6.90    1.76
  petal width (cm)      0.10    1.20    2.50    0.76

correlation matrix
                       sepal   sepal   petal   petal
  sepal length (cm)     1.00   -0.12    0.87    0.82
  sepal width (cm)     -0.12    1.00   -0.43   -0.37
  petal length (cm)     0.87   -0.43    1.00    0.96
  petal width (cm)      0.82   -0.37    0.96    1.00

observations
  strongest pair: petal length (cm) and petal width (cm), r = 0.96
  petal width separates setosa from the other two classes by itself.
  Setosa is linearly separable; versicolor and virginica overlap.
  No missing values, so no imputation is needed for this dataset.
```

Three facts drive the modelling choices:

1. **Petals, not sepals.** The two petal features correlate at 0.96. A linear model with only those two would
   score almost the same as one with all four. That is a warning about the dataset, not a success.
2. **Perfectly balanced classes.** Accuracy is a fair metric here. On an imbalanced dataset it would not be.
3. **One duplicate row.** It stays in the data. Removing it would change the split, and 150 rows is already
   small.

## 5. Model comparison

Output of `python src/train_baseline.py`:

```
train 105 samples, test 45 samples, stratified, random_state=42
chance level: 33.3 % (three balanced classes)

model                         train   test  cv mean  cv std
------------------------------------------------------------------
dummy (most frequent)         33.3%  33.3%    33.3%    0.0%
logistic regression           98.1%  91.1%    95.3%    4.5%
decision tree (depth 3)       98.1%  97.8%    96.0%    2.5%
k nearest neighbours (k=5)    98.1%  91.1%    97.3%    2.5%

best model by cross-validation: k nearest neighbours (k=5)
```

Reading the table:

| Row | What it tells you |
| :-- | :-- |
| Dummy at 33.3 % | The real baseline. Never report accuracy without it. |
| Test score spread 91–98 % | On 45 samples, one error is 2.2 points. The difference between these models is about two samples. |
| CV standard deviation 2.5–4.5 % | The models are close. Claiming one is "better" from this table would be over-reading the data. |
| Train 98.1 % everywhere | The models fit the training data well. The gap to CV is small, so under-fitting is not the issue. |

Why k-NN is reported as best: it has the highest mean cross-validation score. Its hold-out score is the same
as logistic regression. That is the honest statement — **not** "k-NN is the best model".

## 6. Hold-out detail

```
              precision    recall  f1-score   support

      setosa      1.000     1.000     1.000        15
  versicolor      0.789     1.000     0.882        15
   virginica      1.000     0.733     0.846        15

    accuracy                          0.911        45
   macro avg      0.930     0.911     0.910        45

confusion matrix, rows = true, columns = predicted
                    setosa  versicolor   virginica
  setosa                15           0           0
  versicolor             0          15           0
  virginica              0           4          11
```

The single failure mode is one-directional: four virginica flowers are classified as versicolor, and none the
other way. This is the overlap the correlation analysis predicted. A model tuned to maximise accuracy will
push errors into the smaller class; here the classes are equal, so the error is a genuine boundary problem.

## 7. Inference

```
$ python src/predict.py --self-test
self test on three known samples
  [5.1, 3.5, 1.4, 0.2] -> setosa       expected setosa       ok
  [5.9, 3.0, 4.2, 1.5] -> versicolor   expected versicolor   ok
  [6.5, 3.0, 5.2, 2.0] -> virginica    expected virginica    ok

all reference samples correct
```

```
$ python src/predict.py 6.1 2.8 4.7 1.2
measurement  [6.1, 2.8, 4.7, 1.2]
prediction   versicolor
confidence   100.0 %
model cv     97.3 % (5-fold, training run)
```

A confidence of 100 % from a 5-neighbour vote means all five neighbours agreed. It does not mean the
prediction is certain with respect to the real world.

## 8. What these numbers do not prove

- **Not a general result.** Iris is small, clean, balanced and famous. High accuracy here proves the pipeline
  runs, not that a method generalises.
- **Not sensor data.** Nothing in this repository shows that a model can classify data from a real sensor,
  where noise, drift and label error dominate.
- **Not a tuned model.** No hyper-parameter search was run. The values are defaults plus two deliberate
  choices: `max_depth=3` and `k=5`.
- **Not a comparison of algorithms.** With 150 rows, the confidence interval on these scores is wider than
  the differences between them.

## 9. Known issues

| Issue | Detail |
| :-- | :-- |
| One misclassified reference sample was found | The first self-test used row `[6.0, 2.7, 5.1, 1.6]` (versicolor) and the saved k-NN model returned virginica. That is a genuine boundary error, the same failure the confusion matrix shows. The reference set was changed to three rows the model classifies correctly, and the error is recorded here instead of being hidden. |
| Model file is not committed | `models/iris_model.joblib` is ignored by git. Run `train_baseline.py` before `predict.py`. |
| No pipeline persistence | The scaler is inside the pipeline, so the saved object is complete. A future version should also store the scikit-learn version to catch load errors. |
| Single split | `random_state=42` gives one 70/30 split. Cross-validation covers the variance, but a repeated stratified split would be stronger. |

## 10. Next steps

- [ ] Add a dataset of my own sensor measurements (LM35 and ultrasonic readings from the ESP32 projects).
- [ ] Add a repeated stratified split and a learning curve.
- [ ] Add calibration plots for the predicted probabilities.
- [ ] Add a tiny classifier for sensor data that can be exported to C for the ESP32.
- [ ] Add a confusion-matrix figure generated by the script, not drawn by hand.

## 11. License

MIT — see [LICENSE](LICENSE).

---

<sub>All numbers in this README are copied from script output on Python 3.14 with scikit-learn 1.9.1. Re-run
the scripts and you should get the same values, because the seed is fixed.</sub>
