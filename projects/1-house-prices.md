---
title: Mini project: predicting house prices
level: beginner
minutes: 45
summary: Level 1 put together. Scale the features, fit a linear model with gradient descent, and check it honestly against a baseline on data it never saw.
---

## The task

A small agency has a table of houses: floor area, number of rooms and age, with the price each one sold for. They want a model that predicts the price of the next house. You will build it with nothing but NumPy and the ideas from Level 1:

1. **Preprocessing**: put the features on the same scale, using the training data only.
2. **Gradient descent**: fit a linear model by following the gradient of the mean squared error.
3. **Honest evaluation**: split the data, and compare the model with the simplest possible guess.

Each step is checked on its own. The later steps start from a working version of the earlier ones, so a stuck step never blocks the next.

<!-- exercise: scale | Step 1: standardise with training statistics -->
Write `standardize(X_train, X_test)` that returns both matrices scaled to mean 0 and standard deviation 1 **per column**, using the mean and standard deviation of `X_train` for both. A column whose training standard deviation is 0 should be divided by 1 instead, so nothing becomes `nan`.

~~~python starter
import numpy as np

def standardize(X_train, X_test):
    raise NotImplementedError

X_train = np.array([[100.0, 3, 10], [150, 4, 5], [80, 2, 30]])
X_test = np.array([[120.0, 3, 12]])
A, B = standardize(X_train, X_test)
print(A.mean(axis=0).round(6), A.std(axis=0).round(6))
print(B)
~~~

~~~python solution
import numpy as np

def standardize(X_train, X_test):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return (X_train - mean) / std, (X_test - mean) / std

X_train = np.array([[100.0, 3, 10], [150, 4, 5], [80, 2, 30]])
X_test = np.array([[120.0, 3, 12]])
A, B = standardize(X_train, X_test)
print(A.mean(axis=0).round(6), A.std(axis=0).round(6))
print(B)
~~~

~~~python tests
import numpy as np

rng = np.random.default_rng(3)
Xtr = rng.normal([120, 3, 20], [30, 1, 10], size=(50, 3))
Xte = rng.normal([120, 3, 20], [30, 1, 10], size=(10, 3))

def test_train_is_standard():
    """the training columns have mean 0 and standard deviation 1"""
    A, _ = standardize(Xtr, Xte)
    assert approx(A.mean(axis=0), [0, 0, 0], tol=1e-9) and approx(A.std(axis=0), [1, 1, 1], tol=1e-9)

def test_test_uses_train_statistics():
    """the test rows are scaled with the training mean and standard deviation"""
    _, B = standardize(Xtr, Xte)
    assert approx(B, (Xte - Xtr.mean(axis=0)) / Xtr.std(axis=0))

def test_constant_column():
    """a constant column becomes 0 instead of nan"""
    Xc = np.column_stack([Xtr[:, 0], np.full(50, 7.0)])
    A, B = standardize(Xc, np.array([[100.0, 7.0]]))
    assert not np.isnan(A).any() and approx(A[:, 1], np.zeros(50)) and approx(B[0, 1], 0.0)

def test_inputs_unchanged():
    """the input arrays are not modified"""
    X = Xtr.copy()
    standardize(X, Xte)
    assert approx(X, Xtr)
~~~

<!-- hint: Compute `mean` and `std` with `axis=0`, then `np.where(std == 0, 1.0, std)`. -->
<!-- hint: Return `(X_train - mean) / std, (X_test - mean) / std`: broadcasting does every row at once. -->
<!-- /exercise -->

## Fitting the model

The model is $\hat y = X\mathbf w + b$. The mean squared error and its gradients are

<!-- formula: MSE gradients for a linear model with bias -->
$$\frac{\partial L}{\partial \mathbf w} = \frac{2}{n} X^\top(\hat{\mathbf y} - \mathbf y), \qquad \frac{\partial L}{\partial b} = \frac{2}{n}\sum_i (\hat y_i - y_i)$$

On standardised features one learning rate works for every weight, which is exactly why step 1 came first.

<!-- exercise: fit | Step 2: fit by gradient descent -->
Write `fit_gd(X, y, lr=0.1, steps=500)`. Start from `w = np.zeros(d)` and `b = 0.0`, apply `steps` gradient descent updates using the gradients above, and return `(w, b, losses)` where `losses` holds the MSE **before** each update (so it has `steps` entries).

~~~python starter
import numpy as np

def fit_gd(X, y, lr=0.1, steps=500):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    losses = []
    raise NotImplementedError

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 3))
y = X @ np.array([3.0, -2.0, 0.5]) + 10 + 0.1 * rng.normal(size=200)
w, b, losses = fit_gd(X, y)
print(w.round(2), round(b, 2), round(losses[-1], 4))
~~~

~~~python solution
import numpy as np

def fit_gd(X, y, lr=0.1, steps=500):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    losses = []
    for _ in range(steps):
        err = X @ w + b - y
        losses.append(float(np.mean(err ** 2)))
        w = w - lr * 2 / n * (X.T @ err)
        b = b - lr * 2 / n * err.sum()
    return w, b, losses

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 3))
y = X @ np.array([3.0, -2.0, 0.5]) + 10 + 0.1 * rng.normal(size=200)
w, b, losses = fit_gd(X, y)
print(w.round(2), round(b, 2), round(losses[-1], 4))
~~~

~~~python tests
import numpy as np

rng = np.random.default_rng(5)
X = rng.normal(size=(300, 3))
y = X @ np.array([3.0, -2.0, 0.5]) + 10 + 0.1 * rng.normal(size=300)

def test_matches_least_squares():
    """after enough steps it matches the exact least-squares fit"""
    w, b, _ = fit_gd(X, y, lr=0.1, steps=2000)
    A = np.column_stack([X, np.ones(len(X))])
    exact = np.linalg.lstsq(A, y, rcond=None)[0]
    assert approx(np.append(w, b), exact, tol=1e-4)

def test_losses_recorded():
    """losses has one entry per step and the first is the loss of w = 0, b = 0"""
    _, _, losses = fit_gd(X, y, lr=0.1, steps=7)
    assert len(losses) == 7 and approx(losses[0], np.mean(y ** 2))

def test_loss_goes_down():
    """with a sensible learning rate the loss decreases every step"""
    _, _, losses = fit_gd(X, y, lr=0.05, steps=50)
    assert all(b <= a + 1e-12 for a, b in zip(losses, losses[1:]))

def test_one_step():
    """one step from zero moves w and b by the gradient"""
    w, b, _ = fit_gd(X, y, lr=0.1, steps=1)
    assert approx(w, 0.1 * 2 / len(X) * (X.T @ y)) and approx(b, 0.1 * 2 * y.mean())
~~~

<!-- hint: Inside the loop: `err = X @ w + b - y`, record `np.mean(err ** 2)`, then update both. -->
<!-- hint: Compute both gradients from the same `err` before changing `w`, so `b` uses the old prediction. -->
<!-- /exercise -->

## Is it any good?

A test error means little on its own. Compare it with a **baseline** that ignores the features and always predicts the average training price. A model worth keeping beats the baseline clearly on data it has not seen.

<!-- exercise: report | Step 3: split, train, compare -->
Write `train_and_report(X, y, seed=0)`:

1. Shuffle with `order = np.random.default_rng(seed).permutation(len(y))`; the first 80% (rounded down, `int(0.8 * n)`) is the training set, the rest the test set.
2. Standardise with `standardize`, fit with `fit_gd(X_train, y_train, lr=0.1, steps=1000)`.
3. Return a dictionary with `"train_mse"`, `"test_mse"` and `"baseline_mse"` (the test MSE of always predicting the mean of `y_train`).

Working versions of steps 1 and 2 are already in the starter.

~~~python starter
import numpy as np

def standardize(X_train, X_test):
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return (X_train - mean) / std, (X_test - mean) / std

def fit_gd(X, y, lr=0.1, steps=500):
    n, d = X.shape
    w, b, losses = np.zeros(d), 0.0, []
    for _ in range(steps):
        err = X @ w + b - y
        losses.append(float(np.mean(err ** 2)))
        w, b = w - lr * 2 / n * (X.T @ err), b - lr * 2 / n * err.sum()
    return w, b, losses

def train_and_report(X, y, seed=0):
    raise NotImplementedError

rng = np.random.default_rng(1)
area = rng.uniform(40, 250, 300)
rooms = np.round(area / 35 + rng.normal(0, 0.7, 300))
age = rng.uniform(0, 60, 300)
X = np.column_stack([area, rooms, age])
y = 4.0 * area + 15 * rooms - 1.5 * age + 100 + rng.normal(0, 40, 300)
print(train_and_report(X, y))
~~~

~~~python solution
import numpy as np

def standardize(X_train, X_test):
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return (X_train - mean) / std, (X_test - mean) / std

def fit_gd(X, y, lr=0.1, steps=500):
    n, d = X.shape
    w, b, losses = np.zeros(d), 0.0, []
    for _ in range(steps):
        err = X @ w + b - y
        losses.append(float(np.mean(err ** 2)))
        w, b = w - lr * 2 / n * (X.T @ err), b - lr * 2 / n * err.sum()
    return w, b, losses

def train_and_report(X, y, seed=0):
    n = len(y)
    order = np.random.default_rng(seed).permutation(n)
    cut = int(0.8 * n)
    tr, te = order[:cut], order[cut:]
    Xtr, Xte = standardize(X[tr], X[te])
    w, b, _ = fit_gd(Xtr, y[tr], lr=0.1, steps=1000)
    mse = lambda A, t: float(np.mean((A @ w + b - t) ** 2))
    return {
        "train_mse": mse(Xtr, y[tr]),
        "test_mse": mse(Xte, y[te]),
        "baseline_mse": float(np.mean((y[tr].mean() - y[te]) ** 2)),
    }

rng = np.random.default_rng(1)
area = rng.uniform(40, 250, 300)
rooms = np.round(area / 35 + rng.normal(0, 0.7, 300))
age = rng.uniform(0, 60, 300)
X = np.column_stack([area, rooms, age])
y = 4.0 * area + 15 * rooms - 1.5 * age + 100 + rng.normal(0, 40, 300)
print(train_and_report(X, y))
~~~

~~~python tests
import numpy as np

rng = np.random.default_rng(11)
area = rng.uniform(40, 250, 300)
rooms = np.round(area / 35 + rng.normal(0, 0.7, 300))
age = rng.uniform(0, 60, 300)
X = np.column_stack([area, rooms, age])
y = 4.0 * area + 15 * rooms - 1.5 * age + 100 + rng.normal(0, 40, 300)

def expected(seed):
    order = np.random.default_rng(seed).permutation(300)
    tr, te = order[:240], order[240:]
    m, s = X[tr].mean(axis=0), X[tr].std(axis=0)
    A = np.column_stack([(X[tr] - m) / s, np.ones(240)])
    coef = np.linalg.lstsq(A, y[tr], rcond=None)[0]
    B = np.column_stack([(X[te] - m) / s, np.ones(60)])
    return float(np.mean((B @ coef - y[te]) ** 2)), float(np.mean((y[tr].mean() - y[te]) ** 2))

def test_keys():
    """returns train_mse, test_mse and baseline_mse"""
    r = train_and_report(X, y)
    assert set(r) == {"train_mse", "test_mse", "baseline_mse"}

def test_split_and_test_error():
    """uses the 80/20 split from the seed: the test error matches the exact fit on that split"""
    r = train_and_report(X, y, seed=4)
    test_mse, _ = expected(4)
    assert approx(r["test_mse"], test_mse, tol=1e-3)

def test_baseline():
    """the baseline predicts the training mean"""
    r = train_and_report(X, y, seed=2)
    assert approx(r["baseline_mse"], expected(2)[1])

def test_beats_baseline():
    """the model is far better than the baseline on unseen data"""
    r = train_and_report(X, y, seed=0)
    assert r["test_mse"] < 0.2 * r["baseline_mse"]
~~~

<!-- hint: `tr, te = order[:cut], order[cut:]`, then `Xtr, Xte = standardize(X[tr], X[te])`. -->
<!-- hint: The baseline error is `np.mean((y[tr].mean() - y[te]) ** 2)`. -->
<!-- /exercise -->

## What you built

A complete, honest regression pipeline: scaling fitted on the training data only, a model trained by gradient descent, and a test score that means something because it is compared with a baseline. Every model in Level 2 follows the same three steps; only the middle one changes.

<!-- quiz -->
1. Why are the test features scaled with the training mean and standard deviation?
   - [x] The test set stands for future data, whose statistics you do not know when training
   - [ ] It is faster
   - [ ] The test set is too small to have a mean
   > Using test statistics leaks information from the data you are supposed to judge the model on.
2. The model's test MSE is 900 and the baseline's is 950. What does that say?
   - [ ] The model is good, because 900 is less than 950
   - [x] The features add very little; the model is barely better than guessing the average
   - [ ] The baseline is broken
   > A useful model beats the baseline by a wide margin, not by a few percent.
3. Why does standardising help gradient descent here?
   - [x] With features on the same scale, one learning rate suits every weight
   - [ ] It removes the noise from the data
   - [ ] It makes the loss function linear
   > On unscaled data, floor area in square metres would need a far smaller step than the number of rooms, so the steep direction diverges while the flat one barely moves.
<!-- /quiz -->
