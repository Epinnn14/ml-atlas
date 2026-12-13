---
title: Mini project: a neural network from scratch
level: advanced
minutes: 60
summary: Level 3 put together. Build a two-layer network in NumPy, derive its gradients and check them numerically, then train it with Adam on data no straight line can separate.
---

## The task

Two kinds of points lie in interleaving half-moons. No straight line separates them, so logistic regression fails, but a small neural network can bend its boundary around them. You will write every part yourself:

1. **Forward pass**: initialise the weights and compute the network's predicted probabilities.
2. **Backward pass**: the gradients of the loss, checked against numerical gradients.
3. **Training**: Adam, mini-batches, and a loss curve that goes down.

The network is $\mathbf h = \text{ReLU}(X W_1 + \mathbf b_1)$, $\hat{\mathbf p} = \sigma(\mathbf h W_2 + b_2)$, trained on the mean binary cross-entropy. The later steps start from working versions of the earlier ones.

<!-- exercise: forward | Step 1: initialise and run forward -->
Write `init_params(d, hidden, seed=0)` returning a dictionary with `"W1"` of shape `(d, hidden)` drawn from a normal distribution with standard deviation $\sqrt{2/d}$ (He initialisation, `rng = np.random.default_rng(seed)`, then `rng.normal(0, np.sqrt(2 / d), (d, hidden))`), `"b1"` zeros of shape `(hidden,)`, `"W2"` from `rng.normal(0, np.sqrt(2 / hidden), (hidden,))` and `"b2"` equal to `0.0`.

Then write `forward(params, X)` returning `(p, cache)`, where `p` holds one probability per row and `cache` is a dictionary with at least `"X"`, `"z1"` (before ReLU) and `"h"` (after).

~~~python starter
import numpy as np

def init_params(d, hidden, seed=0):
    raise NotImplementedError

def forward(params, X):
    raise NotImplementedError

params = init_params(2, 16)
p, cache = forward(params, np.array([[0.0, 1.0], [1.0, -0.5]]))
print({k: np.shape(v) for k, v in params.items()}, p)
~~~

~~~python solution
import numpy as np

def init_params(d, hidden, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, np.sqrt(2 / d), (d, hidden)),
        "b1": np.zeros(hidden),
        "W2": rng.normal(0, np.sqrt(2 / hidden), (hidden,)),
        "b2": 0.0,
    }

def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]
    h = np.maximum(z1, 0)
    z2 = h @ params["W2"] + params["b2"]
    p = 1 / (1 + np.exp(-z2))
    return p, {"X": X, "z1": z1, "h": h, "p": p}

params = init_params(2, 16)
p, cache = forward(params, np.array([[0.0, 1.0], [1.0, -0.5]]))
print({k: np.shape(v) for k, v in params.items()}, p)
~~~

~~~python tests
import numpy as np

def test_shapes():
    """weights and biases have the right shapes, biases start at 0"""
    P = init_params(3, 8)
    assert P["W1"].shape == (3, 8) and P["b1"].shape == (8,) and P["W2"].shape == (8,)
    assert not P["b1"].any() and P["b2"] == 0

def test_he_scale():
    """W1 is drawn with standard deviation sqrt(2 / d)"""
    P = init_params(50, 400, seed=1)
    assert abs(P["W1"].std() - np.sqrt(2 / 50)) < 0.01

def test_seeded():
    """the same seed gives the same weights"""
    assert approx(init_params(2, 4, seed=5)["W1"], init_params(2, 4, seed=5)["W1"])

def test_forward_values():
    """forward computes sigmoid(relu(X W1 + b1) W2 + b2)"""
    P = {"W1": np.array([[1.0, -1.0], [0.5, 2.0]]), "b1": np.array([0.0, -1.0]), "W2": np.array([2.0, -1.0]), "b2": 0.5}
    X = np.array([[1.0, 1.0], [-1.0, 0.0]])
    p, cache = forward(P, X)
    h = np.maximum(X @ P["W1"] + P["b1"], 0)
    assert approx(p, 1 / (1 + np.exp(-(h @ P["W2"] + 0.5)))) and approx(cache["h"], h)
    assert approx(cache["z1"], X @ P["W1"] + P["b1"])
~~~

<!-- hint: `z1 = X @ W1 + b1`, `h = np.maximum(z1, 0)`, then `z2 = h @ W2 + b2` and the sigmoid. -->
<!-- /exercise -->

## The gradients

With $\hat p = \sigma(z_2)$ and the mean cross-entropy over $n$ rows, the sigmoid and the log cancel and the error signal at the output is simply $\hat p - y$:

<!-- formula: Backpropagation through a two-layer network -->
$$\delta_2 = \frac{\hat{\mathbf p} - \mathbf y}{n}, \quad \nabla W_2 = H^\top \delta_2, \quad \delta_1 = (\delta_2 W_2^\top) \odot \mathbb 1[Z_1 > 0], \quad \nabla W_1 = X^\top \delta_1$$

and each bias gradient is the sum of its $\delta$ over the rows. A numerical check, nudging one weight by a tiny $\varepsilon$ and watching the loss, catches almost every mistake here.

<!-- exercise: backward | Step 2: backpropagation -->
Write `loss(p, y)`, the mean binary cross-entropy (clip `p` to `[1e-12, 1 - 1e-12]` first), and `backward(params, cache, y)` returning a dictionary of gradients with the same keys and shapes as `params`. `forward` from step 1 is in the starter.

~~~python starter
import numpy as np

def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]
    h = np.maximum(z1, 0)
    p = 1 / (1 + np.exp(-(h @ params["W2"] + params["b2"])))
    return p, {"X": X, "z1": z1, "h": h, "p": p}

def loss(p, y):
    raise NotImplementedError

def backward(params, cache, y):
    raise NotImplementedError

rng = np.random.default_rng(0)
params = {"W1": rng.normal(size=(2, 4)), "b1": np.zeros(4), "W2": rng.normal(size=4), "b2": 0.0}
X, y = rng.normal(size=(5, 2)), np.array([0, 1, 1, 0, 1])
p, cache = forward(params, X)
print(loss(p, y), {k: np.shape(v) for k, v in backward(params, cache, y).items()})
~~~

~~~python solution
import numpy as np

def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]
    h = np.maximum(z1, 0)
    p = 1 / (1 + np.exp(-(h @ params["W2"] + params["b2"])))
    return p, {"X": X, "z1": z1, "h": h, "p": p}

def loss(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

def backward(params, cache, y):
    n = len(y)
    d2 = (cache["p"] - y) / n
    d1 = np.outer(d2, params["W2"]) * (cache["z1"] > 0)
    return {
        "W1": cache["X"].T @ d1,
        "b1": d1.sum(axis=0),
        "W2": cache["h"].T @ d2,
        "b2": float(d2.sum()),
    }

rng = np.random.default_rng(0)
params = {"W1": rng.normal(size=(2, 4)), "b1": np.zeros(4), "W2": rng.normal(size=4), "b2": 0.0}
X, y = rng.normal(size=(5, 2)), np.array([0, 1, 1, 0, 1])
p, cache = forward(params, X)
print(loss(p, y), {k: np.shape(v) for k, v in backward(params, cache, y).items()})
~~~

~~~python tests
import numpy as np

rng = np.random.default_rng(2)
P = {"W1": rng.normal(size=(2, 5)), "b1": rng.normal(size=5) * 0.1, "W2": rng.normal(size=5), "b2": 0.2}
X, y = rng.normal(size=(8, 2)), rng.integers(0, 2, 8)

def numeric(name, eps=1e-6):
    base = {k: np.array(v, dtype=float) for k, v in P.items()}
    g = np.zeros_like(base[name])
    it = np.nditer(g, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        hi = {k: v.copy() for k, v in base.items()}; hi[name][i] += eps
        lo = {k: v.copy() for k, v in base.items()}; lo[name][i] -= eps
        g[i] = (loss(forward(hi, X)[0], y) - loss(forward(lo, X)[0], y)) / (2 * eps)
    return g

def test_loss():
    """loss is the mean binary cross-entropy"""
    assert approx(loss(np.array([0.9, 0.2]), np.array([1, 0])), -(np.log(0.9) + np.log(0.8)) / 2)

def test_loss_clipped():
    """a probability of exactly 0 or 1 does not give inf"""
    assert np.isfinite(loss(np.array([0.0, 1.0]), np.array([1, 0])))

def test_shapes():
    """gradients have the same keys and shapes as the parameters"""
    G = backward(P, forward(P, X)[1], y)
    assert set(G) == set(P) and all(np.shape(G[k]) == np.shape(P[k]) for k in P)

def test_matches_numerical_gradients():
    """every gradient matches a numerical estimate"""
    G = backward(P, forward(P, X)[1], y)
    for k in P:
        assert approx(G[k], numeric(k), tol=1e-5), k
~~~

<!-- hint: `d2 = (p - y) / n` has one value per row; `np.outer(d2, W2)` spreads it back to the hidden units. -->
<!-- hint: Multiply by `(z1 > 0)` to let the gradient through only where ReLU was active. -->
<!-- /exercise -->

## Training with Adam

Adam keeps a running mean of each gradient ($m$) and of its square ($v$), corrects both for starting at zero, and scales each step by $1/\sqrt{\hat v}$:

<!-- formula: The Adam update -->
$$m \leftarrow \beta_1 m + (1-\beta_1) g, \quad v \leftarrow \beta_2 v + (1-\beta_2) g^2, \quad \theta \leftarrow \theta - \eta \frac{m / (1-\beta_1^t)}{\sqrt{v / (1-\beta_2^t)} + \varepsilon}$$

<!-- exercise: train | Step 3: train with Adam -->
Write `train(X, y, hidden=16, epochs=200, lr=0.01, batch_size=32, seed=0)` that returns `(params, losses)`:

1. `params = init_params(X.shape[1], hidden, seed)` and `rng = np.random.default_rng(seed)`; Adam state `m` and `v` start at zero for every parameter, with $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\varepsilon = 10^{-8}$ and a step counter `t` that grows by 1 per update.
2. Every epoch, shuffle with `rng.permutation(n)` and update on consecutive mini-batches of `batch_size`.
3. After every epoch, append the loss on the **whole** training set to `losses`.

Steps 1 and 2 are in the starter.

~~~python starter
import numpy as np

def init_params(d, hidden, seed=0):
    rng = np.random.default_rng(seed)
    return {"W1": rng.normal(0, np.sqrt(2 / d), (d, hidden)), "b1": np.zeros(hidden),
            "W2": rng.normal(0, np.sqrt(2 / hidden), (hidden,)), "b2": 0.0}

def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]
    h = np.maximum(z1, 0)
    p = 1 / (1 + np.exp(-(h @ params["W2"] + params["b2"])))
    return p, {"X": X, "z1": z1, "h": h, "p": p}

def loss(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

def backward(params, cache, y):
    d2 = (cache["p"] - y) / len(y)
    d1 = np.outer(d2, params["W2"]) * (cache["z1"] > 0)
    return {"W1": cache["X"].T @ d1, "b1": d1.sum(axis=0), "W2": cache["h"].T @ d2, "b2": float(d2.sum())}

def train(X, y, hidden=16, epochs=200, lr=0.01, batch_size=32, seed=0):
    raise NotImplementedError

def moons(n, noise, seed):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, np.pi, n)
    y = rng.integers(0, 2, n)
    X = np.where(y[:, None] == 0, np.column_stack([np.cos(t), np.sin(t)]), np.column_stack([1 - np.cos(t), 0.5 - np.sin(t)]))
    return X + rng.normal(0, noise, X.shape), y

X, y = moons(400, 0.1, 0)
params, losses = train(X, y)
acc = np.mean((forward(params, X)[0] > 0.5) == y)
print(round(losses[0], 3), round(losses[-1], 3), acc)
~~~

~~~python solution
import numpy as np

def init_params(d, hidden, seed=0):
    rng = np.random.default_rng(seed)
    return {"W1": rng.normal(0, np.sqrt(2 / d), (d, hidden)), "b1": np.zeros(hidden),
            "W2": rng.normal(0, np.sqrt(2 / hidden), (hidden,)), "b2": 0.0}

def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]
    h = np.maximum(z1, 0)
    p = 1 / (1 + np.exp(-(h @ params["W2"] + params["b2"])))
    return p, {"X": X, "z1": z1, "h": h, "p": p}

def loss(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

def backward(params, cache, y):
    d2 = (cache["p"] - y) / len(y)
    d1 = np.outer(d2, params["W2"]) * (cache["z1"] > 0)
    return {"W1": cache["X"].T @ d1, "b1": d1.sum(axis=0), "W2": cache["h"].T @ d2, "b2": float(d2.sum())}

def train(X, y, hidden=16, epochs=200, lr=0.01, batch_size=32, seed=0):
    n = len(y)
    params = init_params(X.shape[1], hidden, seed)
    rng = np.random.default_rng(seed)
    m = {k: np.zeros_like(np.asarray(v, dtype=float)) for k, v in params.items()}
    v = {k: np.zeros_like(np.asarray(p, dtype=float)) for k, p in params.items()}
    b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
    losses = []
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            _, cache = forward(params, X[idx])
            g = backward(params, cache, y[idx])
            t += 1
            for k in params:
                m[k] = b1 * m[k] + (1 - b1) * g[k]
                v[k] = b2 * v[k] + (1 - b2) * g[k] ** 2
                mh, vh = m[k] / (1 - b1 ** t), v[k] / (1 - b2 ** t)
                params[k] = params[k] - lr * mh / (np.sqrt(vh) + eps)
        losses.append(loss(forward(params, X)[0], y))
    return params, losses

def moons(n, noise, seed):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, np.pi, n)
    y = rng.integers(0, 2, n)
    X = np.where(y[:, None] == 0, np.column_stack([np.cos(t), np.sin(t)]), np.column_stack([1 - np.cos(t), 0.5 - np.sin(t)]))
    return X + rng.normal(0, noise, X.shape), y

X, y = moons(400, 0.1, 0)
params, losses = train(X, y)
acc = np.mean((forward(params, X)[0] > 0.5) == y)
print(round(losses[0], 3), round(losses[-1], 3), acc)
~~~

~~~python tests
import numpy as np

def moons(n, noise, seed):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, np.pi, n)
    y = rng.integers(0, 2, n)
    X = np.where(y[:, None] == 0, np.column_stack([np.cos(t), np.sin(t)]), np.column_stack([1 - np.cos(t), 0.5 - np.sin(t)]))
    return X + rng.normal(0, noise, X.shape), y

X, y = moons(300, 0.1, 4)
Xt, yt = moons(300, 0.1, 5)

def test_losses_per_epoch():
    """one loss per epoch, measured on the whole training set"""
    params, losses = train(X, y, epochs=5)
    assert len(losses) == 5 and approx(losses[-1], loss(forward(params, X)[0], y))

def test_loss_falls():
    """the loss after training is far below the loss after one epoch"""
    _, losses = train(X, y, epochs=150)
    assert losses[-1] < 0.4 * losses[0]

def test_separates_the_moons():
    """the trained network classifies new points from the moons almost perfectly"""
    params, _ = train(X, y, epochs=200)
    assert np.mean((forward(params, Xt)[0] > 0.5) == yt) > 0.95

def test_first_adam_step():
    """the very first Adam step moves every weight by about lr against the sign of its gradient"""
    P0 = init_params(2, 16, 0)
    order = np.random.default_rng(0).permutation(len(y))
    idx = order[:len(y)]
    _, cache = forward(P0, X[idx])
    g = backward(P0, cache, y[idx])
    P1, _ = train(X, y, epochs=1, batch_size=len(y), lr=0.01)
    moved = P1["W2"] - P0["W2"]
    assert approx(moved, -0.01 * np.sign(g["W2"]), tol=1e-4)
~~~

<!-- hint: Keep `m` and `v` as dictionaries with the same keys as `params`, and increase `t` once per mini-batch, before the bias correction. -->
<!-- hint: Record the loss with `loss(forward(params, X)[0], y)` after the inner loop, not per batch. -->
<!-- /exercise -->

## What you built

A neural network with no library doing the thinking: forward pass, backpropagation verified against numerical gradients, and Adam. PyTorch's `loss.backward()` and `optim.Adam` do exactly this, for networks with billions of weights instead of a few dozen.

<!-- quiz -->
1. Why does the output error simplify to p̂ − y?
   - [x] The derivative of the cross-entropy and the derivative of the sigmoid cancel
   - [ ] Because ReLU is linear
   - [ ] It is an approximation
   > Pairing a sigmoid output with cross-entropy is chosen precisely because the gradient becomes this simple and does not vanish when the sigmoid saturates.
2. What does the numerical gradient check catch?
   - [x] Mistakes in the derived gradient formulas, such as a missing transpose or a forgotten ReLU mask
   - [ ] A learning rate that is too large
   - [ ] Overfitting
   > It compares your analytic gradient with a finite difference of the loss; it says nothing about how training will go.
3. Why does Adam divide by √v̂?
   - [x] Each weight gets a step scaled to its own typical gradient size, so steep and flat directions move at similar rates
   - [ ] To make the loss smaller
   - [ ] To add noise
   > Weights with large gradients take relatively smaller steps, and weights with tiny gradients relatively larger ones.
<!-- /quiz -->
