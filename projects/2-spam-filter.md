---
title: Mini project: a spam filter you can trust
level: intermediate
minutes: 50
summary: Level 2 put together. Turn messages into word counts, train a naive Bayes classifier, and measure it with cross-validated precision and recall instead of one lucky split.
---

## The task

A community forum is drowning in spam. The moderators have a few hundred messages labelled spam (1) or not (0) and want a filter. Wrongly hiding a real message annoys people more than letting one spam message through, so they care about **precision** as much as accuracy.

You will build the whole pipeline with NumPy:

1. **Features**: turn each message into word counts over a fixed vocabulary.
2. **Model**: multinomial naive Bayes, trained by counting, with Laplace smoothing.
3. **Evaluation**: k-fold cross-validation with precision, recall and F1, so the score does not depend on one split.

The later steps start from working versions of the earlier ones.

<!-- exercise: bow | Step 1: bag of words -->
Write `bag_of_words(texts, vocab)` that returns an integer matrix of shape `(len(texts), len(vocab))`, where entry `[i, j]` counts how often word `vocab[j]` appears in `texts[i]`. Split a message into words with `re.findall(r"[a-z']+", text.lower())`; words not in the vocabulary are ignored.

~~~python starter
import re
import numpy as np

def bag_of_words(texts, vocab):
    raise NotImplementedError

vocab = ["free", "win", "meeting", "money", "tomorrow"]
print(bag_of_words(["WIN free money, free!", "Meeting tomorrow?"], vocab))
~~~

~~~python solution
import re
import numpy as np

def bag_of_words(texts, vocab):
    col = {w: j for j, w in enumerate(vocab)}
    X = np.zeros((len(texts), len(vocab)), dtype=int)
    for i, text in enumerate(texts):
        for word in re.findall(r"[a-z']+", text.lower()):
            if word in col:
                X[i, col[word]] += 1
    return X

vocab = ["free", "win", "meeting", "money", "tomorrow"]
print(bag_of_words(["WIN free money, free!", "Meeting tomorrow?"], vocab))
~~~

~~~python tests
import numpy as np

vocab = ["free", "win", "meeting", "money", "tomorrow", "don't"]

def test_counts():
    """counts every vocabulary word, ignoring case and punctuation"""
    X = bag_of_words(["WIN free money, free!", "Meeting tomorrow? Don't be late."], vocab)
    assert X.tolist() == [[2, 1, 0, 1, 0, 0], [0, 0, 1, 0, 1, 1]]

def test_shape_and_type():
    """one row per message, one column per word, whole numbers"""
    X = bag_of_words(["a", "b", "c"], vocab)
    assert X.shape == (3, 6) and np.issubdtype(X.dtype, np.integer)

def test_unknown_words():
    """words outside the vocabulary are ignored"""
    assert bag_of_words(["hello there freedom"], vocab).sum() == 0
~~~

<!-- hint: Build a dictionary from word to column once: `{w: j for j, w in enumerate(vocab)}`. -->
<!-- /exercise -->

## Naive Bayes

For each class $c$, naive Bayes estimates how likely each word is in messages of that class, with $\alpha$ added to every count so that an unseen word does not get probability 0:

<!-- formula: Multinomial naive Bayes with Laplace smoothing -->
$$\log P(c \mid \mathbf x) = \log \pi_c + \sum_j x_j \log \theta_{cj} + \text{const}, \qquad \theta_{cj} = \frac{N_{cj} + \alpha}{\sum_k N_{ck} + \alpha V}$$

where $N_{cj}$ is how often word $j$ occurs in all training messages of class $c$, $V$ is the vocabulary size and $\pi_c$ the share of messages in class $c$. Working with logs turns a product of many small numbers into a sum that does not underflow.

<!-- exercise: nb | Step 2: train and predict -->
Write `train_nb(X, y, alpha=1.0)` returning `(log_prior, log_theta)` with shapes `(2,)` and `(2, V)` for the classes 0 and 1, and `predict_nb(X, log_prior, log_theta)` returning the class with the higher log score for every row (0 on a tie).

~~~python starter
import numpy as np

def train_nb(X, y, alpha=1.0):
    raise NotImplementedError

def predict_nb(X, log_prior, log_theta):
    raise NotImplementedError

X = np.array([[2, 1, 0, 1], [0, 0, 1, 0], [3, 0, 0, 2], [0, 1, 2, 0]])
y = np.array([1, 0, 1, 0])
lp, lt = train_nb(X, y)
print(np.exp(lp), predict_nb(X, lp, lt))
~~~

~~~python solution
import numpy as np

def train_nb(X, y, alpha=1.0):
    log_prior = np.log(np.array([np.mean(y == 0), np.mean(y == 1)]))
    counts = np.array([X[y == c].sum(axis=0) for c in (0, 1)], dtype=float) + alpha
    log_theta = np.log(counts / counts.sum(axis=1, keepdims=True))
    return log_prior, log_theta

def predict_nb(X, log_prior, log_theta):
    scores = X @ log_theta.T + log_prior
    return (scores[:, 1] > scores[:, 0]).astype(int)

X = np.array([[2, 1, 0, 1], [0, 0, 1, 0], [3, 0, 0, 2], [0, 1, 2, 0]])
y = np.array([1, 0, 1, 0])
lp, lt = train_nb(X, y)
print(np.exp(lp), predict_nb(X, lp, lt))
~~~

~~~python tests
import numpy as np

X = np.array([[2, 1, 0, 1], [0, 0, 1, 0], [3, 0, 0, 2], [0, 1, 2, 0], [1, 0, 0, 0]])
y = np.array([1, 0, 1, 0, 0])

def test_prior():
    """the prior is the share of each class"""
    lp, _ = train_nb(X, y)
    assert approx(np.exp(lp), [0.6, 0.4])

def test_smoothed_likelihoods():
    """word probabilities use the counts plus alpha, and sum to 1 per class"""
    _, lt = train_nb(X, y, alpha=1.0)
    assert approx(np.exp(lt).sum(axis=1), [1, 1])
    assert approx(np.exp(lt[1]), np.array([6, 2, 1, 4]) / 13)

def test_no_zero_probabilities():
    """a word never seen in a class still has a probability above 0"""
    _, lt = train_nb(X, y, alpha=0.5)
    assert np.isfinite(lt).all()

def test_predict():
    """predicts the class with the higher score"""
    lp, lt = train_nb(X, y)
    assert predict_nb(X, lp, lt).tolist() == [1, 0, 1, 0, 1]
    assert predict_nb(np.array([[5, 0, 0, 5], [0, 0, 6, 0]]), lp, lt).tolist() == [1, 0]
~~~

<!-- hint: `X[y == c].sum(axis=0)` gives the word counts of class `c`; add `alpha` before normalising each row. -->
<!-- hint: The scores of all rows at once are `X @ log_theta.T + log_prior`, shape `(n, 2)`. -->
<!-- /exercise -->

## An honest score

One train/test split can be lucky or unlucky. **k-fold cross-validation** splits the data into k parts, trains on k − 1 of them and tests on the one left out, k times, so every message is tested exactly once. For spam, accuracy hides what matters, so report

<!-- formula: Precision, recall and F1 -->
$$\text{precision} = \frac{TP}{TP + FP}, \qquad \text{recall} = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2PR}{P + R}$$

with spam as the positive class.

<!-- exercise: cv | Step 3: cross-validated precision and recall -->
Write `cross_validate(X, y, k=5, seed=0)`:

1. `order = np.random.default_rng(seed).permutation(len(y))`; split it into `k` folds with `np.array_split(order, k)`.
2. For each fold, train on the other folds and predict the fold.
3. Collect all predictions (every message is predicted once) and return a dictionary with `"precision"`, `"recall"` and `"f1"` computed over all of them. If there is no positive prediction, precision is 0; if precision and recall are both 0, F1 is 0.

~~~python starter
import numpy as np

def train_nb(X, y, alpha=1.0):
    log_prior = np.log(np.array([np.mean(y == 0), np.mean(y == 1)]))
    counts = np.array([X[y == c].sum(axis=0) for c in (0, 1)], dtype=float) + alpha
    return log_prior, np.log(counts / counts.sum(axis=1, keepdims=True))

def predict_nb(X, log_prior, log_theta):
    scores = X @ log_theta.T + log_prior
    return (scores[:, 1] > scores[:, 0]).astype(int)

def cross_validate(X, y, k=5, seed=0):
    raise NotImplementedError

rng = np.random.default_rng(0)
y = rng.integers(0, 2, 300)
rates = np.where(y[:, None] == 1, [3, 2, 0.3, 0.5, 1], [0.3, 0.2, 2, 1, 1])
X = rng.poisson(rates)
print(cross_validate(X, y))
~~~

~~~python solution
import numpy as np

def train_nb(X, y, alpha=1.0):
    log_prior = np.log(np.array([np.mean(y == 0), np.mean(y == 1)]))
    counts = np.array([X[y == c].sum(axis=0) for c in (0, 1)], dtype=float) + alpha
    return log_prior, np.log(counts / counts.sum(axis=1, keepdims=True))

def predict_nb(X, log_prior, log_theta):
    scores = X @ log_theta.T + log_prior
    return (scores[:, 1] > scores[:, 0]).astype(int)

def cross_validate(X, y, k=5, seed=0):
    order = np.random.default_rng(seed).permutation(len(y))
    pred = np.zeros(len(y), dtype=int)
    for fold in np.array_split(order, k):
        train = np.setdiff1d(order, fold)
        model = train_nb(X[train], y[train])
        pred[fold] = predict_nb(X[fold], *model)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}

rng = np.random.default_rng(0)
y = rng.integers(0, 2, 300)
rates = np.where(y[:, None] == 1, [3, 2, 0.3, 0.5, 1], [0.3, 0.2, 2, 1, 1])
X = rng.poisson(rates)
print(cross_validate(X, y))
~~~

~~~python tests
import numpy as np

rng = np.random.default_rng(7)
y = rng.integers(0, 2, 200)
rates = np.where(y[:, None] == 1, [2, 1.5, 0.4, 0.6, 1], [0.5, 0.4, 1.5, 1, 1])
X = rng.poisson(rates)

def reference(k, seed):
    order = np.random.default_rng(seed).permutation(len(y))
    pred = np.zeros(len(y), dtype=int)
    for fold in np.array_split(order, k):
        tr = np.setdiff1d(order, fold)
        lp = np.log(np.array([np.mean(y[tr] == 0), np.mean(y[tr] == 1)]))
        c = np.array([X[tr][y[tr] == v].sum(axis=0) for v in (0, 1)], dtype=float) + 1
        lt = np.log(c / c.sum(axis=1, keepdims=True))
        s = X[fold] @ lt.T + lp
        pred[fold] = (s[:, 1] > s[:, 0]).astype(int)
    return pred

def scores(pred):
    tp = np.sum((pred == 1) & (y == 1)); fp = np.sum((pred == 1) & (y == 0)); fn = np.sum((pred == 0) & (y == 1))
    p, r = tp / (tp + fp), tp / (tp + fn)
    return p, r, 2 * p * r / (p + r)

def test_matches_reference():
    """precision, recall and F1 over the k folds match a reference implementation"""
    r = cross_validate(X, y, k=5, seed=3)
    p, rc, f = scores(reference(5, 3))
    assert approx([r["precision"], r["recall"], r["f1"]], [p, rc, f])

def test_other_k():
    """works for any k"""
    r = cross_validate(X, y, k=4, seed=1)
    assert approx(r["f1"], scores(reference(4, 1))[2])

def test_good_filter():
    """on this data the filter is clearly better than chance"""
    r = cross_validate(X, y)
    assert r["precision"] > 0.75 and r["recall"] > 0.75

def test_no_positives():
    """no positive prediction gives precision 0 and F1 0, not a division error"""
    y0 = np.zeros(20, dtype=int); y0[:6] = 1
    X0 = np.ones((20, 5), dtype=int)
    r = cross_validate(X0, y0, k=5)
    assert r["precision"] == 0 and r["f1"] == 0
~~~

<!-- hint: Inside the loop, `train = np.setdiff1d(order, fold)` gives the indices of the other folds. -->
<!-- hint: Fill one `pred` array as you go (`pred[fold] = ...`) and count TP, FP and FN once at the end. -->
<!-- /exercise -->

## What you built

Features, a model and an evaluation you can defend: every message was judged by a model that never saw it, and the score names the errors the moderators care about. Swapping naive Bayes for logistic regression or a random forest changes only step 2.

<!-- quiz -->
1. Why add α to every word count?
   - [x] A word never seen in spam during training would otherwise make P(spam) exactly 0 for any message containing it
   - [ ] It makes training faster
   - [ ] It removes common words
   > One zero in the product wipes out all other evidence; smoothing keeps every probability above 0.
2. The filter hides real messages too often. Which number shows that?
   - [ ] Recall
   - [x] Precision
   - [ ] The number of folds
   > Real messages marked as spam are false positives, and precision falls as false positives rise.
3. Why cross-validate instead of using one 80/20 split?
   - [x] Every message is tested once, so the score depends far less on which messages happened to land in the test set
   - [ ] It trains a better model
   - [ ] It is required for naive Bayes
   > The model is the same; the estimate of how well it works is more reliable.
<!-- /quiz -->
