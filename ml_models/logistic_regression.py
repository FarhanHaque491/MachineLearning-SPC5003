"""Binary logistic regression trained with batch gradient descent, written in NumPy.

Model:  f = sigmoid(X w + b) = P(y = 1 | x)
Cost:   binary cross-entropy  J = -1/n sum_i [ y_i log f_i + (1 - y_i) log(1 - f_i) ]
Grads:  dJ/dw = 1/n X^T (f - y),   dJ/db = 1/n sum_i (f_i - y_i)   (same form as linear regression)
"""

import numpy as np


def sigmoid(z):
    """Map any real number to (0, 1). Clipping z avoids overflow in exp for very large |z|."""
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def binary_cross_entropy(y_true, f_pred, eps=1e-12):
    """Mean binary cross-entropy. Probabilities are clipped to [eps, 1-eps] to avoid log(0)."""
    f_pred = np.clip(f_pred, eps, 1 - eps)
    return float(-np.mean(y_true * np.log(f_pred) + (1 - y_true) * np.log(1 - f_pred)))


class LogisticRegressionGD:
    """Logistic regression classifier fitted by batch gradient descent.

    Parameters
    ----------
    lr      : learning rate alpha.
    n_iters : number of gradient descent iterations (= epochs, since every update uses all examples).
    """

    def __init__(self, lr=0.5, n_iters=2000):
        self.lr = lr
        self.n_iters = n_iters
        self.w = None            # weights, shape (k,)
        self.b = 0.0             # bias
        self.history = []        # training cost per iteration
        self.val_history = []    # validation cost per iteration

    def predict_proba(self, X):
        """Predicted probability that y = 1, for each row of X."""
        return sigmoid(X @ self.w + self.b)

    def predict(self, X, threshold=0.5):
        """Predicted class labels (0 or 1): 1 where the probability is at least `threshold`."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def cost(self, X, y):
        """Binary cross-entropy of the current model on (X, y)."""
        return binary_cross_entropy(y, self.predict_proba(X))

    def gradients(self, X, y):
        """Return (dJ/dw, dJ/db)."""
        error = self.predict_proba(X) - y
        return X.T @ error / len(y), np.mean(error)

    def fit(self, X, y, X_val=None, y_val=None):
        """Fit by gradient descent, recording training (and validation) cost each iteration."""
        self.w = np.zeros(X.shape[1])
        self.b = 0.0
        self.history, self.val_history = [], []
        for _ in range(self.n_iters):
            dw, db = self.gradients(X, y)
            self.w -= self.lr * dw
            self.b -= self.lr * db
            self.history.append(self.cost(X, y))
            if X_val is not None:
                self.val_history.append(self.cost(X_val, y_val))
        return self
