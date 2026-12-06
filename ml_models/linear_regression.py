"""Multi-feature linear regression trained with batch gradient descent, written in NumPy.

Model:  y_hat = X w + b                       (X: (n, k), w: (k,), b: scalar)
Cost:   J(w, b) = 1/(2n) * sum_i (y_hat_i - y_i)^2
Grads:  dJ/dw = 1/n * X^T (y_hat - y),   dJ/db = 1/n * sum_i (y_hat_i - y_i)
Update: w <- w - lr * dJ/dw,  b <- b - lr * dJ/db
"""

import numpy as np


class LinearRegressionGD:
    """Linear regression y_hat = X w + b, fitted by batch gradient descent.

    Parameters
    ----------
    lr      : learning rate alpha (step size of each update).
    n_iters : number of gradient descent iterations (each uses all training examples, so = epochs).
    tol     : stop early if the training cost changes by less than `tol` between iterations.
    """

    def __init__(self, lr=0.1, n_iters=1000, tol=None):
        self.lr = lr
        self.n_iters = n_iters
        self.tol = tol
        self.w = None              # weight vector, shape (k,), set in fit()
        self.b = 0.0               # bias (intercept)
        self.history = []          # training cost after every iteration
        self.val_history = []      # validation cost after every iteration (if validation data given)

    def predict(self, X):
        """Return predictions X w + b for every row of X (shape (n, k))."""
        return X @ self.w + self.b

    def cost(self, X, y):
        """Half mean squared error J = 1/(2n) sum (y_hat - y)^2."""
        return 0.5 * np.mean((self.predict(X) - y) ** 2)

    def gradients(self, X, y):
        """Return (dJ/dw, dJ/db) for the current parameters."""
        error = self.predict(X) - y           # shape (n,)
        dw = X.T @ error / len(y)             # shape (k,)
        db = np.mean(error)                   # scalar
        return dw, db

    def fit(self, X, y, X_val=None, y_val=None):
        """Fit w and b by gradient descent. Optionally record the validation cost each iteration."""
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
            # early stopping once the cost has stopped changing (converged)
            if self.tol is not None and len(self.history) > 1 and abs(self.history[-2] - self.history[-1]) < self.tol:
                break
        return self


def normal_equation(X, y):
    """Exact least-squares solution (for comparison): solve [X 1] theta = y. Returns (w, b)."""
    X1 = np.column_stack([X, np.ones(len(X))])
    theta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return theta[:-1], theta[-1]
