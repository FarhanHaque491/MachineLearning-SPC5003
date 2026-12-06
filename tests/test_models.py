"""Quick checks that the shared code is correct. Run with:  python -m pytest -q"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ml_models import utils
from ml_models.data import make_battery_data, make_shape_images, make_spam_data, make_wifi_data
from ml_models.linear_regression import LinearRegressionGD, normal_equation
from ml_models.logistic_regression import LogisticRegressionGD
from ml_models.networks import MLP, ShapeCNN


def numerical_grad(f, theta, h=1e-6):
    """Central finite-difference gradient of the scalar function f at the vector theta."""
    g = np.zeros_like(theta)
    for i in range(len(theta)):
        e = np.zeros_like(theta); e[i] = h
        g[i] = (f(theta + e) - f(theta - e)) / (2 * h)
    return g


def test_split_sizes_and_no_overlap():
    X = np.arange(100).reshape(-1, 1); y = np.arange(100)
    Xtr, ytr, Xv, yv, Xte, yte = utils.train_val_test_split(X, y)
    assert (len(Xtr), len(Xv), len(Xte)) == (60, 20, 20)
    assert len(set(ytr) | set(yv) | set(yte)) == 100


def test_scaler_zero_mean_unit_std():
    X = np.random.default_rng(0).normal(5, 3, (50, 2))
    Z = utils.StandardScaler().fit_transform(X)
    assert np.allclose(Z.mean(axis=0), 0) and np.allclose(Z.std(axis=0), 1)


def test_metrics():
    m = utils.binary_classification_metrics(np.array([1, 0, 1, 1, 0, 0]), np.array([1, 1, 0, 1, 0, 0]))
    assert np.isclose(m["accuracy"], 4 / 6) and np.isclose(m["precision"], 2 / 3) and np.isclose(m["recall"], 2 / 3)
    cm = utils.confusion_matrix([0, 1, 2, 2], [0, 2, 2, 2], n_classes=3)
    assert cm.tolist() == [[1, 0, 0], [0, 0, 1], [0, 0, 2]]


def test_linear_regression_gradients_and_solution():
    X, y = make_battery_data(n=200)
    Xs = utils.StandardScaler().fit_transform(X)
    model = LinearRegressionGD(lr=0.1, n_iters=1)
    model.w, model.b = np.array([0.3, -0.2, 0.1]), 0.5

    def J(theta):                                   # cost as a function of (w, b) stacked
        model.w, model.b = theta[:3], theta[3]
        return model.cost(Xs, y)

    theta = np.array([0.3, -0.2, 0.1, 0.5])
    model.w, model.b = theta[:3], theta[3]
    dw, db = model.gradients(Xs, y)
    assert np.allclose(np.append(dw, db), numerical_grad(J, theta), atol=1e-4)
    # trained by gradient descent it should match the exact least-squares answer
    fitted = LinearRegressionGD(lr=0.1, n_iters=2000).fit(Xs, y)
    w_exact, b_exact = normal_equation(Xs, y)
    assert np.allclose(fitted.w, w_exact, atol=1e-4) and np.isclose(fitted.b, b_exact, atol=1e-4)


def test_logistic_regression_gradients():
    X, y = make_spam_data(n=300)
    Xs = utils.StandardScaler().fit_transform(X)
    model = LogisticRegressionGD()

    def J(theta):
        model.w, model.b = theta[:3], theta[3]
        return model.cost(Xs, y)

    theta = np.array([0.2, -0.1, 0.4, -0.3])
    model.w, model.b = theta[:3], theta[3]
    dw, db = model.gradients(Xs, y)
    assert np.allclose(np.append(dw, db), numerical_grad(J, theta), atol=1e-5)


def test_network_output_shapes():
    X, _ = make_wifi_data(n=10)
    assert MLP(2, [8, 8], 1)(torch.tensor(X)).shape == (10, 1)
    imgs, labels = make_shape_images(n=6)
    assert ShapeCNN(3)(torch.tensor(imgs[:, None])).shape == (6, 3)
    assert set(np.unique(labels)) <= {0, 1, 2}
