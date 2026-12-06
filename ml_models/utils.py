"""Shared helper functions used by every model script.

Everything that more than one model needs lives here, so it is written (and tested) once:
seeding, train/validation/test splitting, feature scaling, evaluation metrics and plotting.
"""

import json
import os
import random

import matplotlib

matplotlib.use("Agg")  # non-interactive backend: figures are saved to file, so scripts also run on servers
import matplotlib.pyplot as plt
import numpy as np

# Colours used consistently across all figures in the repository
BLUE, ORANGE, GREY, PURPLE, GREEN = "#2a78d6", "#eb6834", "#52514e", "#7b4fbf", "#3f9e4d"



# Reproducibility and file handling
# ---------------------------------------------------------------------------
def set_seed(seed):
    """Fix the random seeds of Python, NumPy and (if installed) PyTorch so results are reproducible.

    seed : int, the seed value used for every random number generator.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # the NumPy-only models do not need PyTorch
        pass


def ensure_dir(path):
    """Create the directory `path` (and any parents) if it does not exist, and return it."""
    os.makedirs(path, exist_ok=True)
    return path


def save_metrics(metrics, path):
    """Write a dictionary of results to a JSON file.

    metrics : dict mapping metric name -> value (NumPy numbers are converted to plain floats).
    path    : output file path, e.g. "results/linear_regression/metrics.json".
    """
    clean = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in metrics.items()}
    with open(path, "w") as f:
        json.dump(clean, f, indent=2)



# Data handling
# ---------------------------------------------------------------------------
def train_val_test_split(X, y, frac_train=0.6, frac_val=0.2, seed=0):
    """Shuffle the examples, then split them into training, validation and test sets.

    X          : array of shape (n, ...), the inputs (one row per example).
    y          : array of shape (n, ...), the targets (one row per example).
    frac_train : fraction of the examples used for training.
    frac_val   : fraction used for validation; the rest (1 - frac_train - frac_val) is the test set.
    seed       : seed for the shuffle, so the split is the same every run.

    Returns X_train, y_train, X_val, y_val, X_test, y_test.
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = rng.permutation(n)                     # random order of the example indices
    n_train = int(frac_train * n)                # number of training examples
    n_val = int(frac_val * n)                    # number of validation examples
    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx], X[test_idx], y[test_idx]


class StandardScaler:
    """Standardise each feature (column) to zero mean and unit standard deviation.

    The mean and standard deviation are learned from the TRAINING data only (in `fit`) and then
    re-used for validation/test data, so no information leaks from those sets into training.
    """

    def __init__(self):
        self.mean = None   # per-feature mean, shape (k,)
        self.std = None    # per-feature standard deviation, shape (k,)

    def fit(self, X):
        """Learn the per-column mean and standard deviation of X (shape (n, k))."""
        X = np.asarray(X, dtype=float)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std == 0] = 1.0  # avoid dividing by zero for a constant feature
        return self

    def transform(self, X):
        """Return (X - mean) / std using the stored statistics."""
        return (np.asarray(X, dtype=float) - self.mean) / self.std

    def fit_transform(self, X):
        """Fit to X, then transform X."""
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        """Undo the scaling: Z * std + mean."""
        return np.asarray(Z) * self.std + self.mean



# Metrics
# ---------------------------------------------------------------------------
def mean_squared_error(y_true, y_pred):
    """Mean squared error: average of (y_true - y_pred)^2."""
    y_true, y_pred = np.ravel(y_true), np.ravel(y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


def r2_score(y_true, y_pred):
    """Coefficient of determination R^2 = 1 - SS_residual / SS_total (1 is a perfect fit)."""
    y_true, y_pred = np.ravel(y_true), np.ravel(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot)


def confusion_matrix(y_true, y_pred, n_classes=2):
    """Counts of (actual, predicted) class pairs.

    Returns an (n_classes, n_classes) integer array: rows = actual class, columns = predicted class.
    """
    y_true = np.ravel(y_true).astype(int)
    y_pred = np.ravel(y_pred).astype(int)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def binary_classification_metrics(y_true, y_pred):
    """Accuracy, precision, recall and F1 score for 0/1 labels.

    TP = predicted 1 and actually 1, FP = predicted 1 but actually 0, FN = predicted 0 but actually 1.
    Returns a dict. Precision/recall are set to 0 when their denominator is 0.
    """
    y_true, y_pred = np.ravel(y_true), np.ravel(y_pred)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {"accuracy": float(accuracy), "precision": float(precision), "recall": float(recall), "f1": float(f1),
            "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)}


def multiclass_accuracy_per_class(cm):
    """Per-class recall (fraction of each actual class predicted correctly) from a confusion matrix."""
    return np.diag(cm) / cm.sum(axis=1)



# Plotting
# ---------------------------------------------------------------------------
def plot_loss_curves(train_costs, val_costs=None, title="", path=None, xlabel="epoch", log_y=False,
                     best_epoch=None):
    """Plot the training (and optionally validation) cost against iteration/epoch.

    train_costs : list of training costs, one per iteration/epoch.
    val_costs   : list of validation costs (same length), or None.
    best_epoch  : if given, a vertical line marks the epoch with the lowest validation cost.
    path        : file to save the figure to; if None the figure is returned without saving.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(train_costs, color=BLUE, lw=2, label="training")
    if val_costs is not None:
        ax.plot(val_costs, color=ORANGE, lw=2, label="validation")
    if best_epoch is not None:
        ax.axvline(best_epoch, color=GREY, ls="--", lw=1, label="lowest validation cost (weights kept)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("cost $J$")
    if log_y:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return fig


def plot_confusion_matrix(cm, class_names, title="Confusion matrix", path=None):
    """Draw a confusion matrix with the count written in each cell.

    cm          : (c, c) array, rows = actual class, columns = predicted class.
    class_names : list of c names used for the tick labels.
    """
    fig, ax = plt.subplots(figsize=(1.4 * len(class_names) + 2.5, 1.2 * len(class_names) + 2))
    ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            # dark text on light cells, white text on dark cells
            colour = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=colour, fontsize=13)
    ax.set_xticks(range(len(class_names)), [f"pred. {c}" for c in class_names])
    ax.set_yticks(range(len(class_names)), [f"actual {c}" for c in class_names])
    ax.set_title(title)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return fig
