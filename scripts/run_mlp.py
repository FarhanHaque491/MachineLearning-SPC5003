"""Model 3: a multilayer perceptron (PyTorch) on synthetic Wi-Fi signal data.

Workflow: synthetic data -> model + cost (binary cross-entropy) -> mini-batch Adam training
          -> loss curves -> validation/test check (metrics, confusion matrix, decision boundary).
A logistic-regression-like baseline (an MLP with no hidden layers) is trained on the same data to
show why the hidden layers are needed.

Run from the repository root:
    python scripts/run_mlp.py
    python scripts/run_mlp.py --hidden 64 64 --lr 0.003 --epochs 400
Figures and metrics are written to results/mlp/.
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ml_models import utils
from ml_models.data import make_wifi_data
from ml_models.networks import MLP, count_parameters
from ml_models.torch_training import train_torch_model


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-samples", type=int, default=1200, help="number of synthetic positions")
    p.add_argument("--hidden", type=int, nargs="+", default=[32, 32], help="neurons in each hidden layer")
    p.add_argument("--lr", type=float, default=0.005, help="Adam learning rate")
    p.add_argument("--epochs", type=int, default=800, help="maximum number of epochs")
    p.add_argument("--batch-size", type=int, default=32, help="mini-batch size")
    p.add_argument("--patience", type=int, default=60, help="early-stopping patience (epochs)")
    p.add_argument("--seed", type=int, default=2, help="random seed (data, split and weights)")
    p.add_argument("--out-dir", default="results/mlp", help="where figures/metrics are saved")
    return p.parse_args(argv)


def to_tensors(X, y):
    """NumPy arrays -> float32 tensors; targets get shape (n, 1) to match the network output."""
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32).reshape(-1, 1)


def plot_decision_boundary(model, X_train, y_train, X_test, y_test, title, path):
    """Colour the plane by the predicted class; training points as dots, test points as stars."""
    g = np.linspace(-3, 3, 250)
    G1, G2 = np.meshgrid(g, g)
    grid = torch.tensor(np.c_[G1.ravel(), G2.ravel()], dtype=torch.float32)
    P = model.predict_proba(grid).numpy().reshape(G1.shape)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.contourf(G1, G2, P, levels=[0, 0.5, 1], colors=["#d6e6f8", "#fbdccd"])
    ax.contour(G1, G2, P, levels=[0.5], colors="black", linewidths=1.5)
    for cls, c in [(0, utils.BLUE), (1, utils.ORANGE)]:
        ax.scatter(*X_train[y_train == cls].T, s=8, c=c, label=f"train, y = {cls}")
        ax.scatter(*X_test[y_test == cls].T, s=60, c=c, marker="*", edgecolors="black", lw=0.5,
                   label=f"test, y = {cls}")
    ax.plot(0.5, -0.3, "k^", ms=10, label="router")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_aspect("equal"); ax.set_title(title)
    ax.legend(loc="upper left", fontsize=7); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fit(hidden, args, train_t, val_t, verbose=True):
    """Build a fresh MLP with the given hidden layers (same seed each time) and train it with Adam."""
    torch.manual_seed(args.seed)
    model = MLP(n_inputs=2, hidden_sizes=hidden, n_outputs=1)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    history = train_torch_model(model, nn.BCEWithLogitsLoss(), optimiser, train_t, val_t,
                                n_epochs=args.epochs, batch_size=args.batch_size,
                                patience=args.patience, verbose=verbose)
    return model, history


def main(argv=None):
    args = parse_args(argv)
    utils.set_seed(args.seed)
    out = utils.ensure_dir(args.out_dir)

    # 1) Synthetic data: X = (x, y) position in metres, y = 1 if the Wi-Fi signal is good there
    X, y = make_wifi_data(n=args.n_samples, seed=args.seed)
    X_train, y_train, X_val, y_val, X_test, y_test = utils.train_val_test_split(X, y, seed=args.seed)
    # (features are already on the same scale, [-3, 3] m, so no standardisation is needed)
    train_t, val_t, test_t = to_tensors(X_train, y_train), to_tensors(X_val, y_val), to_tensors(X_test, y_test)

    # 2-3) Main model and a baseline with no hidden layer (= logistic regression)
    print(f"MLP {args.hidden}:")
    model, hist = fit(args.hidden, args, train_t, val_t)
    print("Baseline (no hidden layer):")
    baseline, hist_base = fit([], args, train_t, val_t, verbose=False)

    # 4) Loss curves
    utils.plot_loss_curves(hist["train"], hist["val"], best_epoch=hist["best_epoch"],
                           title=f"MLP {args.hidden}: binary cross-entropy (Adam, lr = {args.lr})",
                           path=os.path.join(out, "loss_curve.png"))

    # Network-size comparison on the validation set (model selection uses validation, not test)
    sizes = {"0 hidden (logistic)": [], "1 x 4": [4], "1 x 16": [16], "2 x 32": [32, 32], "3 x 64": [64, 64, 64]}
    size_results = {}
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, hidden in sizes.items():
        m, h = fit(hidden, args, train_t, val_t, verbose=False)
        size_results[name] = {"parameters": count_parameters(m), "best_val_cost": float(min(h["val"])),
                              "val_accuracy": utils.binary_classification_metrics(
                                  y_val, (m.predict_proba(val_t[0]).numpy()[:, 0] >= 0.5))["accuracy"]}
        ax.plot(h["val"], label=f"{name} ({count_parameters(m)} params)")
    ax.set_xlabel("epoch"); ax.set_ylabel("validation cost $J$"); ax.set_title("Validation cost for different network sizes")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(out, "network_sizes.png"), dpi=130); plt.close(fig)

    # 5) Evaluation on held-out data (threshold 0.5 on the predicted probability)
    def labels(m, X_t):
        return (m.predict_proba(X_t).numpy()[:, 0] >= 0.5).astype(int)

    train_m = utils.binary_classification_metrics(y_train, labels(model, train_t[0]))
    val_m = utils.binary_classification_metrics(y_val, labels(model, val_t[0]))
    test_m = utils.binary_classification_metrics(y_test, labels(model, test_t[0]))
    base_test_m = utils.binary_classification_metrics(y_test, labels(baseline, test_t[0]))
    cm = utils.confusion_matrix(y_test, labels(model, test_t[0]))
    utils.plot_confusion_matrix(cm, ["bad", "good"], title="MLP: test set", path=os.path.join(out, "confusion_matrix_test.png"))
    plot_decision_boundary(model, X_train, y_train, X_test, y_test, f"MLP {args.hidden} decision boundary",
                           os.path.join(out, "decision_boundary.png"))
    plot_decision_boundary(baseline, X_train, y_train, X_test, y_test, "Baseline (no hidden layer)",
                           os.path.join(out, "decision_boundary_baseline.png"))

    metrics = {"hidden_layers": args.hidden, "parameters": count_parameters(model),
               "epochs_run": len(hist["train"]), "best_epoch": hist["best_epoch"] + 1,
               "best_val_cost": float(min(hist["val"])), "train_cost_at_best": hist["train"][hist["best_epoch"]],
               "train": train_m, "validation": val_m, "test": test_m,
               "baseline_test": base_test_m, "confusion_matrix_test": cm.tolist(), "network_sizes": size_results}
    utils.save_metrics(metrics, os.path.join(out, "metrics.json"))

    print(f"  parameters {count_parameters(model)}, best epoch {hist['best_epoch'] + 1}")
    for name, m in [("train", train_m), ("val", val_m), ("test", test_m), ("baseline test", base_test_m)]:
        print(f"  {name:13s} accuracy {m['accuracy']:.3f}  precision {m['precision']:.3f}  "
              f"recall {m['recall']:.3f}  F1 {m['f1']:.3f}")
    for name, r in size_results.items():
        print(f"  size {name:20s} params {r['parameters']:6d}  best val cost {r['best_val_cost']:.4f}  "
              f"val acc {r['val_accuracy']:.3f}")
    print(f"  outputs saved to {out}/")
    return metrics


if __name__ == "__main__":
    main()
