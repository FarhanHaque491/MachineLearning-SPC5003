"""Model 2: logistic regression on synthetic spam-email data, trained with batch gradient descent.

Workflow: synthetic data -> model + cross-entropy cost -> gradient descent -> loss curves
          -> validation/test check (accuracy, precision, recall, F1, confusion matrix).

Run from the repository root:
    python scripts/run_logistic_regression.py
    python scripts/run_logistic_regression.py --lr 0.1 --n-iters 3000 --threshold 0.7
Figures and metrics are written to results/logistic_regression/.
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ml_models import utils
from ml_models.data import SPAM_FEATURES, make_spam_data
from ml_models.logistic_regression import LogisticRegressionGD


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-samples", type=int, default=1000, help="number of synthetic e-mails")
    p.add_argument("--lr", type=float, default=0.5, help="learning rate alpha")
    p.add_argument("--n-iters", type=int, default=1000, help="number of gradient descent iterations")
    p.add_argument("--threshold", type=float, default=0.5, help="probability above which we predict spam")
    p.add_argument("--seed", type=int, default=1, help="random seed (data and split)")
    p.add_argument("--out-dir", default="results/logistic_regression", help="where figures/metrics are saved")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    utils.set_seed(args.seed)
    out = utils.ensure_dir(args.out_dir)

    # 1) Synthetic data: X = (n_links, caps_fraction, n_exclamations), y = is_spam (0/1)
    X, y = make_spam_data(n=args.n_samples, seed=args.seed)
    X_train, y_train, X_val, y_val, X_test, y_test = utils.train_val_test_split(X, y, seed=args.seed)
    scaler = utils.StandardScaler().fit(X_train)            # standardise with training statistics only
    Xs_train, Xs_val, Xs_test = scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test)

    # 2-3) Model: P(spam) = sigmoid(Xw + b); cost: binary cross-entropy; trained by gradient descent
    model = LogisticRegressionGD(lr=args.lr, n_iters=args.n_iters).fit(Xs_train, y_train, Xs_val, y_val)

    # 4) Loss curves
    utils.plot_loss_curves(model.history, model.val_history, xlabel="iteration (= epoch)",
                           title=f"Logistic regression: cross-entropy vs iteration (lr = {args.lr})",
                           path=os.path.join(out, "loss_curve.png"))

    # 5) Evaluation: the threshold is applied to the predicted probabilities
    train_m = utils.binary_classification_metrics(y_train, model.predict(Xs_train, args.threshold))
    val_m = utils.binary_classification_metrics(y_val, model.predict(Xs_val, args.threshold))
    test_pred = model.predict(Xs_test, args.threshold)
    test_m = utils.binary_classification_metrics(y_test, test_pred)
    cm = utils.confusion_matrix(y_test, test_pred, n_classes=2)
    utils.plot_confusion_matrix(cm, ["ham", "spam"], title=f"Test set (threshold {args.threshold})",
                                path=os.path.join(out, "confusion_matrix_test.png"))

    # Precision/recall trade-off as the threshold changes (chosen on the VALIDATION set)
    thresholds = np.linspace(0.05, 0.95, 19)
    p_val = model.predict_proba(Xs_val)
    prec, rec = [], []
    for t in thresholds:
        m = utils.binary_classification_metrics(y_val, (p_val >= t).astype(int))
        prec.append(m["precision"]); rec.append(m["recall"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(thresholds, prec, "o-", color=utils.BLUE, label="precision")
    ax.plot(thresholds, rec, "s-", color=utils.ORANGE, label="recall")
    ax.set_xlabel("decision threshold"); ax.set_ylabel("score"); ax.set_title("Validation set: threshold trade-off")
    ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(out, "threshold_tradeoff.png"), dpi=130); plt.close(fig)

    # Learned weights (on standardised features, so their sizes are comparable)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(SPAM_FEATURES, model.w, color=utils.BLUE)
    ax.set_xlabel("weight (per standard deviation of the feature)"); ax.set_title("What makes an e-mail look like spam?")
    fig.tight_layout(); fig.savefig(os.path.join(out, "weights.png"), dpi=130); plt.close(fig)

    metrics = {
        "final_train_cost": model.history[-1], "final_val_cost": model.val_history[-1],
        "threshold": args.threshold, "spam_fraction": float(y.mean()),
        "train": train_m, "validation": val_m, "test": test_m,
        "confusion_matrix_test": cm.tolist(),
        "weights_standardised": {f: float(w) for f, w in zip(SPAM_FEATURES, model.w)} | {"bias": float(model.b)},
    }
    utils.save_metrics(metrics, os.path.join(out, "metrics.json"))

    print("Logistic regression (spam detection)")
    print(f"  final cost: train {model.history[-1]:.4f}, validation {model.val_history[-1]:.4f}")
    for name, m in [("train", train_m), ("val", val_m), ("test", test_m)]:
        print(f"  {name:5s} accuracy {m['accuracy']:.3f}  precision {m['precision']:.3f}  "
              f"recall {m['recall']:.3f}  F1 {m['f1']:.3f}")
    print(f"  test confusion matrix [[TN, FP], [FN, TP]] = {cm.tolist()}")
    print(f"  outputs saved to {out}/")
    return metrics


if __name__ == "__main__":
    main()
