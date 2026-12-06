"""Model 1: linear regression on synthetic phone-battery data, trained with batch gradient descent.

Workflow: synthetic data -> model + cost -> gradient descent -> loss curves -> validation/test check.

Run from the repository root:
    python scripts/run_linear_regression.py
    python scripts/run_linear_regression.py --lr 0.05 --n-iters 500 --seed 1
Figures and metrics are written to results/linear_regression/.
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

# Make the ml_models package importable when the script is run from any directory
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ml_models import utils
from ml_models.data import BATTERY_FEATURES, BATTERY_TRUE_WEIGHTS, make_battery_data
from ml_models.linear_regression import LinearRegressionGD, normal_equation


def parse_args(argv=None):
    """Command-line options (all have sensible defaults)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-samples", type=int, default=600, help="number of synthetic examples")
    p.add_argument("--noise", type=float, default=2.0, help="std of the Gaussian noise on the target (%%)")
    p.add_argument("--lr", type=float, default=0.1, help="learning rate alpha")
    p.add_argument("--n-iters", type=int, default=300, help="number of gradient descent iterations")
    p.add_argument("--seed", type=int, default=0, help="random seed (data and split)")
    p.add_argument("--out-dir", default="results/linear_regression", help="where figures/metrics are saved")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    utils.set_seed(args.seed)
    out = utils.ensure_dir(args.out_dir)

    # 1) Synthetic data: X = (temperature, charge cycles, screen hours), y = remaining capacity (%)
    X, y = make_battery_data(n=args.n_samples, noise_sd=args.noise, seed=args.seed)
    X_train, y_train, X_val, y_val, X_test, y_test = utils.train_val_test_split(X, y, seed=args.seed)

    # The features have very different scales (cycles ~ 1000, hours ~ 10), which makes the cost
    # surface a long narrow valley and gradient descent very slow. Standardise them, using
    # statistics from the training set only.
    scaler = utils.StandardScaler().fit(X_train)
    Xs_train, Xs_val, Xs_test = scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test)

    # 2-3) Model, cost (half MSE) and training by batch gradient descent
    model = LinearRegressionGD(lr=args.lr, n_iters=args.n_iters).fit(Xs_train, y_train, Xs_val, y_val)

    # Convert the weights back to the original (unscaled) units to compare with the true values:
    # y = sum_j w_j (x_j - mu_j)/sigma_j + b  =>  weight_j = w_j/sigma_j, intercept = b - sum_j w_j mu_j/sigma_j
    w_orig = model.w / scaler.std
    b_orig = model.b - np.sum(model.w * scaler.mean / scaler.std)
    w_exact, b_exact = normal_equation(X_train, y_train)   # exact least-squares answer

    # 4) Loss curves
    utils.plot_loss_curves(model.history, model.val_history, xlabel="iteration (= epoch)", log_y=True,
                           title=f"Linear regression: cost vs iteration (lr = {args.lr})",
                           path=os.path.join(out, "loss_curve.png"))

    # Learning-rate comparison (convergence speed / divergence)
    fig, ax = plt.subplots(figsize=(7, 4))
    for lr in [0.01, 0.1, 1.0, 2.05]:   # 2.05 > 2/lambda_max, so this one diverges
        m = LinearRegressionGD(lr=lr, n_iters=args.n_iters).fit(Xs_train, y_train)
        ax.plot(m.history, label=f"lr = {lr}")
    ax.set_yscale("log"); ax.set_xlabel("iteration"); ax.set_ylabel("training cost $J$")
    ax.set_title("Effect of the learning rate"); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out, "learning_rates.png"), dpi=130); plt.close(fig)

    # 5) Check on held-out data
    pred_test = model.predict(Xs_test)
    metrics = {
        "final_train_cost": model.history[-1],
        "final_val_cost": model.val_history[-1],
        "train_mse": utils.mean_squared_error(y_train, model.predict(Xs_train)),
        "val_mse": utils.mean_squared_error(y_val, model.predict(Xs_val)),
        "test_mse": utils.mean_squared_error(y_test, pred_test),
        "test_rmse": float(np.sqrt(utils.mean_squared_error(y_test, pred_test))),
        "test_r2": utils.r2_score(y_test, pred_test),
        "noise_variance": args.noise ** 2,
        "learned_weights": {f: float(w) for f, w in zip(BATTERY_FEATURES, w_orig)} | {"intercept": float(b_orig)},
        "exact_least_squares": {f: float(w) for f, w in zip(BATTERY_FEATURES, w_exact)} | {"intercept": float(b_exact)},
        "true_weights": BATTERY_TRUE_WEIGHTS,
    }
    utils.save_metrics(metrics, os.path.join(out, "metrics.json"))

    # Predicted vs actual and residuals on the test set
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].scatter(y_test, pred_test, s=14, alpha=0.7, color=utils.BLUE)
    lims = [min(y_test.min(), pred_test.min()), max(y_test.max(), pred_test.max())]
    axs[0].plot(lims, lims, color=utils.ORANGE, label="perfect prediction")
    axs[0].set_xlabel("actual capacity (%)"); axs[0].set_ylabel("predicted capacity (%)")
    axs[0].set_title(f"Test set: R$^2$ = {metrics['test_r2']:.3f}"); axs[0].legend()
    axs[1].hist(y_test - pred_test, bins=25, color=utils.BLUE, ec="white")
    axs[1].set_xlabel("residual = actual - predicted (%)"); axs[1].set_ylabel("count")
    axs[1].set_title("Test residuals (should look like the N(0, noise$^2$) noise)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "predictions_test.png"), dpi=130); plt.close(fig)

    print("Linear regression (battery capacity)")
    print(f"  train MSE {metrics['train_mse']:.3f} | val MSE {metrics['val_mse']:.3f} | test MSE "
          f"{metrics['test_mse']:.3f} | test R^2 {metrics['test_r2']:.4f}")
    for f in BATTERY_FEATURES + ["intercept"]:
        print(f"  {f:22s} learned {metrics['learned_weights'][f]:9.4f}   exact {metrics['exact_least_squares'][f]:9.4f}"
              f"   true {BATTERY_TRUE_WEIGHTS[f]:9.4f}")
    print(f"  outputs saved to {out}/")
    return metrics


if __name__ == "__main__":
    main()
