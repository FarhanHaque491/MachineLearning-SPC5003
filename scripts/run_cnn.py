"""Model 4: a convolutional neural network (PyTorch) classifying noisy shapes (circle/square/triangle).

Workflow: synthetic images -> CNN + cross-entropy cost -> mini-batch Adam training
          -> loss/accuracy curves -> validation/test check (3x3 confusion matrix, per-class recall).
An MLP with a similar training budget is trained on the same images for comparison.

Run from the repository root:
    python scripts/run_cnn.py
    python scripts/run_cnn.py --epochs 60 --noise 0.5
Figures and metrics are written to results/cnn/.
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
from ml_models.data import SHAPE_CLASSES, make_shape_images
from ml_models.networks import MLP, ShapeCNN, count_parameters
from ml_models.torch_training import train_torch_model


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-samples", type=int, default=1500, help="number of synthetic images")
    p.add_argument("--img-size", type=int, default=28, help="image width = height in pixels")
    p.add_argument("--noise", type=float, default=0.5, help="std of the background pixel noise")
    p.add_argument("--lr", type=float, default=0.003, help="Adam learning rate")
    p.add_argument("--epochs", type=int, default=60, help="maximum number of epochs")
    p.add_argument("--batch-size", type=int, default=32, help="mini-batch size")
    p.add_argument("--patience", type=int, default=15, help="early-stopping patience (epochs)")
    p.add_argument("--seed", type=int, default=3, help="random seed (data, split and weights)")
    p.add_argument("--out-dir", default="results/cnn", help="where figures/metrics are saved")
    return p.parse_args(argv)


def predict_classes(model, X_t):
    """Most likely class (argmax of the class scores) for every image."""
    model.eval()
    with torch.no_grad():
        return model(X_t).argmax(dim=1).numpy()


def main(argv=None):
    args = parse_args(argv)
    utils.set_seed(args.seed)
    out = utils.ensure_dir(args.out_dir)

    # 1) Synthetic images (n, H, W) and labels 0 = circle, 1 = square, 2 = triangle
    X, y = make_shape_images(n=args.n_samples, img_size=args.img_size, noise_sd=args.noise, seed=args.seed)
    X_train, y_train, X_val, y_val, X_test, y_test = utils.train_val_test_split(X, y, seed=args.seed)
    # PyTorch conv layers expect (n, channels, H, W): add a channel dimension of size 1 (greyscale)
    to_t = lambda Xa, ya: (torch.tensor(Xa[:, None]), torch.tensor(ya, dtype=torch.long))
    train_t, val_t, test_t = to_t(X_train, y_train), to_t(X_val, y_val), to_t(X_test, y_test)

    # Example images
    fig, axs = plt.subplots(3, 6, figsize=(10, 5.4))
    for row, cls in enumerate(range(3)):
        for ax, i in zip(axs[row], np.where(y_train == cls)[0][:6]):
            ax.imshow(X_train[i], cmap="gray", vmin=-1, vmax=1.8); ax.set_xticks([]); ax.set_yticks([])
        axs[row, 0].set_ylabel(SHAPE_CLASSES[cls], fontsize=12)
    fig.suptitle("Synthetic images: one noisy shape outline at a random position and size")
    fig.tight_layout(); fig.savefig(os.path.join(out, "example_images.png"), dpi=130); plt.close(fig)

    # 2-3) CNN, multi-class cross-entropy cost (softmax is inside nn.CrossEntropyLoss), Adam
    loss_fn = nn.CrossEntropyLoss()
    torch.manual_seed(args.seed)
    cnn = ShapeCNN(n_classes=3)
    print(f"CNN ({count_parameters(cnn)} parameters):")
    hist = train_torch_model(cnn, loss_fn, torch.optim.Adam(cnn.parameters(), lr=args.lr), train_t, val_t,
                             n_epochs=args.epochs, batch_size=args.batch_size, patience=args.patience)

    # Comparison: an MLP on the flattened pixels (no weight sharing, no translation invariance)
    torch.manual_seed(args.seed)
    mlp = nn.Sequential(nn.Flatten(), MLP(n_inputs=args.img_size ** 2, hidden_sizes=[64, 64], n_outputs=3))
    print(f"MLP baseline ({count_parameters(mlp)} parameters):")
    hist_mlp = train_torch_model(mlp, loss_fn, torch.optim.Adam(mlp.parameters(), lr=args.lr), train_t, val_t,
                                 n_epochs=args.epochs, batch_size=args.batch_size, patience=args.patience,
                                 verbose=False)

    # 4) Loss curves for both models
    utils.plot_loss_curves(hist["train"], hist["val"], best_epoch=hist["best_epoch"],
                           title=f"CNN: cross-entropy (Adam, lr = {args.lr})", path=os.path.join(out, "loss_curve.png"))
    utils.plot_loss_curves(hist_mlp["train"], hist_mlp["val"], best_epoch=hist_mlp["best_epoch"],
                           title="MLP baseline on the same images", path=os.path.join(out, "loss_curve_mlp_baseline.png"))

    # 5) Evaluation on held-out data
    acc = lambda m, d: float(np.mean(predict_classes(m, d[0]) == d[1].numpy()))
    test_pred = predict_classes(cnn, test_t[0])
    cm = utils.confusion_matrix(y_test, test_pred, n_classes=3)
    utils.plot_confusion_matrix(cm, SHAPE_CLASSES, title="CNN: test set", path=os.path.join(out, "confusion_matrix_test.png"))
    utils.plot_confusion_matrix(utils.confusion_matrix(y_test, predict_classes(mlp, test_t[0]), 3), SHAPE_CLASSES,
                                title="MLP baseline: test set", path=os.path.join(out, "confusion_matrix_test_mlp.png"))

    # What did the first convolutional layer learn? Draw its 8 3x3 filters.
    w = cnn.features[0].weight.detach().numpy()[:, 0]
    fig, axs = plt.subplots(1, len(w), figsize=(1.5 * len(w), 2))
    for ax, f in zip(axs, w):
        v = np.abs(f).max(); ax.imshow(f, cmap="RdBu_r", vmin=-v, vmax=v); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Learned first-layer 3 x 3 filters (red +, blue -)"); fig.tight_layout()
    fig.savefig(os.path.join(out, "filters_layer1.png"), dpi=130); plt.close(fig)

    # A few misclassified test images, to understand the errors
    wrong = np.where(test_pred != y_test)[0][:6]
    if len(wrong):
        fig, axs = plt.subplots(1, len(wrong), figsize=(2 * len(wrong), 2.4), squeeze=False)
        for ax, i in zip(axs[0], wrong):
            ax.imshow(X_test[i], cmap="gray", vmin=-1, vmax=1.8); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"true {SHAPE_CLASSES[y_test[i]]}\npred {SHAPE_CLASSES[test_pred[i]]}", fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(out, "misclassified_test.png"), dpi=130); plt.close(fig)

    metrics = {
        "cnn_parameters": count_parameters(cnn), "mlp_parameters": count_parameters(mlp),
        "epochs_run": len(hist["train"]), "best_epoch": hist["best_epoch"] + 1,
        "best_val_cost": float(min(hist["val"])),
        "cnn_accuracy": {"train": acc(cnn, train_t), "validation": acc(cnn, val_t), "test": acc(cnn, test_t)},
        "mlp_accuracy": {"train": acc(mlp, train_t), "validation": acc(mlp, val_t), "test": acc(mlp, test_t)},
        "cnn_test_recall_per_class": dict(zip(SHAPE_CLASSES, utils.multiclass_accuracy_per_class(cm).round(4).tolist())),
        "confusion_matrix_test": cm.tolist(),
    }
    utils.save_metrics(metrics, os.path.join(out, "metrics.json"))

    print(f"  CNN accuracy: {metrics['cnn_accuracy']}")
    print(f"  MLP accuracy: {metrics['mlp_accuracy']}")
    print(f"  CNN test recall per class: {metrics['cnn_test_recall_per_class']}")
    print(f"  test confusion matrix (rows actual, cols predicted): {cm.tolist()}")
    print(f"  outputs saved to {out}/")
    return metrics


if __name__ == "__main__":
    main()
