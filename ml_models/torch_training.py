"""A generic mini-batch training loop for any PyTorch model, with optional early stopping."""

import copy

import numpy as np
import torch


def train_torch_model(model, loss_fn, optimiser, train_data, val_data, n_epochs=100, batch_size=32,
                      patience=None, verbose=True):
    """Train `model` with mini-batches and record the training and validation cost every epoch.

    model      : any torch.nn.Module.
    loss_fn    : cost function taking (model output, targets), e.g. nn.BCEWithLogitsLoss().
    optimiser  : a torch.optim optimiser built on model.parameters().
    train_data : tuple (X_train, y_train) of tensors.
    val_data   : tuple (X_val, y_val) of tensors, used to monitor over-fitting.
    n_epochs   : maximum number of passes through the training set.
    batch_size : number of examples per weight update.
    patience   : if not None, stop when the validation cost has not improved for `patience` epochs,
                 and restore the weights from the best epoch (early stopping).

    Returns a dict with lists 'train' and 'val' (cost per epoch) and 'best_epoch'.
    """
    X_train, y_train = train_data
    X_val, y_val = val_data
    n = len(X_train)
    history = {"train": [], "val": [], "best_epoch": 0}
    best_val, best_state, epochs_since_best = np.inf, None, 0

    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(n)                      # new random order each epoch
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]      # indices of this mini-batch
            J = loss_fn(model(X_train[idx]), y_train[idx])   # 1-2) forward pass and cost
            optimiser.zero_grad()                     # 3) clear old gradients
            J.backward()                              # 4) backprop
            optimiser.step()                          # 5) update weights

        # End of epoch: measure the cost on the WHOLE training and validation sets (no training)
        model.eval()
        with torch.no_grad():
            J_train = loss_fn(model(X_train), y_train).item()
            J_val = loss_fn(model(X_val), y_val).item()
        history["train"].append(J_train)
        history["val"].append(J_val)

        if J_val < best_val:                          # remember the best model so far
            best_val, best_state, epochs_since_best = J_val, copy.deepcopy(model.state_dict()), 0
            history["best_epoch"] = epoch
        else:
            epochs_since_best += 1

        if verbose and ((epoch + 1) % 20 == 0 or epoch == 0):
            print(f"  epoch {epoch + 1:4d}: training cost {J_train:.4f}, validation cost {J_val:.4f}")
        if patience is not None and epochs_since_best >= patience:
            if verbose:
                print(f"  early stopping at epoch {epoch + 1} (best epoch {history['best_epoch'] + 1})")
            break

    if patience is not None and best_state is not None:
        model.load_state_dict(best_state)             # keep the weights with the lowest validation cost
    return history
