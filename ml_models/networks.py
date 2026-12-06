"""PyTorch network classes used by the MLP and CNN scripts."""

import torch
import torch.nn as nn


class MLP(nn.Module):
    """A fully connected network (multilayer perceptron) with ReLU hidden layers.

    Parameters
    ----------
    n_inputs     : number of input features k.
    hidden_sizes : list with the number of neurons in each hidden layer, e.g. [32, 32].
    n_outputs    : number of output neurons (1 for binary classification).

    The output layer has NO activation: it returns raw scores (logits). The sigmoid is applied
    inside nn.BCEWithLogitsLoss during training (numerically more stable) and in predict_proba.
    """

    def __init__(self, n_inputs=2, hidden_sizes=(32, 32), n_outputs=1):
        super().__init__()
        layers = []
        size_in = n_inputs
        for size_out in hidden_sizes:          # one Linear + ReLU block per hidden layer
            layers += [nn.Linear(size_in, size_out), nn.ReLU()]
            size_in = size_out
        layers.append(nn.Linear(size_in, n_outputs))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """x: (n, n_inputs) -> logits (n, n_outputs)."""
        return self.net(x)

    @torch.no_grad()
    def predict_proba(self, x):
        """Probability of class 1 for each example."""
        return torch.sigmoid(self.forward(x))


class ShapeCNN(nn.Module):
    """A small convolutional network for classifying single-channel images into `n_classes` classes.

    Architecture (for a 28 x 28 input):
        conv 3x3, 1 -> c1 channels, ReLU, max-pool 2  -> c1 x 14 x 14
        conv 3x3, c1 -> c2 channels, ReLU, max-pool 2 -> c2 x 7 x 7
        global max pool (strongest response anywhere) -> c2 values
        linear c2 -> n_classes  (raw class scores / logits for nn.CrossEntropyLoss)

    Global max pooling makes the prediction independent of WHERE the shape is in the image.
    """

    def __init__(self, n_classes=3, c1=8, c2=16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveMaxPool2d(1), nn.Flatten())
        self.classifier = nn.Linear(c2, n_classes)

    def forward(self, x):
        """x: (n, 1, H, W) -> class scores (n, n_classes)."""
        return self.classifier(self.features(x))


def count_parameters(model):
    """Total number of trainable weights and biases in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
