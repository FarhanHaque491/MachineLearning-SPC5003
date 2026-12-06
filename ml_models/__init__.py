"""ml_models: small, reusable implementations of the four models used in SPC5003.

Modules
-------
utils               shared helpers: seeding, data splitting, scaling, metrics, plotting
data                synthetic dataset generators (one per model)
linear_regression   multi-feature linear regression trained with batch gradient descent (NumPy)
logistic_regression binary logistic regression trained with batch gradient descent (NumPy)
networks            PyTorch model classes: a configurable MLP and a small CNN
torch_training      a generic mini-batch training loop for PyTorch models
"""

__all__ = ["utils", "data", "linear_regression", "logistic_regression", "networks", "torch_training"]
