# SPC5003 Machine Learning – Coding Repository

This repo has my completed tutorials for the module and the four models we had to build:

- linear regression
- logistic regression
- a multilayer perceptron (MLP)
- a convolutional neural network (CNN)

Each model is trained on its own synthetic dataset that I made up, and `summary.md` goes through how each one did.

## The datasets

Each dataset is different from the lecture and tutorial examples and is based loosely on a real-world problem:

- **Linear regression:** predicting how much battery capacity a phone has left, from its average temperature, how many charge cycles it's done, and screen time per day.
- **Logistic regression:** spam or not spam, based on the number of links, how much of the e-mail is in capitals, and how many exclamation marks it has.
- **MLP:** whether the Wi-Fi signal is good at a point in a room. The good area is a ring around the router (too close or too far is bad), so you can't separate it with a straight line.
- **CNN:** classifying noisy 28×28 images as a circle, square or triangle.

All the data is generated in `ml_models/data.py`. Each function has a docstring explaining what the features and target are.

## Folder layout

```
README.md            this file
summary.md           results and discussion for each model
requirements.txt     packages to install
ml_models/           shared code used by all the models
    utils.py                 splitting data, scaling, metrics and plotting
    data.py                  makes the four synthetic datasets
    linear_regression.py     LinearRegressionGD class (NumPy)
    logistic_regression.py   LogisticRegressionGD class (NumPy)
    networks.py              MLP and CNN classes (PyTorch)
    torch_training.py        training loop for the PyTorch models
scripts/             one script for each model, plus run_all.py
results/             plots and metrics saved by the scripts
tests/               a few tests to check the code works
tutorials/           my completed tutorial notebooks
data/                survey CSVs used in Tutorials 1 and 2
```

I put anything used by more than one model into the `ml_models` folder, so the same functions are not repeated in every script. For example, all four models use the same function to split the data and the same function to plot the loss curves, and both PyTorch models use the same training loop. The scripts in `scripts/` then combine these pieces for each model.

## Setup

You need Python 3.9 or newer. In a terminal, from the repo folder:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The packages are:
- numpy and pandas
- matplotlib (for the plots)
- torch (for the MLP, the CNN and Tutorials 7–10)
- jupyter (to open the notebooks)
- pytest (for the tests)


## How to run the models

Run everything from the main repo folder (not from inside `scripts/`).

To run all four models in one go (this takes about a minute):

```bash
python scripts/run_all.py
```

Or run them one at a time:

```bash
python scripts/run_linear_regression.py
python scripts/run_logistic_regression.py
python scripts/run_mlp.py
python scripts/run_cnn.py
```

Each one prints its results and saves its plots, plus a `metrics.json` file with the numbers, into its own folder in `results/`.

Things like the learning rate, number of epochs and network size are command-line arguments rather than hard-coded values, so they can be changed without editing the code. Add `--help` to see all the options for a script. Some examples:

```bash
python scripts/run_linear_regression.py --lr 0.01 --n-iters 1000
python scripts/run_logistic_regression.py --threshold 0.7
python scripts/run_mlp.py --hidden 64 64 64
python scripts/run_cnn.py --noise 0.7 --epochs 80
```

The random seed is fixed (and can be changed with `--seed`), so running a script again gives the same results.

### What the scripts do

They all follow the same steps:

1. Make the synthetic data.
2. Split it into training (60%), validation (20%) and test (20%) sets. For the two regression models I also standardise the features, using only the training data to work out the mean and standard deviation.
3. Set up the model and the cost function:
   - linear regression: half the mean squared error
   - logistic regression and the MLP: binary cross-entropy
   - CNN: cross-entropy over the 3 classes
4. Train it.
   - Linear and logistic regression use batch gradient descent, which I wrote from scratch like in Tutorials 2 and 3.
   - The MLP and CNN use Adam with mini-batches. They also stop early once the validation cost stops improving, and keep the best weights.
5. Plot the training and validation cost to check it has converged.
6. Test it on the test set:
   - regression: MSE and R²
   - classification: accuracy, precision, recall, F1 and a confusion matrix

## Running the tutorials

```bash
cd tutorials
jupyter notebook
```

Open a notebook and click Run All. Jupyter should be started from inside the `tutorials` folder, otherwise Tutorials 1 and 2 cannot find the survey data. Tutorials 9 and 10 take a few minutes to run.

## Tests

```bash
python -m pytest -q
```

These check that:
- the gradients in my regression classes match numerical gradients (the same check as in Tutorials 2 and 5)
- gradient descent gets to the same answer as the exact solution
- the metrics are calculated correctly
- the networks output the right shapes
