# Results summary

These are the results from running `python scripts/run_all.py` with the default settings. The full numbers are in each model's `metrics.json`, and all the plots I mention are in the matching folder in `results/`.

For all four models I used the validation set to choose settings (learning rate, network size, when to stop training). The test set was only used at the end.

| Model | Test result |
|---|---|
| Linear regression | R² = 0.949 |
| Logistic regression | accuracy = 0.810 |
| MLP | accuracy = 0.925 (0.633 without hidden layers) |
| CNN | accuracy = 0.963 (0.423 for an MLP on the same images) |

---

## 1. Linear regression – phone battery health

**Data.** I made 600 phones, each with:
- an average temperature (5–40 °C)
- a number of charge cycles (0–1000)
- screen time (1–10 hours per day)

The target is the remaining battery capacity:

y = 100 − 0.40 × temperature − 0.030 × cycles − 1.5 × screen hours + noise

where the noise has a standard deviation of 2%. Because I made the data myself, I know the true weights and can check whether the model finds them. The features are on very different scales (cycles go up to 1000 but screen time only up to 10), so I standardised them first. Without this, gradient descent converges very slowly.

**Model.** ŷ = Xw + b, using half the MSE as the cost, trained with batch gradient descent (learning rate 0.1, 300 iterations).

**Convergence.** The cost drops very fast in the first 50 or so iterations, then flattens out at about 2.0 (`loss_curve.png`). That makes sense, because the cost is half the MSE and the lowest MSE possible is the noise variance (2² = 4). The training and validation curves almost overlap, so the model is not overfitting.

I also tried a few learning rates (`learning_rates.png`):
- 0.01: still far from converged after 300 iterations
- 0.1 and 1: both converge
- 2.05: the cost diverges, because each step overshoots the minimum by more than the previous one

**Results.**

| | temperature | cycles | screen hours | intercept |
|---|---|---|---|---|
| true values | −0.400 | −0.0300 | −1.500 | 100.00 |
| gradient descent | −0.402 | −0.0300 | −1.529 | 100.14 |
| exact solution | −0.402 | −0.0300 | −1.529 | 100.14 |

Gradient descent gives the same weights as the exact least-squares solution, and both are very close to the true values. The MSE is:
- 4.06 on the training set
- 3.54 on the validation set
- 4.60 on the test set

These are all about the same as the noise variance, which means the only error left is the random noise I added. Test R² is 0.949. The residuals (`predictions_test.png`) look like a normal distribution centred on zero, which is what I'd expect.

**Limitations.** Linear regression works well here, but only because the data is linear by construction. Real battery ageing isn't linear: heat does more damage the hotter it gets, and batteries lose capacity faster near the end of their life. On real data there would probably be a pattern in the residuals, and a more flexible model would be needed. The model also can't extrapolate. At 3000 cycles it would predict a negative capacity, which is not physically possible.

---

## 2. Logistic regression – spam detection

**Data.** 1000 e-mails, each with three features:
- the number of links
- the fraction of letters in capitals
- the number of exclamation marks

Spam e-mails tend to have more of all three. About 40% of the e-mails are spam. The labels are chosen randomly using a logistic model, so some spam looks normal and some normal e-mails look like spam. This means no model can get 100%. I worked out that the best possible accuracy is about 86.6%.

**Model.** P(spam) = sigmoid(Xw + b), with binary cross-entropy as the cost, trained with batch gradient descent (learning rate 0.5, 1000 iterations). This is the same method as Tutorial 3, just with three features instead of one.

**Convergence.** The cost starts at 0.69, which is log 2 (the same as guessing 50/50). Within about 100 iterations it levels off at 0.337 for training and 0.325 for validation (`loss_curve.png`). The two curves stay close together, so it isn't overfitting. Cross-entropy is convex for logistic regression, so there's only one minimum and gradient descent has found it.

**Results** (threshold = 0.5):

| | accuracy | precision | recall | F1 |
|---|---|---|---|---|
| training | 0.852 | 0.828 | 0.758 | 0.792 |
| validation | 0.845 | 0.840 | 0.768 | 0.803 |
| test | 0.810 | 0.827 | 0.736 | 0.779 |

Test confusion matrix (`confusion_matrix_test.png`):

| | predicted not spam | predicted spam |
|---|---|---|
| actually not spam | 95 | 14 |
| actually spam | 24 | 67 |

The training and validation accuracy are close to the 86.6% limit, so the model is doing about as well as possible. Test accuracy is slightly lower, but the test set only contains 200 e-mails, so a small difference is expected.

Recall is lower than precision, so about a quarter of the spam gets through. These tend to be spam e-mails without many links or capitals. The threshold plot (`threshold_tradeoff.png`) shows the trade-off:
- a lower threshold catches more spam, but also flags more normal e-mails
- for a real spam filter a higher threshold would probably be better, because losing a genuine e-mail is worse than receiving some spam

The weights (`weights.png`) are all positive and about the same size, with the number of links slightly larger than the others. This matches how I made the data.

**Limitations.** The boundary between the classes really is linear here, so logistic regression is the right model, and the errors come from the classes overlapping rather than the model being too simple. A real spam filter would need much better features (the actual words, who sent it, etc.) and would need retraining as spammers change their methods.

---

## 3. MLP – Wi-Fi signal quality

**Data.** 1200 random points in a 6 m × 6 m room. The signal is good (label 1) if the point is between 0.8 m and 2.3 m from the router and isn't behind a wall at x = 2.2 m. I flipped 5% of the labels randomly to act like measurement errors, so the best achievable accuracy is about 95%. The good area is a ring, so a straight line can't separate the classes.

**Model.** An MLP with 2 hidden layers of 32 ReLU neurons (1185 parameters). I trained it with:
- binary cross-entropy as the cost
- Adam (learning rate 0.005)
- mini-batches of 32
- early stopping: if the validation cost doesn't get better for 60 epochs, training stops and goes back to the best weights

**Convergence.** Both costs drop quickly for the first 50 epochs and then continue to decrease slowly (`loss_curve.png`). The curves are noisy because of the mini-batches. Training stopped at epoch 682. The best validation cost was 0.200, at epoch 622, where the training cost was 0.163. This is a small gap, so there is only slight overfitting, and early stopping prevents it from getting worse.

**Results.**

| | accuracy | precision | recall | F1 |
|---|---|---|---|---|
| training | 0.951 | 0.957 | 0.921 | 0.939 |
| validation | 0.950 | 0.963 | 0.895 | 0.928 |
| test | 0.925 | 0.907 | 0.861 | 0.883 |
| no hidden layers (test) | 0.633 | 0.355 | 0.139 | 0.200 |

The decision boundary (`decision_boundary.png`) shows that the MLP has learned the ring shape, including the gap around the router and the cut-off at the wall. Most of the mistakes are right on the edge of the ring, or are the points I flipped on purpose.

To show why the hidden layers are needed, I trained the same model without any. That's the same as logistic regression. It can only draw a straight line (`decision_boundary_baseline.png`), so it misses most of the ring, with a recall of only 0.14.

I also tried different network sizes (`network_sizes.png`):

| network | parameters | validation accuracy |
|---|---|---|
| no hidden layers | 3 | 0.57 |
| 1 × 4 | 17 | 0.79 |
| 1 × 16 | 65 | 0.88 |
| 2 × 32 | 1185 | 0.95 |
| 3 × 64 | 8577 | 0.95 |

The small ones underfit because they can't make the boundary curved enough. Beyond about 1000 parameters there is little improvement, so I chose 2 × 32.

**Limitations.** The MLP has to work out the ring shape by itself. If the distance from the router were given as a feature, even logistic regression would perform well, so feature engineering could replace much of the network here. Real Wi-Fi signal also depends on walls, furniture and interference, so a model trained on one room wouldn't transfer to another one.

---

## 4. CNN – noisy shapes

**Data.** 1500 greyscale images, each 28 × 28 pixels. Each image contains the outline of a circle, square or triangle at a random size and position, with a lot of noise added on top. The three classes are roughly equal in size. There are some examples in `example_images.png`. Some of them are difficult to identify even by eye.

**Model.** The CNN has 1299 parameters. Its layers are:
1. a 3×3 convolution with 8 filters, then ReLU and max pooling
2. a 3×3 convolution with 16 filters, then ReLU and max pooling
3. global max pooling
4. a linear layer giving a score for each of the 3 classes

Global max pooling keeps only the strongest response of each filter, wherever it is in the image, so it doesn't matter where the shape is. The cost is cross-entropy over the 3 classes, like the window classifier in Tutorial 9. I trained it with Adam (learning rate 0.003), mini-batches of 32 and early stopping.

**Convergence.** For the first few epochs the cost sits at about 1.10, which is log 3 (the cost of just guessing between 3 classes). Then it drops sharply between epochs 3 and 10, which is likely when the filters start detecting the edges of the shapes (`loss_curve.png`). The validation cost was lowest (0.142) at epoch 32. After that the training cost kept decreasing but the validation cost did not, which indicates the start of overfitting, so early stopping used the weights from epoch 32.

**Results.**

| | parameters | training acc. | validation acc. | test acc. |
|---|---|---|---|---|
| CNN | 1299 | 1.000 | 0.947 | 0.963 |
| MLP on the pixels | 54 595 | 0.767 | 0.393 | 0.423 |

Only 11 of the 300 test images were wrong (`confusion_matrix_test.png`). Circles had the most mistakes, with a recall of 0.947, compared with 0.970 for squares and 0.971 for triangles. When a circle is small and noisy it's hard to tell apart from a small square or triangle. You can see some of these in `misclassified_test.png`.

I trained an MLP on the same images to compare. Even though it has 42 times more parameters, it only got 42% on the test set, which is barely better than guessing (33%), and it overfit heavily. This is because in an MLP every pixel has its own weight, so it has to learn every shape separately in every position. A CNN slides the same filters over the whole image, so it learns what a shape looks like once and can then find it anywhere. The first-layer filters (`filters_layer1.png`) resemble small edge and line detectors, which makes sense for picking up outlines.

**Limitations.** Training accuracy is 100% but validation is 95%, so there's still some overfitting. More data, data augmentation (like rotating or flipping the images) or dropout would probably help. The task is also simple compared with real images: one shape per image, no rotation, and just random noise in the background. Real images would need a much bigger network and a lot more data.

---

## Overall

- Both models I wrote from scratch (linear and logistic regression) converged properly. In both cases the remaining error is the noise I put into the data, not a problem with the model.
- The main conclusion is that the choice of model depends on the structure of the data:
  - linear data: linear or logistic regression is sufficient
  - a curved boundary: you need an MLP (0.93 accuracy compared with 0.63 for logistic regression)
  - images: a CNN is much better than an MLP (0.96 compared with 0.42, with far fewer parameters)
- Plotting the training and validation cost together was the most useful way to check convergence and detect overfitting.
- The biggest limitation is that all the data is synthetic, so I know exactly how it was made and the features are clean. Real data would be noisier and require more pre-processing, and the results would probably be worse.
