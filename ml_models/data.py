"""Synthetic datasets, one for each model."""

import numpy as np



# 1. Linear regression: phone battery health
# ---------------------------------------------------------------------------
BATTERY_FEATURES = ["avg_temperature_C", "charge_cycles", "screen_hours_per_day"]
BATTERY_TRUE_WEIGHTS = {"intercept": 100.0, "avg_temperature_C": -0.40,
                        "charge_cycles": -0.030, "screen_hours_per_day": -1.5}


def make_battery_data(n=600, noise_sd=2.0, seed=0):
    """Remaining battery capacity of a smartphone, as a (noisy) linear function of how it is used.

    Features, X with shape (n, 3):
        avg_temperature_C    : average operating temperature in deg C, uniform on [5, 40].
        charge_cycles        : number of full charge cycles the battery has done, uniform on [0, 1000].
        screen_hours_per_day : average screen-on time per day in hours, uniform on [1, 10].
    Target, y with shape (n,):
        capacity_pct : remaining capacity as a % of the original capacity,
                       y = 100 - 0.40*temp - 0.030*cycles - 1.5*screen + eps,  eps ~ N(0, noise_sd^2).

    The relationship is linear by construction, so linear regression is the right model and we can
    check whether gradient descent recovers the true weights (BATTERY_TRUE_WEIGHTS).
    """
    rng = np.random.default_rng(seed)
    temp = rng.uniform(5, 40, n)
    cycles = rng.uniform(0, 1000, n)
    screen = rng.uniform(1, 10, n)
    w = BATTERY_TRUE_WEIGHTS
    y = (w["intercept"] + w["avg_temperature_C"] * temp + w["charge_cycles"] * cycles
         + w["screen_hours_per_day"] * screen + rng.normal(0, noise_sd, n))
    X = np.column_stack([temp, cycles, screen])
    return X, y



# 2. Logistic regression: spam e-mail detection
# ---------------------------------------------------------------------------
SPAM_FEATURES = ["n_links", "caps_fraction", "n_exclamations"]


def make_spam_data(n=1000, seed=1):
    """Is an e-mail spam? Three simple features of the e-mail, binary target.

    Features, X with shape (n, 3):
        n_links        : number of hyperlinks in the e-mail (Poisson counts, more in spam).
        caps_fraction  : fraction of letters written in CAPITALS, between 0 and 1 (Beta distributed).
        n_exclamations : number of '!' characters (Poisson counts, more in spam).
    Target, y with shape (n,):
        is_spam : 1 if the e-mail is spam, 0 if it is a genuine ('ham') e-mail.

    The label is drawn from a logistic model, P(spam) = sigmoid(z), where z is linear in the features,
    so the classes overlap (there is irreducible noise) and a linear decision boundary is optimal.
    About 40% of e-mails are spam.
    """
    rng = np.random.default_rng(seed)
    # A hidden "spamminess" drives all three features, so they are correlated like real data
    spammy = rng.random(n) < 0.4
    n_links = rng.poisson(np.where(spammy, 4.0, 1.5))
    caps_fraction = rng.beta(np.where(spammy, 3.0, 1.5), np.where(spammy, 10.0, 14.0))
    n_exclamations = rng.poisson(np.where(spammy, 3.0, 0.8))
    # The final label comes from a logistic model of the observed features
    z = -5.0 + 0.6 * n_links + 12.0 * caps_fraction + 0.7 * n_exclamations
    p_spam = 1 / (1 + np.exp(-z))
    y = (rng.random(n) < p_spam).astype(float)
    X = np.column_stack([n_links, caps_fraction, n_exclamations]).astype(float)
    return X, y



# 3. Multilayer perceptron: Wi-Fi signal quality around a router
# ---------------------------------------------------------------------------
WIFI_FEATURES = ["x_m", "y_m"]


def make_wifi_data(n=1200, label_noise=0.05, seed=2):
    """Is the Wi-Fi connection good at a position in a room? A non-linear 2D classification problem.

    A router sits at (0.5, -0.3) m. Very close to it, the receiver saturates; far away, the signal is
    too weak; behind a wall (x > 2.2 m) it is blocked. The 'good' region is therefore a ring around
    the router cut off by a straight wall: no straight line can separate the classes, so a single
    neuron / logistic regression fails and an MLP is needed.

    Features, X with shape (n, 2):
        x_m : x coordinate of the device in metres, uniform on [-3, 3].
        y_m : y coordinate of the device in metres, uniform on [-3, 3].
    Target, y with shape (n,):
        good_signal : 1 if the connection is good (0.8 m < distance < 2.3 m and x < 2.2 m), else 0.
                      A fraction `label_noise` of labels is flipped to mimic measurement errors.
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, (n, 2))
    router = np.array([0.5, -0.3])
    dist = np.linalg.norm(X - router, axis=1)                 # distance from the router (m)
    good = (dist > 0.8) & (dist < 2.3) & (X[:, 0] < 2.2)
    flip = rng.random(n) < label_noise                       # random measurement errors
    y = np.where(flip, ~good, good).astype(float)
    return X.astype(np.float32), y.astype(np.float32)



# 4. Convolutional neural network: noisy geometric shapes
# ---------------------------------------------------------------------------
SHAPE_CLASSES = ["circle", "square", "triangle"]


def _draw_shape(kind, size, r, c, img):
    """Add the OUTLINE of a shape to `img` (in place).

    kind : 0 circle, 1 square, 2 triangle.
    size : half-width of the shape in pixels.
    r, c : row and column of the shape's centre.
    """
    n = img.shape[0]
    rows, cols = np.mgrid[0:n, 0:n]
    dy, dx = rows - r, cols - c
    if kind == 0:   # circle: pixels whose distance from the centre is close to the radius
        d = np.sqrt(dx ** 2 + dy ** 2)
        mask = np.abs(d - size) < 0.7
    elif kind == 1:  # square: pixels on the boundary of the box |dx|, |dy| <= size
        m = np.maximum(np.abs(dx), np.abs(dy))
        mask = m == size
    else:           # triangle (pointing up): base row + two slanted sides
        inside_rows = (dy >= -size) & (dy <= size)
        half_width = (dy + size) / 2.0                         # widens from 0 at the top to `size` at the base
        sides = inside_rows & (np.abs(np.abs(dx) - half_width) < 0.6)
        base = (dy == size) & (np.abs(dx) <= size)
        mask = sides | base
    img[mask] += 1.0


def make_shape_images(n=1500, img_size=28, noise_sd=0.35, seed=3):
    """Greyscale images, each containing the outline of ONE shape at a random position and size.

    Inputs, X with shape (n, img_size, img_size), float32:
        pixel intensities: a bright shape outline (value ~1) on top of Gaussian noise N(0, noise_sd^2).
        Shape half-width is a random integer in [4, 8] pixels; the centre is random but the shape
        always fits inside the image.
    Target, y with shape (n,), int64:
        shape class: 0 = circle, 1 = square, 2 = triangle (SHAPE_CLASSES), roughly balanced.

    Because the position varies, a classifier must recognise the shape wherever it appears,
    which is exactly what convolution (shared filters) + pooling is good at.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(0, noise_sd, (n, img_size, img_size))
    y = rng.integers(0, 3, n)
    for i in range(n):
        size = rng.integers(4, 9)
        r, c = rng.integers(size + 1, img_size - size - 1, 2)
        _draw_shape(y[i], size, r, c, X[i])
    return X.astype(np.float32), y.astype(np.int64)
