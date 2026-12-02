"""Synthetic datasets of Section 4.1 (Eqs. 3 to 6)."""

import numpy as np
import pandas as pd

FEATURES = [f"x{i}" for i in range(10)]

# Each redundant feature is a bijective function of one independent feature,
# so a valid subset needs one feature from each of these pairs (Section 4.2).
REDUNDANT_PAIRS = {"x0": "x7", "x1": "x8", "x2": "x5", "x3": "x6"}


def generate_data(linear=True, classification=False, size=1500, seed=40):
    """Return a DataFrame with features x0 to x9 and target y.

    x0 to x4 and x9 are standard normal. x5 to x8 are linear (Eq. 3) or
    non-linear (Eq. 4) functions of x0 to x3. The regression target follows
    Eq. (5) with noise of standard deviation 0.1. The classification target
    is 1 for 4 < sum(x0..x3 squared) < 16 and 0 otherwise. This is the
    complement of the labels in Eq. (6) and defines the same task.

    The order of the random draws is the one used for the paper, so the
    same seed gives the same data.
    """
    rng_state = np.random.get_state()
    np.random.seed(seed)
    try:
        df = pd.DataFrame(index=range(size), columns=FEATURES + ["y"], dtype=float)
        for name in ["x0", "x1", "x2", "x3", "x4", "x9"]:
            df[name] = np.random.standard_normal(size=(size,))

        if linear:
            df["x5"] = 6 * df["x2"]
            df["x6"] = -0.5 * df["x3"]
            df["x7"] = 5 * df["x0"]
            df["x8"] = -2 * df["x1"]
        else:
            df["x5"] = df["x2"] ** 3
            df["x6"] = -0.5 * df["x3"] ** 5 / (1 + np.exp(df["x0"]))
            df["x7"] = 5 * np.arctan(df["x0"])
            df["x8"] = -2 * np.exp(df["x1"] ** 3)

        if classification:
            radius = df["x0"] ** 2 + df["x1"] ** 2 + df["x2"] ** 2 + df["x3"] ** 2
            df["y"] = ((radius > 4) & (radius < 16)).astype(int)
        else:
            df["y"] = (-2 * np.sin(df["x0"]) + np.maximum(df["x1"], 0)
                       + df["x2"] + np.exp(-df["x3"]))
            df["y"] += np.random.normal(0, 0.1, size)
    finally:
        np.random.set_state(rng_state)
    return df


def is_valid(selected):
    """True if the subset (feature indices) is valid in the sense of Definition 1.

    It must contain at least one feature of every pair (x0, x7), (x1, x8),
    (x2, x5), (x3, x6) and none of the noise features x4 and x9.
    """
    names = {FEATURES[i] for i in selected}
    if names & {"x4", "x9"}:
        return False
    return all(a in names or b in names for a, b in REDUNDANT_PAIRS.items())


def is_optimal(selected):
    """True if the subset is valid and has the minimal size four (Definition 3)."""
    return len(selected) == 4 and is_valid(selected)
