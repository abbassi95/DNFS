import numpy as np
import pytest

from dnfs.synthetic import FEATURES, generate_data, is_optimal, is_valid


def test_linear_dependencies():
    df = generate_data(linear=True)
    np.testing.assert_allclose(df["x5"], 6 * df["x2"])
    np.testing.assert_allclose(df["x6"], -0.5 * df["x3"])
    np.testing.assert_allclose(df["x7"], 5 * df["x0"])
    np.testing.assert_allclose(df["x8"], -2 * df["x1"])


def test_nonlinear_dependencies():
    df = generate_data(linear=False)
    np.testing.assert_allclose(df["x5"], df["x2"] ** 3)
    np.testing.assert_allclose(df["x6"], -0.5 * df["x3"] ** 5 / (1 + np.exp(df["x0"])))
    np.testing.assert_allclose(df["x7"], 5 * np.arctan(df["x0"]))
    np.testing.assert_allclose(df["x8"], -2 * np.exp(df["x1"] ** 3))


def test_regression_target_noise():
    df = generate_data()
    clean = -2 * np.sin(df["x0"]) + np.maximum(df["x1"], 0) + df["x2"] + np.exp(-df["x3"])
    assert np.std(df["y"] - clean) == pytest.approx(0.1, abs=0.01)


def test_classification_balance():
    df = generate_data(classification=True)
    assert set(df["y"].unique()) == {0, 1}
    # Section 4.1: about 60 % ones under Eq. (6); the labels here are its complement.
    assert 0.3 < df["y"].mean() < 0.5


def test_same_seed_same_data_and_global_state_untouched():
    np.random.seed(1)
    before = np.random.rand()
    np.random.seed(1)
    a = generate_data(seed=3)
    after = np.random.rand()
    b = generate_data(seed=3)
    assert a.equals(b)
    assert before == after
    assert list(a.columns) == FEATURES + ["y"]


def test_subset_definitions():
    assert is_optimal([0, 1, 2, 3])
    assert is_optimal([5, 6, 7, 8])
    assert is_optimal([1, 3, 5, 7])
    assert is_valid([0, 1, 2, 3, 7]) and not is_optimal([0, 1, 2, 3, 7])
    assert not is_valid([0, 1, 2, 4])
    assert not is_valid([0, 1, 2, 3, 9])
    assert not is_valid([0, 7, 2, 3])
