import pytest
import numpy as np
import xarray as xr
from pyconv import autocorrelation


def test_rotate_sigma():
    sigma = np.array([[1.0, 0.0], [0.0, 1.0]])
    theta = np.pi / 4
    rot_sig = autocorrelation._rotate_sigma(sigma=sigma, theta=theta)
    assert rot_sig.shape == (2, 2)
    assert np.isclose(np.linalg.det(rot_sig), 1.0)


def test_normalized_autocorrelation():
    image = np.random.RandomState(42).randn(16, 16)
    ac = autocorrelation._normalized_autocorrelation(image=image, verbose=False)
    assert ac.shape == image.shape
    assert np.isclose(np.max(ac), 1.0)
