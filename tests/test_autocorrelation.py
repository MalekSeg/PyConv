import pytest
import numpy as np
import xarray as xr
from PyConv import autocorrelation


def test_rotate_sigma():
    sigma = np.array([[1.0, 0.0], [0.0, 1.0]])
    theta = np.pi / 4
    rot_sig = autocorrelation._rotate_sigma(sigma=sigma, theta=theta)
    assert rot_sig.shape == (2, 2)
    assert np.isclose(np.linalg.det(rot_sig), 1.0)


def test_multivariate_gaussian():
    x = np.linspace(-2, 2, 10)
    y = np.linspace(-2, 2, 10)
    xx, yy = np.meshgrid(x, y)
    pos = np.empty(xx.shape + (2,))
    pos[:, :, 0] = xx
    pos[:, :, 1] = yy

    mu = np.array([0.0, 0.0])
    sigma = np.array([[1.0, 0.0], [0.0, 1.0]])
    gauss = autocorrelation._multivariate_gaussian(pos=pos, mu=mu, sigma=sigma)
    assert gauss.shape == (10, 10)
    assert gauss.max() > 0


def test_1d_profiles():
    x = np.linspace(-5, 5, 51)
    g = autocorrelation.gaussian_1d(x, amplitude=1.0, mean=0.0, std=1.0)
    assert len(g) == 51
    assert np.isclose(g.max(), 1.0)

    l = autocorrelation.lorentzian_1d(x, amplitude=1.0, mean=0.0, gamma=1.0)
    assert len(l) == 51
    assert np.isclose(l.max(), 1.0)

    v = autocorrelation.voigt_1d(x, amplitude=1.0, mean=0.0, sigma=1.0, gamma=1.0)
    assert len(v) == 51
    assert v.max() > 0


def test_normalized_autocorrelation():
    image = np.random.RandomState(42).randn(16, 16)
    ac = autocorrelation._normalized_autocorrelation(image=image, verbose=False)
    assert ac.shape == image.shape
    assert np.isclose(np.max(ac), 1.0)


def test_normalized_autocorrelation_alltimes():
    nt, ny, nx = 2, 16, 16
    time = np.arange(nt)
    y = np.arange(ny)
    x = np.arange(nx)

    data = xr.DataArray(
        np.random.RandomState(42).randn(nt, ny, nx),
        dims=["time", "y", "x"],
        coords={"time": time, "y": y, "x": x},
    )
    ac_all = autocorrelation._normalized_autocorrelation_alltimes(
        image=data,
        dim_x="x",
        dim_y="y",
        dim_time="time",
        verbose=False,
        progress_bar=False,
    )
    assert ac_all.shape == (nt, ny, nx)


def test_multi_angle_convolution():
    ac = np.zeros((20, 20))
    ac[9:11, :] = 1.0  # Horizontal ridge
    theta_range = np.linspace(0, np.pi, 20)
    mu = np.array([0.0, 0.0])
    sigma = np.array([[1.0, 0.0], [0.0, 1.0]])

    gaussians, conv = autocorrelation._multi_angle_convolution(
        autocorrelation=ac,
        theta_range_rad=theta_range,
        mu=mu,
        sigma=sigma,
    )
    assert len(conv) == len(theta_range)


def test_eccentricity():
    ac = np.zeros((30, 30))
    # Draw an ellipse
    for i in range(30):
        for j in range(30):
            if ((i - 15) / 10)**2 + ((j - 15) / 5)**2 <= 1.0:
                ac[i, j] = 1.0

    ecc, mask = autocorrelation._eccentricity(image=ac, threshold=0.5, verbose=False)
    assert isinstance(ecc, (float, np.floating))
    assert ecc > 0
