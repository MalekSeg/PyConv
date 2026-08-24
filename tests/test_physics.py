import pytest
import numpy as np
import xarray as xr
from pyconv import physics


def test_density():
    T = xr.DataArray(np.array([300.0]), dims=["x"], coords={"x": [0]})
    P = xr.DataArray(np.array([100000.0]), dims=["x"], coords={"x": [0]})
    rho = physics._density(T=T, P=P, Rd=287, verbose=False)
    expected = 100000.0 / (287.0 * 300.0)
    assert np.isclose(rho.values[0], expected, rtol=1e-3)


def test_precipitable_water():
    z = np.array([0, 1000, 2000])
    QV = xr.DataArray(
        np.ones((3, 4, 4)) * 0.01,
        dims=["z", "y", "x"],
        coords={"z": z, "y": np.arange(4), "x": np.arange(4)},
    )
    rho = xr.DataArray(
        np.ones((3, 4, 4)) * 1.2,
        dims=["z", "y", "x"],
        coords={"z": z, "y": np.arange(4), "x": np.arange(4)},
    )
    pw = physics._precipitable_water(dim_z="z", QV=QV, rho=rho, verbose=False)
    assert pw.shape == (4, 4)
    assert (pw.values > 0).all()


def test_precipitation():
    QR = xr.DataArray(
        np.ones((4, 4)) * 0.001,
        dims=["y", "x"],
        coords={"y": np.arange(4), "x": np.arange(4)},
    )
    rho = xr.DataArray(
        np.ones((4, 4)) * 1.2,
        dims=["y", "x"],
        coords={"y": np.arange(4), "x": np.arange(4)},
    )
    precip = physics._precipitation(QR=QR, rho=rho, verbose=False)
    assert precip.shape == (4, 4)
    assert (precip.values > 0).all()
