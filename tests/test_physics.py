import pytest
import numpy as np
import xarray as xr
from PyConv import physics


def test_density():
    T = xr.DataArray(np.array([300.0]), dims=["x"], coords={"x": [0]})
    P = xr.DataArray(np.array([100000.0]), dims=["x"], coords={"x": [0]})
    rho = physics._density(T=T, P=P, Rd=287, verbose=False)
    expected = 100000.0 / (287.0 * 300.0)
    assert np.isclose(rho.values[0], expected, rtol=1e-3)


def test_precipitable_water():
    z = np.array([100, 1000, 2000])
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


def test_sigma_PW():
    pw = xr.DataArray(
        np.random.RandomState(42).rand(10, 10),
        dims=["y", "x"],
        coords={"y": np.arange(10), "x": np.arange(10)},
    )
    sigma = physics._sigma_PW(PW=pw, dim_x="x", dim_y="y", verbose=False)
    assert sigma > 0


def test_liquid_water_path():
    z = np.array([100, 1000, 2000])
    QC = xr.DataArray(
        np.ones((3, 4, 4)) * 0.001,
        dims=["z", "y", "x"],
        coords={"z": z, "y": np.arange(4), "x": np.arange(4)},
    )
    rho = xr.DataArray(
        np.ones((3, 4, 4)) * 1.2,
        dims=["z", "y", "x"],
        coords={"z": z, "y": np.arange(4), "x": np.arange(4)},
    )
    lwp = physics._liquid_water_path(dim_z="z", QC=QC, rho=rho, verbose=False)
    assert lwp.shape == (4, 4)
    assert (lwp.values > 0).all()


def test_ice_water_path():
    z = np.array([100, 1000, 2000])
    QI = xr.DataArray(
        np.ones((3, 4, 4)) * 0.0005,
        dims=["z", "y", "x"],
        coords={"z": z, "y": np.arange(4), "x": np.arange(4)},
    )
    rho = xr.DataArray(
        np.ones((3, 4, 4)) * 1.2,
        dims=["z", "y", "x"],
        coords={"z": z, "y": np.arange(4), "x": np.arange(4)},
    )
    iwp = physics._ice_water_path(dim_z="z", QI=QI, rho=rho, verbose=False)
    assert iwp.shape == (4, 4)
    assert (iwp.values > 0).all()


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
