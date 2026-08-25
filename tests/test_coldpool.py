import pytest
import numpy as np
import xarray as xr
from PyConv import coldpool


def test_potential_temperature():
    T = xr.DataArray(np.array([280.0]), dims=["x"], coords={"x": [0]})
    P = xr.DataArray(np.array([85000.0]), dims=["x"], coords={"x": [0]})
    theta = coldpool._potential_temperature(T=T, P=P, P0=100000.0, Rd=287, Cp=1006, verbose=False)
    K = 287.0 / 1006.0
    expected = 280.0 * (100000.0 / 85000.0) ** K
    assert np.isclose(theta.values[0], expected, rtol=1e-3)


def test_virtual_potential_temperature():
    theta = xr.DataArray(np.array([300.0]), dims=["x"], coords={"x": [0]})
    QV = xr.DataArray(np.array([0.015]), dims=["x"], coords={"x": [0]})
    theta_v = coldpool._virtual_potential_temperature(QV=QV, theta=theta, verbose=False)
    expected = 300.0 * (1.0 + 0.608 * 0.015)
    assert np.isclose(theta_v.values[0], expected, rtol=1e-3)


def test_hmix():
    nz, ny, nx = 10, 5, 5
    z = np.linspace(100, 3000, nz)
    y = np.linspace(0, 10000, ny)
    x = np.linspace(0, 10000, nx)

    thtv_profile = np.array([300.0, 300.1, 300.2, 301.0, 303.0, 305.0, 307.0, 309.0, 311.0, 313.0])
    thtv = xr.DataArray(
        np.tile(thtv_profile.reshape(nz, 1, 1), (1, ny, nx)),
        dims=["z", "y", "x"],
        coords={"z": z, "y": y, "x": x},
    )
    rho = xr.DataArray(
        np.ones((nz, ny, nx)) * 1.2,
        dims=["z", "y", "x"],
        coords={"z": z, "y": y, "x": x},
    )

    theta_v_tilde = coldpool._theta_v_tilde(
        dim_z="z",
        rho=rho,
        theta_v=thtv,
        zmax=3000,
        verbose=False,
    )

    hmix = coldpool._hmix(
        dim_z="z",
        theta_v=thtv,
        theta_v_tilde=theta_v_tilde,
        threshold_hmix=0.2,
        zmax=2500,
        interpolate=False,
        verbose=False,
    )
    assert hmix.shape == (ny, nx)
    assert (hmix.values > 0).all()


def test_interp_z1d():
    z = np.array([0, 100, 200, 300])
    vals = xr.DataArray(
        np.tile(np.array([10.0, 20.0, 30.0, 40.0]).reshape(4, 1, 1), (1, 2, 2)),
        dims=["z", "y", "x"],
        coords={"z": z, "y": [0, 1], "x": [0, 1]},
    )
    v_at_150 = coldpool._interp_z1D(dim_z="z", variable=vals, z_interp=150.0)
    assert v_at_150.shape == (2, 2)
    assert np.isclose(v_at_150.values[0, 0], 25.0)


def test_differentiate():
    y = np.linspace(0, 1000, 11)
    x = np.linspace(0, 1000, 11)
    field = np.tile(x, (11, 1))
    df_dy, df_dx = coldpool._differentiate_yx_linear(variable=field, y=y, x=x)
    assert np.allclose(df_dy, 0.0)
    assert np.allclose(df_dx, 1.0)


def test_vorticity():
    nz, ny, nx = 4, 8, 8
    z = np.linspace(0, 3000, nz)
    y = np.linspace(0, 8000, ny)
    x = np.linspace(0, 8000, nx)
    U = xr.DataArray(np.zeros((nz, ny, nx)), dims=["z", "y", "x"], coords={"z": z, "y": y, "x": x})
    V = xr.DataArray(np.zeros((nz, ny, nx)), dims=["z", "y", "x"], coords={"z": z, "y": y, "x": x})
    W = xr.DataArray(np.zeros((nz, ny, nx)), dims=["z", "y", "x"], coords={"z": z, "y": y, "x": x})
    
    vx, vy, vz = coldpool._vorticity(dim_x="x", dim_y="y", dim_z="z", U=U, V=V, W=W, verbose=False)
    assert vx.shape == (nz - 1, ny, nx)
    assert vy.shape == (nz - 1, ny, nx)
    assert vz.shape == (nz - 1, ny, nx)
