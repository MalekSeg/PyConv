import pytest
import numpy as np
import xarray as xr
from PyConv import coldpool, physics


def test_potential_temperature(sample_dataset):
    ds = sample_dataset
    theta = coldpool._potential_temperature(
        T=ds.TABS, P=ds.p + ds.PP, P0=100000.0, Rd=287, Cp=1006, verbose=False
    )
    assert theta.shape == ds.TABS.shape
    assert (theta.values > 0).all()


def test_virtual_potential_temperature(sample_dataset):
    ds = sample_dataset
    theta = coldpool._potential_temperature(
        T=ds.TABS, P=ds.p + ds.PP, P0=100000.0, Rd=287, Cp=1006, verbose=False
    )
    theta_v = coldpool._virtual_potential_temperature(QV=ds.QV, theta=theta, verbose=False)
    assert theta_v.shape == ds.TABS.shape
    assert (theta_v.values > 0).all()


def test_hmix(sample_dataset):
    ds = sample_dataset
    rho = physics._density(T=ds.TABS.isel(time=0), P=(ds.p + ds.PP).isel(time=0), verbose=False)
    theta = coldpool._potential_temperature(
        T=ds.TABS.isel(time=0), P=(ds.p + ds.PP).isel(time=0), verbose=False
    )
    theta_v = coldpool._virtual_potential_temperature(QV=ds.QV.isel(time=0), theta=theta, verbose=False)

    theta_v_tilde = coldpool._theta_v_tilde(
        dim_z="z",
        rho=rho,
        theta_v=theta_v,
        zmax=3000,
        verbose=False,
    )

    hmix = coldpool._hmix(
        dim_z="z",
        theta_v=theta_v,
        theta_v_tilde=theta_v_tilde,
        threshold_hmix=0.2,
        zmax=2500,
        interpolate=False,
        verbose=False,
    )
    assert hmix.shape == (len(ds.y), len(ds.x))
    assert (hmix.values > 0).all()


def test_interp_z1d(sample_dataset):
    ds = sample_dataset
    vals = ds.TABS.isel(time=0)
    v_at_1500 = coldpool._interp_z1D(dim_z="z", variable=vals, z_interp=1500.0)
    assert v_at_1500.shape == (len(ds.y), len(ds.x))


def test_differentiate(sample_dataset):
    ds = sample_dataset
    field = ds.TABS.isel(time=0, z=0).values
    df_dy, df_dx = coldpool._differentiate_yx_linear(variable=field, y=ds.y.values, x=ds.x.values)
    assert df_dy.shape == field.shape
    assert df_dx.shape == field.shape


def test_vorticity(sample_dataset):
    ds = sample_dataset
    U = ds.U.isel(time=0)
    V = ds.V.isel(time=0)
    W = ds.W.isel(time=0)
    
    vx, vy, vz = coldpool._vorticity(dim_x="x", dim_y="y", dim_z="z", U=U, V=V, W=W, verbose=False)
    assert vx.shape[1:] == (len(ds.y), len(ds.x))
    assert vy.shape[1:] == (len(ds.y), len(ds.x))
    assert vz.shape[1:] == (len(ds.y), len(ds.x))
    assert vx.shape[0] > 0


def test_launch_algorithm(sample_dataset):
    ds = sample_dataset
    dim_x, dim_y, dim_z = "x", "y", "z"
    profile = ds.U.mean(dim=[dim_x, dim_y], skipna=True)
    U_anomaly = ds.U - profile

    algo = coldpool._launch_algorithm(
        dim_x=dim_x,
        dim_y=dim_y,
        dim_z=dim_z,
        T=ds.TABS.isel(time=0),
        P=(ds.p + ds.PP).isel(time=0),
        U=ds.U.isel(time=0),
        V=ds.V.isel(time=0),
        QV=ds.QV.isel(time=0),
        U_anomaly=U_anomaly.isel(time=0),
        verbose=False,
    )
    assert algo is not None
    assert "hmix" in algo
    assert "GUST" in algo
    assert "DENS" in algo
    assert "hcp" in algo


def test_launch_algorithm_alltimes(sample_dataset):
    ds = sample_dataset
    dim_x, dim_y, dim_z, dim_time = "x", "y", "z", "time"
    profile = ds.U.mean(dim=[dim_x, dim_y], skipna=True)
    U_anomaly = ds.U - profile

    algo = coldpool._launch_algorithm_alltimes(
        dim_x=dim_x,
        dim_y=dim_y,
        dim_z=dim_z,
        dim_time=dim_time,
        T=ds.TABS,
        P=ds.p + ds.PP,
        U=ds.U,
        V=ds.V,
        QV=ds.QV,
        U_anomaly=U_anomaly,
        verbose=False,
        progress_bar=False,
    )
    assert algo is not None
    assert "hmix" in algo
    assert "GUST" in algo
    assert "DENS" in algo
    assert "hcp" in algo
    assert len(algo.time) == len(ds.time)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
