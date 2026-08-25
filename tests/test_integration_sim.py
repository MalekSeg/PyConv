import pytest
import numpy as np
import xarray as xr
from PyConv import physics, coldpool, updraft, aggregation, autocorrelation, composite, plots


def test_real_physics(sample_dataset):
    ds = sample_dataset
    rho = physics._density(T=ds.TABS, P=ds.p + ds.PP, verbose=False)
    assert rho.shape == ds.TABS.shape
    assert (rho.values > 0).all()

    pw = physics._precipitable_water(dim_z="z", QV=ds.QV, rho=rho, verbose=False)
    assert pw.shape == (len(ds.time), len(ds.y), len(ds.x))
    assert (pw.values > 0).all()

    precip = physics._precipitation(QR=ds.QR, rho=rho, verbose=False)
    assert precip.shape == ds.QR.shape


def test_real_coldpool_launch_algorithm(sample_dataset):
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


def test_real_updraft_detection(sample_dataset):
    ds = sample_dataset
    UP, nUP, dUP, sUPtot, sUPavg, sUPstd = updraft._updraft_alltimes(
        method="Tompkins",
        dim_x="x",
        dim_y="y",
        dim_z="z",
        dim_time="time",
        P=ds.p + ds.PP,
        W=ds.W,
        periodic=True,
        merge=True,
        verbose=False,
        progress_bar=False,
    )
    assert UP.shape == (len(ds.time), len(ds.y), len(ds.x))
    assert len(nUP) == len(ds.time)


def test_real_aggregation_indices(sample_dataset):
    ds = sample_dataset
    # Threshold precipitation at 99th percentile to get convective objects
    prec = ds.QR.isel(z=0)
    prec_q = prec.quantile(0.99, dim=["x", "y"])
    mask = prec > prec_q

    iorg = aggregation._iorg_alltimes(
        mask=mask,
        dim_time="time",
        periodic=True,
        verbose=False,
        progress_bar=False,
    )
    assert len(iorg) == len(ds.time)
    assert not np.isnan(iorg.values).all()


def test_real_autocorrelation(sample_dataset):
    ds = sample_dataset
    image = ds.TABS.isel(time=0, z=0)
    ac = autocorrelation._normalized_autocorrelation(image=image.values, verbose=False)
    assert ac.shape == image.shape
    assert np.isclose(np.max(ac), 1.0)


def test_real_composite(sample_dataset):
    ds = sample_dataset
    dim1, dim2, dim3 = "x", "y", "z"
    field = ds.TABS - ds.TABS.mean(dim=[dim1, dim2])
    prec = ds.QR.isel(z=0)
    centers = prec >= prec.quantile(0.99, dim=[dim1, dim2])

    count, comp = composite._composite(
        dim_transect1=dim1,
        dim_transect2=dim3,
        dim_fixed=dim2,
        field=field.isel(time=0).sel(z=slice(None, 3000)),
        centers=centers.isel(time=0),
        sw=20,
        periodic=True,
        verbose=False,
    )
    assert comp is not None
    assert count >= 0


def test_real_plotting(sample_dataset):
    ds = sample_dataset
    t_slice = ds.TABS.isel(time=0, z=0)
    fig, ax, cbar = plots._map(
        x=ds.x / 1e3,
        y=ds.y / 1e3,
        data=t_slice,
    )
    assert fig is not None
    assert ax is not None
