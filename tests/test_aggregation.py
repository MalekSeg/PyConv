import pytest
import numpy as np
import xarray as xr
from PyConv import aggregation


def test_iorg(sample_dataset):
    ds = sample_dataset
    prec = ds.QR.isel(time=0, z=0)
    mask = (prec > prec.quantile(0.99, dim=["x", "y"])).values

    iorg_val = aggregation._iorg(mask=mask, periodic=True)
    assert isinstance(iorg_val, (float, np.floating))
    assert 0.0 <= iorg_val <= 1.0


def test_iorg_alltimes(sample_dataset):
    ds = sample_dataset
    prec = ds.QR.isel(z=0)
    mask = prec > prec.quantile(0.99, dim=["x", "y"])

    iorg_series = aggregation._iorg_alltimes(
        mask=mask,
        dim_time="time",
        periodic=True,
        verbose=False,
        progress_bar=False,
    )
    assert len(iorg_series) == len(ds.time)
    assert not np.isnan(iorg_series.values).all()


def test_Lorg(sample_dataset):
    ds = sample_dataset
    prec = ds.QR.isel(time=0, z=0)
    mask = (prec > prec.quantile(0.99, dim=["x", "y"])).values

    dxy = float(ds.x.diff("x").mean().item())
    rmax = float(ds.x.max().item())
    bins = ds.x.values

    lorg, iorg = aggregation._Lorg(
        dxy=dxy,
        mask=mask,
        rmax=rmax,
        bins=bins,
        periodic_BCs=True,
    )
    assert isinstance(lorg, (float, np.floating))
    assert isinstance(iorg, (float, np.floating))


def test_Lorg_alltimes(sample_dataset):
    ds = sample_dataset
    prec = ds.QR.isel(z=0)
    mask = prec > prec.quantile(0.99, dim=["x", "y"])

    lorg_da, iorg_da = aggregation._Lorg_alltimes(
        mask=mask,
        dim_x="x",
        dim_time="time",
        periodic_BCs=True,
        verbose=False,
        progress_bar=False,
    )
    assert len(lorg_da) == len(ds.time)
    assert len(iorg_da) == len(ds.time)


def test_squallorg():
    state, score = aggregation._squallorg(
        var=0.6,
        Lorg=0.7,
        thresh_org=0.5,
        thresh_var=0.5,
        verbose=False,
    )
    assert state == "squall"
    assert np.isclose(score, 1.3)


def test_squallorg_alltimes(sample_dataset):
    ds = sample_dataset
    time = ds.time
    var = xr.DataArray(np.full(len(time), 0.6), dims=["time"], coords={"time": time})
    lorg = xr.DataArray(np.full(len(time), 0.8), dims=["time"], coords={"time": time})

    state_da, score_da = aggregation._squallorg_alltimes(
        dim_time="time",
        var=var,
        Lorg=lorg,
        thresh_org=0.5,
        thresh_var=0.5,
        verbose=False,
        progress_bar=False,
    )
    assert len(state_da) == len(time)
    assert len(score_da) == len(time)
    assert state_da.values[0] == "squall"

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
