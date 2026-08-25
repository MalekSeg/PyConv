import pytest
import numpy as np
import xarray as xr
from PyConv import aggregation


def test_iorg():
    mask = np.zeros((30, 30), dtype=bool)
    mask[5, 5] = True
    mask[15, 15] = True
    mask[25, 25] = True

    iorg_val = aggregation._iorg(mask=mask, periodic=False)
    assert isinstance(iorg_val, (float, np.floating))
    assert 0.0 <= iorg_val <= 1.0


def test_iorg_alltimes():
    nt, ny, nx = 3, 20, 20
    time = np.arange(nt)
    y = np.arange(ny)
    x = np.arange(nx)

    mask = xr.DataArray(
        np.zeros((nt, ny, nx), dtype=bool),
        dims=["time", "y", "x"],
        coords={"time": time, "y": y, "x": x},
    )
    mask.values[0, 5, 5] = True
    mask.values[0, 10, 10] = True
    mask.values[1, 2, 2] = True
    mask.values[1, 8, 8] = True
    mask.values[2, 3, 3] = True
    mask.values[2, 9, 9] = True

    iorg_series = aggregation._iorg_alltimes(
        mask=mask,
        dim_time="time",
        periodic=False,
        verbose=False,
        progress_bar=False,
    )
    assert len(iorg_series) == nt
    assert not np.isnan(iorg_series.values).all()


def test_Lorg():
    mask = np.zeros((40, 40), dtype=bool)
    mask[5:7, 5:7] = True
    mask[15:17, 15:17] = True
    mask[25:27, 25:27] = True

    dxy = 100.0
    rmax = 4000.0
    bins = np.linspace(0, 4000, 40)

    lorg, iorg = aggregation._Lorg(
        dxy=dxy,
        mask=mask,
        rmax=rmax,
        bins=bins,
        periodic_BCs=True,
    )
    assert isinstance(lorg, (float, np.floating))
    assert isinstance(iorg, (float, np.floating))


def test_Lorg_alltimes():
    nt, ny, nx = 2, 30, 30
    time = np.arange(nt)
    x = np.linspace(0, 3000, nx)
    y = np.linspace(0, 3000, ny)

    mask = xr.DataArray(
        np.zeros((nt, ny, nx), dtype=bool),
        dims=["time", "y", "x"],
        coords={"time": time, "y": y, "x": x},
    )
    mask.values[0, 5:7, 5:7] = True
    mask.values[0, 15:17, 15:17] = True
    mask.values[1, 8:10, 8:10] = True
    mask.values[1, 20:22, 20:22] = True

    lorg_da, iorg_da = aggregation._Lorg_alltimes(
        mask=mask,
        dim_x="x",
        dim_time="time",
        periodic_BCs=True,
        verbose=False,
        progress_bar=False,
    )
    assert len(lorg_da) == nt
    assert len(iorg_da) == nt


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


def test_squallorg_alltimes():
    time = np.arange(3)
    var = xr.DataArray([0.2, 0.6, 0.7], dims=["time"], coords={"time": time})
    lorg = xr.DataArray([0.3, 0.8, 0.9], dims=["time"], coords={"time": time})

    state_da, score_da = aggregation._squallorg_alltimes(
        dim_time="time",
        var=var,
        Lorg=lorg,
        thresh_org=0.5,
        thresh_var=0.5,
        verbose=False,
        progress_bar=False,
    )
    assert len(state_da) == 3
    assert len(score_da) == 3
    assert state_da.values[1] == "squall"
