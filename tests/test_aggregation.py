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
