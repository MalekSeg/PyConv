import pytest
import numpy as np
import xarray as xr
from PyConv import composite


def test_roll_and_slice():
    arr = xr.DataArray(
        np.arange(20),
        dims=["x"],
        coords={"x": np.arange(20)},
    )
    res = composite._roll_and_slice(
        arr=arr,
        dim1="x",
        ix=10,
        cx=10,
        sw=5,
        nx=20,
        periodic=True,
    )
    assert res is not None
    assert len(res) == 11


def test_composite():
    x = np.linspace(-5000, 5000, 21)
    y = np.linspace(-5000, 5000, 21)
    field = xr.DataArray(
        np.random.RandomState(42).randn(21, 21),
        dims=["y", "x"],
        coords={"y": y, "x": x},
        name="T_anomaly",
    )
    centers = xr.DataArray(
        np.zeros((21, 21), dtype=bool),
        dims=["y", "x"],
        coords={"y": y, "x": x},
    )
    centers.values[10, 10] = True
    centers.values[5, 5] = True

    count, comp = composite._composite(
        dim_transect1="x",
        dim_transect2="y",
        dim_fixed="y",
        field=field,
        centers=centers,
        sw=5,
        periodic=True,
        verbose=False,
    )
    assert count == 2
    assert comp is not None


def test_composite_mask():
    x = np.linspace(-5000, 5000, 21)
    y = np.linspace(-5000, 5000, 21)
    mask = xr.DataArray(
        np.zeros((21, 21), dtype=bool),
        dims=["y", "x"],
        coords={"y": y, "x": x},
    )
    mask.values[10, 8:13] = True

    centers = xr.DataArray(
        np.zeros((21, 21), dtype=bool),
        dims=["y", "x"],
        coords={"y": y, "x": x},
    )
    centers.values[10, 10] = True

    comp_mask, n, nvalid, ntrue = composite._composite_mask(
        dim1="x",
        dim2="y",
        mask=mask,
        centers=centers,
        sw=5,
        periodic=True,
        verbose=False,
    )
    assert comp_mask is not None
    assert n == 1


def test_composite_times():
    nt, ny, nx = 2, 21, 21
    time = np.arange(nt)
    x = np.linspace(-5000, 5000, nx)
    y = np.linspace(-5000, 5000, ny)
    z = np.linspace(0, 3000, 5)

    field = xr.DataArray(
        np.random.RandomState(42).randn(nt, 5, ny, nx),
        dims=["time", "z", "y", "x"],
        coords={"time": time, "z": z, "y": y, "x": x},
        name="W",
        attrs={"units": "m/s"},
    )
    centers = xr.DataArray(
        np.zeros((nt, ny, nx), dtype=bool),
        dims=["time", "y", "x"],
        coords={"time": time, "y": y, "x": x},
    )
    centers.values[0, 10, 10] = True
    centers.values[1, 5, 5] = True

    count, comp = composite._composite_times(
        dim_transect1="x",
        dim_transect2="z",
        dim_fixed="y",
        dim_time="time",
        field=field,
        centers=centers,
        sw=5,
        periodic=True,
        verbose=False,
        progress_bar=False,
    )
    assert count == 2
    assert comp is not None
