import pytest
import numpy as np
import xarray as xr
from PyConv import updraft


def test_updraft_detection():
    x = np.linspace(0, 10000, 20)
    y = np.linspace(0, 10000, 20)
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:8, 5:8] = True
    mask[12:15, 12:15] = True

    (UP, nUP, dUP, sUPtot, sUPavg, sUPstd) = updraft._updraft(
        mask_updraft=mask,
        x=x,
        y=y,
        merge=True,
        periodic=False,
        edge=False,
    )
    assert nUP == 2
    assert sUPtot > 0
    assert dUP > 0


def test_updraft_alltimes():
    nx, ny, nz, nt = 10, 10, 5, 2
    x = np.linspace(0, 5000, nx)
    y = np.linspace(0, 5000, ny)
    z = np.linspace(0, 4000, nz)
    time = np.arange(nt)

    # Pressure vertical profile decreasing with height
    p_profile = np.linspace(100000, 50000, nz)
    P = xr.DataArray(
        np.tile(p_profile.reshape(1, nz, 1, 1), (nt, 1, ny, nx)),
        dims=["time", "z", "y", "x"],
        coords={"time": time, "z": z, "y": y, "x": x},
    )
    W = xr.DataArray(
        np.zeros((nt, nz, ny, nx)),
        dims=["time", "z", "y", "x"],
        coords={"time": time, "z": z, "y": y, "x": x},
    )
    # Add updrafts
    W.values[:, :, 3:6, 3:6] = 2.5

    UP, nUP, dUP, sUPtot, sUPavg, sUPstd = updraft._updraft_alltimes(
        method="W",
        dim_x="x",
        dim_y="y",
        dim_z="z",
        dim_time="time",
        P=P,
        W=W,
        periodic=False,
        merge=False,
        verbose=False,
        progress_bar=False,
    )
    assert UP.shape == (nt, ny, nx)
    assert (nUP.values > 0).all()
