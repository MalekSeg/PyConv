import pytest
import numpy as np
import xarray as xr
from PyConv import updraft


def test_compute_cell_area():
    x = np.linspace(0, 1000, 11)
    y = np.linspace(0, 1000, 11)
    area = updraft.compute_cell_area(x, y, edge=False)
    assert area.shape == (11, 11)
    assert np.all(area > 0)


def test_updraft_detection():
    x = np.linspace(0, 10000, 20)
    y = np.linspace(0, 10000, 20)
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:8, 5:8] = True
    mask[12:15, 12:15] = True

    UP, nUP, dUP, sUPtot, sUPavg, sUPstd = updraft._updraft(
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


def test_Mb():
    nz, ny, nx = 4, 10, 10
    z = np.linspace(0, 3000, nz)
    y = np.linspace(0, 5000, ny)
    x = np.linspace(0, 5000, nx)

    up_mask = xr.DataArray(
        np.zeros((ny, nx), dtype=int),
        dims=["y", "x"],
        coords={"y": y, "x": x},
    )
    up_mask.values[3:6, 3:6] = 1

    rho = xr.DataArray(
        np.ones((nz, ny, nx)) * 1.2,
        dims=["z", "y", "x"],
        coords={"z": z, "y": y, "x": x},
    )
    W = xr.DataArray(
        np.ones((nz, ny, nx)) * 2.0,
        dims=["z", "y", "x"],
        coords={"z": z, "y": y, "x": x},
    )

    mb = updraft._Mb(updraft=up_mask, rho=rho, W=W)
    assert mb.shape == (nz, ny, nx)
    assert mb.isel(z=0, y=4, x=4).item() > 0


def test_Mb_alltimes():
    nt, nz, ny, nx = 2, 4, 10, 10
    time = np.arange(nt)
    z = np.linspace(0, 3000, nz)
    y = np.linspace(0, 5000, ny)
    x = np.linspace(0, 5000, nx)

    up_mask = xr.DataArray(
        np.zeros((nt, ny, nx), dtype=int),
        dims=["time", "y", "x"],
        coords={"time": time, "y": y, "x": x},
    )
    up_mask.values[:, 3:6, 3:6] = 1

    rho = xr.DataArray(
        np.ones((nt, nz, ny, nx)) * 1.2,
        dims=["time", "z", "y", "x"],
        coords={"time": time, "z": z, "y": y, "x": x},
    )
    W = xr.DataArray(
        np.ones((nt, nz, ny, nx)) * 2.0,
        dims=["time", "z", "y", "x"],
        coords={"time": time, "z": z, "y": y, "x": x},
    )

    mb_all = updraft._Mb_alltimes(
        x=xr.DataArray(x, dims=["x"], coords={"x": x}),
        y=xr.DataArray(y, dims=["y"], coords={"y": y}),
        z=xr.DataArray(z, dims=["z"], coords={"z": z}),
        time=xr.DataArray(time, dims=["time"], coords={"time": time}),
        W=W,
        rho=rho,
        updraft=up_mask,
        verbose=False,
    )
    assert mb_all.shape == (nt, nz, ny, nx)
