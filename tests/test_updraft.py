import pytest
import numpy as np
import xarray as xr
from PyConv import updraft, physics


def test_compute_cell_area(sample_dataset):
    ds = sample_dataset
    area = updraft.compute_cell_area(ds.x.values, ds.y.values, edge=False)
    assert area.shape == (len(ds.y), len(ds.x))
    assert np.all(area > 0)


def test_updraft_detection(sample_dataset):
    ds = sample_dataset
    mask = (ds.W.isel(time=0, z=5) > 1.0).values

    UP, nUP, dUP, sUPtot, sUPavg, sUPstd = updraft._updraft(
        mask_updraft=mask,
        x=ds.x.values,
        y=ds.y.values,
        merge=True,
        periodic=True,
        edge=False,
    )
    assert nUP >= 0
    assert sUPtot >= 0
    assert dUP >= 0


def test_updraft_alltimes(sample_dataset):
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


def test_Mb(sample_dataset):
    ds = sample_dataset
    rho = physics._density(T=ds.TABS, P=ds.p + ds.PP, verbose=False)
    up_mask = (ds.W.isel(time=0, z=5) > 1.0).astype(int)

    mb = updraft._Mb(updraft=up_mask, rho=rho.isel(time=0), W=ds.W.isel(time=0))
    assert mb.shape == (len(ds.z), len(ds.y), len(ds.x))


def test_Mb_alltimes(sample_dataset):
    ds = sample_dataset
    rho = physics._density(T=ds.TABS, P=ds.p + ds.PP, verbose=False)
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

    mb_all = updraft._Mb_alltimes(
        x=ds.x,
        y=ds.y,
        z=ds.z,
        time=ds.time,
        W=ds.W,
        rho=rho,
        updraft=UP,
        verbose=False,
    )
    assert mb_all is not None
    assert "time" in mb_all.dims

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
