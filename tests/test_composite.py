import pytest
import numpy as np
import xarray as xr
from PyConv import composite


def test_roll_and_slice(sample_dataset):
    ds = sample_dataset
    arr = ds.TABS.isel(time=0, z=0, y=0)
    res = composite._roll_and_slice(
        arr=arr,
        dim1="x",
        ix=64,
        cx=64,
        sw=20,
        nx=len(ds.x),
        periodic=True,
    )
    assert res is not None
    assert len(res) == 41


def test_composite(sample_dataset):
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


def test_composite_mask(sample_dataset):
    ds = sample_dataset
    dim1, dim2 = "x", "y"
    mask = ds.QR.isel(time=0, z=0) > 1e-4
    centers = mask

    comp_mask, n, nvalid, ntrue = composite._composite_mask(
        dim1=dim1,
        dim2=dim2,
        mask=mask,
        centers=centers,
        sw=20,
        periodic=True,
        verbose=False,
    )
    assert comp_mask is not None
    assert n >= 0


def test_composite_times(sample_dataset):
    ds = sample_dataset
    dim1, dim2, dim3, dim_time = "x", "y", "z", "time"
    field = ds.TABS - ds.TABS.mean(dim=[dim1, dim2])
    prec = ds.QR.isel(z=0)
    centers = prec >= prec.quantile(0.99, dim=[dim1, dim2])

    count, comp = composite._composite_times(
        dim_transect1=dim1,
        dim_transect2=dim3,
        dim_fixed=dim2,
        dim_time=dim_time,
        field=field.sel(z=slice(None, 3000)),
        centers=centers,
        sw=20,
        periodic=True,
        verbose=False,
        progress_bar=False,
    )
    assert comp is not None
    assert count >= 0

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
