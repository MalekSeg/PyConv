import pytest
import numpy as np
import xarray as xr
from PyConv import netcdf


def test_standardize_dim_names():
    ds = xr.Dataset(
        data_vars={"temp": (("latitude", "longitude"), np.zeros((5, 5)))},
        coords={"latitude": np.arange(5), "longitude": np.arange(5)},
    )
    ds_renamed = netcdf._standardize_dim_names(ds, dims={"y": "latitude", "x": "longitude"})
    assert "y" in ds_renamed.dims
    assert "x" in ds_renamed.dims


def test_standardize_units():
    ds = xr.Dataset(
        data_vars={
            "pres": (("x",), np.array([1000.0, 850.0])),
        }
    )
    ds_scaled = netcdf._standardize_units(
        ds,
        units={"pres": {"factor": 100, "to": "Pa"}},
        verbose=False,
    )
    assert np.allclose(ds_scaled["pres"].values, np.array([100000.0, 85000.0]))
