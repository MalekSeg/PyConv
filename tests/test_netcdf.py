import pytest
import os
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


def test_standardize_var_names():
    ds = xr.Dataset(
        data_vars={
            "temperature": (("x",), np.array([300.0, 301.0])),
        }
    )
    ds_renamed = netcdf._standardize_var_names(
        ds,
        vars={"T": "temperature"},
        verbose=False,
    )
    assert "T" in ds_renamed.data_vars


def test_lonlat_conversions():
    ds = xr.Dataset(
        data_vars={"temp": (("lat", "lon"), np.zeros((4, 4)))},
        coords={"lat": np.linspace(10, 15, 4), "lon": np.linspace(-60, -55, 4)},
    )
    ds_xy = netcdf._lonlat_to_xy(ds, lon="lon", lat="lat", verbose=False)
    assert "x" in ds_xy.coords
    assert "y" in ds_xy.coords

    ds_back = netcdf._xy_to_lonlat(ds_xy)
    assert "lon" in ds_back.coords
    assert "lat" in ds_back.coords


def test_write_nc(tmp_path):
    ds = xr.Dataset(
        data_vars={"val": (("x",), np.arange(5))},
        coords={"x": np.arange(5)},
    )
    netcdf._write_nc(ds, filename="test_output", savepath=str(tmp_path))
    assert os.path.exists(tmp_path / "test_output.nc")

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
