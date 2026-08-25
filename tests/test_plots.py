import pytest
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PyConv import plots


def test_build_title(sample_dataset):
    ds = sample_dataset
    title = plots._build_title(data=ds.TABS, dim_time="time", dim_z="z", it=0, iz=1)
    assert "TABS" in title


def test_create_discrete_colormap():
    cmap = plots._create_discrete_colormap("Blues", num_colors=4)
    assert cmap is not None


def test_make_xarray_plottable(sample_dataset):
    ds = sample_dataset
    da = ds.TABS.isel(time=0, z=0)
    res = plots._make_xarray_plottable(coords=["time", "z", "y", "x"], xarray=da)
    assert "time" in res.dims
    assert "z" in res.dims


def test_map(sample_dataset):
    ds = sample_dataset
    da = ds.TABS.isel(time=0, z=0)
    fig, ax, cbar = plots._map(
        x=ds.x / 1e3,
        y=ds.y / 1e3,
        data=da,
    )
    assert fig is not None
    assert ax is not None
    plt.close(fig)

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
