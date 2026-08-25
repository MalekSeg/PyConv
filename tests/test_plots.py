import pytest
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PyConv import plots


def test_build_title():
    da = xr.DataArray(
        np.ones((2, 3, 4, 4)),
        dims=["time", "z", "y", "x"],
        coords={"time": np.array([0.0, 1.0]), "z": np.array([100.0, 500.0, 1000.0]), "y": np.arange(4), "x": np.arange(4)},
        name="Temperature",
    )
    title = plots._build_title(data=da, dim_time="time", dim_z="z", it=0, iz=1)
    assert "Temperature" in title
    assert "500" in title


def test_create_discrete_colormap():
    cmap = plots._create_discrete_colormap("Blues", num_colors=4)
    assert cmap is not None


def test_make_xarray_plottable():
    da = xr.DataArray(
        np.ones((4, 4)),
        dims=["y", "x"],
        coords={"y": np.arange(4), "x": np.arange(4)},
    )
    res = plots._make_xarray_plottable(coords=["time", "z", "y", "x"], xarray=da)
    assert "time" in res.dims
    assert "z" in res.dims


def test_map():
    da = xr.DataArray(
        np.random.RandomState(42).randn(10, 10),
        dims=["y", "x"],
        coords={"y": np.linspace(0, 10, 10), "x": np.linspace(0, 10, 10)},
        name="test_var",
    )
    fig, ax, cbar = plots._map(
        x=da.x,
        y=da.y,
        data=da,
    )
    assert fig is not None
    assert ax is not None
    plt.close(fig)


def test_show_map():
    ds = xr.Dataset(
        data_vars={
            "temp": (["time", "z", "y", "x"], np.ones((2, 3, 4, 4))),
        },
        coords={
            "time": np.array([0.0, 1.0]),
            "z": np.array([100.0, 500.0, 1000.0]),
            "y": np.arange(4),
            "x": np.arange(4),
        },
    )

    # 1. title_kw is None (default)
    res = plots._show_map(
        dim_x="x",
        dim_y="y",
        dim_z="z",
        dim_time="time",
        dataset=ds,
        variable="temp",
        xdata=ds.x,
        ydata=ds.y,
        output=True,
        title_kw=None,
    )
    assert res is not None
    fig, ax, cbar = res
    assert "temp" in ax.get_title()
    plt.close(fig)

    # 2. title_kw has label=None
    res = plots._show_map(
        dim_x="x",
        dim_y="y",
        dim_z="z",
        dim_time="time",
        dataset=ds,
        variable="temp",
        xdata=ds.x,
        ydata=ds.y,
        output=True,
        title_kw={"label": None, "fontsize": 22},
    )
    assert res is not None
    fig, ax, cbar = res
    assert "temp" in ax.get_title()
    plt.close(fig)

    # 3. title_kw has custom label
    res = plots._show_map(
        dim_x="x",
        dim_y="y",
        dim_z="z",
        dim_time="time",
        dataset=ds,
        variable="temp",
        xdata=ds.x,
        ydata=ds.y,
        output=True,
        title_kw={"label": "Custom Title"},
    )
    assert res is not None
    fig, ax, cbar = res
    assert ax.get_title() == "Custom Title"
    plt.close(fig)
