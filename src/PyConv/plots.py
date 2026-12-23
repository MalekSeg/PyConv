from collections import OrderedDict
import io
import dask
import xarray as xr
import numpy as np
import imageio.v3 as imageio
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import ipywidgets as widgets
from IPython.display import display, clear_output, Image
from pathlib import Path
import traceback
from PyConv import util, netcdf
        
#-----------------------------------------------------------------------------
# Helper functions
#-----------------------------------------------------------------------------
def _display_jupyter_figure(fig: Figure, dpi: int) -> None:
    """
    Flush a rendered Matplotlib figure into the active Jupyter Output widget.

    Explicitly calling plt.show() avoids relying on
    ``ipywidgets.show_inline_matplotlib_plots()``, which checks only
    ``'module://...backend_inline'`` and silently skips flushing when Matplotlib >= 3.9
    reports ``'inline'`` (or when ``plt.ioff()`` / ``Agg`` is active).
    """
    backend = str(plt.get_backend()).lower()
    if "inline" in backend:
        # Triggers matplotlib_inline.backend_inline.show() inside the active
        # Output() context and clears any pending post_execute figure queue.
        plt.show()
        if plt.fignum_exists(fig.number):
            plt.close(fig)
    elif backend == "agg":
        # When running under Agg inside IPython (e.g. MPLBACKEND=Agg on a cluster),
        # emit PNG bytes directly into the Output widget instead of dropping the frame.
        try:
            from IPython import get_ipython
            ip = get_ipython()
        except ImportError:
            ip = None
        if ip is not None:
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
            buf.seek(0)
            display(Image(data=buf.getvalue()))
        if plt.fignum_exists(fig.number):
            plt.close(fig)
    else:
        # Interactive GUI / ipympl widget backends: render without closing the figure.
        plt.show()


def _batch_compute_da(items: list):
    """
    Evaluate all Dask-backed xr.DataArray items in ``items`` in a single scheduler call
    so plotting a map + contours + title does not trigger repeated graph passes.
    """
    dask_indices = [i for i, arr in enumerate(items) if isinstance(arr, xr.DataArray) and util.is_dask(arr)]
    if not dask_indices:
        return items
    computed = dask.compute(*[items[i] for i in dask_indices])
    out = list(items)
    for idx, val in zip(dask_indices, computed):
        out[idx] = val
    return out


def _stride_slices_for_display(xdata: xr.DataArray, ydata: xr.DataArray, max_pixels: int | None):
    """Compute (sy, sx) striding factors to cap displayed 2D maps at ``max_pixels`` per axis."""
    if max_pixels is None or max_pixels <= 0:
        return 1, 1
    nx = len(xdata)
    ny = len(ydata)
    sx = max(1, (nx + max_pixels - 1) // max_pixels)
    sy = max(1, (ny + max_pixels - 1) // max_pixels)
    return sy, sx


def _draw_contours(
    ax,
    xdata,
    ydata,
    contour1,
    contour1_show: bool,
    contour1_label: bool,
    contour1_kw: dict,
    contour2,
    contour2_show: bool,
    contour2_label: bool,
    contour2_kw: dict,
    mask_show: bool,
    data_at_time_altitude,
    mask_threshold: float,
    mask_kw: dict,
):
    """Render contour overlays cleanly, defaulting binary masks to a single level=[0.5] pass."""
    overlays = []
    if contour1_show and contour1 is not None:
        overlays.append((contour1 if contour1_label else (contour1 > 0), contour1_kw, not contour1_label))
    if contour2_show and contour2 is not None:
        overlays.append((contour2 if contour2_label else (contour2 > 0), contour2_kw, not contour2_label))
    if mask_show:
        overlays.append((data_at_time_altitude >= mask_threshold, mask_kw, True))

    for arr, kw, is_binary in overlays:
        if not np.any(arr):
            continue
        draw_kw = dict(kw)
        # Binary masks (0/1) otherwise trigger ~7 redundant auto-levels in Matplotlib;
        # drawing only the single 0.5 boundary keeps contours crisp and much faster.
        if is_binary and "levels" not in draw_kw:
            draw_kw["levels"] = [0.5]
        ax.contour(xdata, ydata, arr, **draw_kw)



def create_discrete_colormap(cmap: str = "RdBu_r", num_colors: int = 10):
    """Delegate discrete colormap generation to ``util.create_discrete_colormap``."""
    return util.create_discrete_colormap(cmap=cmap, num_colors=num_colors)

def make_xarray_plottable(coords: list,
                          xarray: xr.Dataset | xr.DataArray) -> xr.DataArray | None:
    """ Makes sure that an 'xr.DataArray' or 'xr.Dataset' is 'plottable' in 
    the interactive graph, e.g. when it has missing dimensions or coordinates and
    is not 4-dimensional (t,z,y,x)
    
    Parameters
    ----------
    coords : xarray coordinates
        List of coordinates.

    xarray : xr.DataArray
        dataset variable.
    
    Returns
    -------
    NetCDF variable Data : xarray.DataArray
    
    Adapted from A. Hennequin
    """
    util.check_type(coords, (list, tuple), "coords")
    util.check_type(xarray, (xr.DataArray, xr.Dataset), "xarray")
    try:
        # Force xr.DataArray format
        if isinstance(xarray, xr.Dataset):
            dataarray = xarray.to_dataarray()
        else:
            dataarray = xarray
        
        # List missing dims
        ALL_DIMS = coords
        dataarray_dims = list(dataarray.dims)
        missing_dims = [c for c in ALL_DIMS if c not in dataarray_dims]
        
        # Add missing dims
        for missing_dim in missing_dims:
            if missing_dim in dataarray.coords:
                coord_val = dataarray.coords[missing_dim].values
                dataarray = dataarray.drop_vars(missing_dim).expand_dims({missing_dim: [coord_val.item() if coord_val.ndim == 0 else coord_val[0]]})
            else:
                dataarray = dataarray.expand_dims({missing_dim: [0]})
        
        # Transpose coords in the right order
        return dataarray.transpose(coords[0], coords[1], coords[2], coords[3])
    except Exception:
        print(f"make_xarray_plottable failed\n{traceback.format_exc()}")
        return None

def check_filename(filepath: Path | str, extension: str) -> Path:
    """Delegate non-overwriting filename resolution to ``netcdf.check_filename``."""
    return netcdf.check_filename(filepath=filepath, extension=extension)

def build_title(
    data: xr.DataArray,
    dim_time: str,
    dim_z: str | None = None,
    it: int | None = 0,
    iz: int | None = 0,
    contours: list | None = None,
    subtitles: list | None = None,
    ):
    """
    Build a multi-line title for a single (time, [z]) slice.
    """
    util.check_dataarray(data, "data")
    util.check_dim_names((dim_time, "dim_time"))
    if dim_z is not None:
        util.check_dim_names((dim_z, "dim_z"))
    contours = contours or []
    subtitles = subtitles or []

    name = (data.name or "").strip()
    title = f"\n{name}\n" if name else ""

    if (dim_z is not None) and (iz is not None) and (dim_z in data.dims):
        altitudes = data[dim_z].values
        title += f"z = {altitudes[iz]:.2f} m — "

    if (dim_time is not None) and (it is not None) and (dim_time in data.dims):
        times = data[dim_time].values
        tval = times[it]
        if (
            (hasattr(tval, "dtype") and np.issubdtype(tval.dtype, np.datetime64))
            or (hasattr(times, "dtype") and np.issubdtype(times.dtype, np.datetime64))
            or (hasattr(times, "dtype") and getattr(times.dtype, "kind", None) == "M")
            or str(getattr(times, "dtype", "")).startswith(("<M8", ">M8", "=M8", "M8", "datetime64"))
            or isinstance(tval, np.datetime64)
        ):
            t_dt = np.datetime64(tval)
            if str(t_dt.astype("datetime64[s]")).endswith(":00"):
                t_datetime = t_dt.astype("datetime64[m]")
            else:
                t_datetime = t_dt.astype("datetime64[s]")
            title += f"time = {str(t_datetime)}"
        elif hasattr(tval, "strftime"):
            if hasattr(tval, "second") and tval.second != 0:
                title += f"time = {tval.strftime('%Y-%m-%d %H:%M:%S')}"
            else:
                title += f"time = {tval.strftime('%Y-%m-%d %H:%M')}"
        elif hasattr(times, "dtype") and np.issubdtype(times.dtype, np.number):
            day = int(np.floor(tval))
            hour = (tval - day) * 24
            title += f"day {day} — t = {hour:.2f} h"
        else:
            title += f"time index = {it}"

    # Batch all lazy contour and subtitle evaluations in a single dask.compute() call
    contour_slices = [
        (contour.isel({dim_time: it}) if (dim_time in contour.dims and it is not None) else contour)
        if contour is not None else None
        for contour in contours
    ]
    sub_slices = [
        (sub.isel({dim_time: it}) if (isinstance(sub, xr.DataArray) and dim_time in sub.dims and it is not None) else sub)
        if (sub is not None and not isinstance(sub, str)) else sub
        for sub in subtitles
    ]
    eval_list = _batch_compute_da(
        [c for c in contour_slices if c is not None]
        + [s for s in sub_slices if isinstance(s, xr.DataArray)]
    )
    eval_iter = iter(eval_list)

    parts = []
    for contour, c_slice in zip(contours, contour_slices):
        if contour is not None:
            c_mat = next(eval_iter)
            n = len(np.unique(c_mat)) - 1
            parts.append(f"{contour.name} : {n}")
    for sub in sub_slices:
        if sub is not None:
            if isinstance(sub, str):
                parts.append(sub)
            elif isinstance(sub, xr.DataArray):
                s_mat = next(eval_iter)
                parts.append(f"{sub.name} : {s_mat.item()}")
            else:
                parts.append(f"{sub.name} : {np.asarray(sub).item()}")
                

    if parts:
        title += "\n" + " — ".join(parts)

    title += "\n"
    return title

def safe_slice(
    arr: xr.DataArray | None,
    it: int,
    dim_time: str,
    dim_z: str | None = None,
    iz: int | None = None,
    ):
    """
    Slice `arr` at time index `it`, and at vertical index `iz` if `dim_z`
    is present in `arr`'s dims. Returns None if `arr` is None.
    """
    if arr is None:
        return None
    util.check_dataarray(arr, "arr")
    if it is not None:
        util.check_type(it, (int, np.integer), "it")
    if dim_time is not None:
        util.check_dim_names((dim_time, "dim_time"))
    if dim_z is not None:
        util.check_dim_names((dim_z, "dim_z"))
    out = arr
    if dim_z is not None and dim_z in out.dims:
        out = out.isel({dim_z: iz})
    if dim_time is not None and dim_time in out.dims:
        out = out.isel({dim_time: it})
    return out
#-----------------------------------------------------------------------------
# General plot functions
#-----------------------------------------------------------------------------
def plot(
    x: np.ndarray,
    y: np.ndarray,
    fig = None,
    ax = None,
    figsize: tuple = (20, 15),
    dpi: int = 100,
    aspect: str = "auto",
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    plot_kw: dict | None = None,
    title_kw: dict | None = None,
    xlabel_kw: dict | None = None,
    ylabel_kw: dict | None = None,
    legend_kw: dict | None = None,
    xticks_kw: dict | None = None,
    yticks_kw: dict | None = None,
    grid_kw: dict | None = None,
    spine_kw: dict | None = None,
    ):
    """
    Draw a line plot on a given (fig, ax).
    """
    # =========================
    #      kw HANDLING 
    # =========================
    util.check_type(x, (np.ndarray, list, tuple, xr.DataArray), "x")
    util.check_type(y, (np.ndarray, list, tuple, xr.DataArray), "y")
    plot_kw = {**(plot_kw or {})}
    title_kw = {"label": "", "fontsize": 30, **(title_kw or {})}
    xlabel_kw = {"xlabel": "", "fontsize": 20, **(xlabel_kw or {})}
    ylabel_kw = {"ylabel": "", "fontsize": 20, **(ylabel_kw or {})}
    legend_kw = {"labels": [], **(legend_kw or {})}
    xticks_kw = {
        "rotation": 0, "labelsize": 15, "top": True, "bottom": True,
        "left": True, "right": True, "direction": "out",
        **(xticks_kw or {})
    }
    yticks_kw = {
        "rotation": 0, "labelsize": 15, "top": True, "bottom": True,
        "left": True, "right": True, "direction": "out",
        **(yticks_kw or {})
    }
    grid_kw = {"visible": False, **(grid_kw or {})}
    spine_kw = spine_kw or {}       # e.g  "top": False, "bot": True
    # =========================
    #          FIGURE 
    # =========================
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    elif fig is None:
        fig = ax.get_figure()

    # =========================
    #       LINE PLOT
    # =========================
    ax.plot(x, y, **plot_kw)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect(aspect)
    # =========================
    #      FORMATTING
    # =========================
    ax.set_title(**title_kw)
    ax.set_xlabel(**xlabel_kw)
    ax.set_ylabel(**ylabel_kw)
    ax.legend(**legend_kw)
    ax.tick_params("x", **xticks_kw)
    ax.tick_params("y", **yticks_kw)
    ax.grid(**grid_kw)

    # =========================
    #      SPINES
    # =========================
    for spine, visible in spine_kw.items():
        ax.spines[spine].set_visible(visible)
    
    # ax1.yaxis.set_label_position("right")
    
    return fig, ax, None

def map(
    x: np.ndarray,
    y: np.ndarray,
    data: np.ndarray,
    fig: Figure | None = None,
    ax: Axes | None = None,
    cbar = None,
    cmap: str = "RdBu_r",
    discrete_cmap: bool = False,
    num_colors: int = 10,
    vmin: float | None = None,
    vmax: float | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    figsize: tuple = (20, 15),
    dpi: int = 100,
    aspect: str = "auto",
    pcolor_kw: dict | None = None,
    cbar_kw: dict | None = None,
    cbarlabel_kw: dict | None = None,
    cbarticks_kw: dict | None = None,
    title_kw: dict | None = None,
    xlabel_kw: dict | None = None,
    ylabel_kw: dict | None = None,
    xticks_kw: dict | None = None,
    yticks_kw: dict | None = None,
    project: bool = False,
    map_crs = ccrs.PlateCarree(), # Projection we want
    data_crs = ccrs.PlateCarree(), # Projection of the data
    gridlabel_kw: dict | None = None,
    ):
    # =========================
    #      kw HANDLING 
    # =========================
    util.check_type(x, (np.ndarray, list, tuple, xr.DataArray), "x")
    util.check_type(y, (np.ndarray, list, tuple, xr.DataArray), "y")
    util.check_type(data, (np.ndarray, xr.DataArray), "data")
    title_kw = {"label": "", "fontsize": 30, **(title_kw or {})}
    xlabel_kw = {"xlabel": "x", "fontsize": 20, **(xlabel_kw or {})}
    ylabel_kw = {"ylabel": "y", "fontsize": 20, **(ylabel_kw or {})}
    pcolor_kw = {} if pcolor_kw is None else pcolor_kw
    cbar_kw   = {} if cbar_kw is None else cbar_kw
    cbarlabel_kw = {
        "label": "", "fontsize": 15, "labelpad": 20,
        **(cbarlabel_kw or {})
        }
    cbarticks_kw = {
        "labelsize": 15, "rotation": 0,
        **(cbarticks_kw or {})
        }
    xticks_kw = {
        "rotation": 0, "labelsize": 15, "top": True, "bottom": True,
        "left": True, "right": True, "direction": "out",
        **(xticks_kw or {})
    }
    yticks_kw = {
        "rotation": 0, "labelsize": 15, "top": True, "bottom": True,
        "left": True, "right": True, "direction": "out",
        **(yticks_kw or {})
    }
    gridlabel_kw = {"size": 15, **(gridlabel_kw or {})}

    # =========================
    #         COLORMAP         
    # =========================
    if discrete_cmap:
        cmap = create_discrete_colormap(
            cmap=cmap, num_colors=num_colors
        )
    # =========================
    #          FIGURE 
    # =========================
    if ax is None:
        subplot_kw = {"projection": map_crs} if project else {}
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi, subplot_kw=subplot_kw)
    elif fig is None:
        fig = ax.get_figure()

    # =========================
    #        PCOLORMESH
    # =========================
    pcolor_defaults = dict(
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        shading="auto",
    )
    if project:
        pcolor_defaults["transform"] = data_crs
    
    pcolor_defaults.update(pcolor_kw)

    # Convert 0D xarray/Dask scalars in vmin/vmax (whether passed directly or via pcolor_kw) to float
    for _k in ("vmin", "vmax"):
        if pcolor_defaults.get(_k) is not None:
            pcolor_defaults[_k] = float(pcolor_defaults[_k])
    
    sc = ax.pcolormesh(x, y, data, **pcolor_defaults)

    # =========================
    #      MAP (PROJECTED)
    # =========================
    if project:
        ax.coastlines(resolution="10m")
        ax.add_feature(cfeature.BORDERS, linestyle=":")
        ax.add_feature(cfeature.LAND, facecolor="lightgray")
        ax.add_feature(cfeature.OCEAN, facecolor="lightblue")
        gl = ax.gridlines(draw_labels=True)
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = gridlabel_kw
        gl.ylabel_style = gridlabel_kw
    # =========================
    #      MAP (CARTESIAN) 
    # =========================
    else:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect(aspect)
        ax.set_xlabel(**xlabel_kw)
        ax.set_ylabel(**ylabel_kw)
        ax.tick_params("x", **xticks_kw)
        ax.tick_params("y", **yticks_kw)

    ax.set_title(**title_kw)
    
    if cbar is None:
        cbar_kw = {"ax": ax, **cbar_kw}  # cbar_kw["ax"] wins if provided
        cbar = fig.colorbar(sc, **cbar_kw)
        cbar.set_label(**cbarlabel_kw)
        cbar.ax.tick_params(**cbarticks_kw)
    
    return fig, ax, cbar

def contour(
    x: np.ndarray,
    y: np.ndarray,
    contour: np.ndarray,
    fig: Figure | None = None,
    ax: Axes | None = None,
    dpi: int | None = 100,
    aspect: str | None = "equal",
    figsize: tuple | None = (20, 15),
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    contour_kw: dict | None = None,
    title_kw: dict | None = None,
    xlabel_kw: dict | None = None,
    ylabel_kw: dict | None = None,
    xticks_kw: dict | None = None,
    yticks_kw: dict | None = None,
    project: bool = False,
    map_crs = ccrs.PlateCarree(), # Projection we want
    data_crs = ccrs.PlateCarree(), # Projection of the data
    gridlabel_kw: dict | None = None,
    ):
    contour_kw = {"colors": "blue", "linewidths": 2, **(contour_kw or {})}

    # =========================
    #      kw HANDLING 
    # =========================
    util.check_type(x, (np.ndarray, list, tuple, xr.DataArray), "x")
    util.check_type(y, (np.ndarray, list, tuple, xr.DataArray), "y")
    util.check_type(contour, (np.ndarray, xr.DataArray), "contour")
    title_kw = {"label": "", "fontsize": 30, **(title_kw or {})}
    xlabel_kw = {"xlabel": "x", "fontsize": 20, **(xlabel_kw or {})}
    ylabel_kw = {"ylabel": "y", "fontsize": 20, **(ylabel_kw or {})}
    xticks_kw = {
        "rotation": 0, "labelsize": 15, "top": True, "bottom": True,
        "left": True, "right": True, "direction": "out",
        **(xticks_kw or {})
    }
    yticks_kw = {
        "rotation": 0, "labelsize": 15, "top": True, "bottom": True,
        "left": True, "right": True, "direction": "out",
        **(yticks_kw or {})
    }
    gridlabel_kw = {"size": 15, **(gridlabel_kw or {})}

    # =========================
    #          FIGURE 
    # =========================
    if ax is None:
        subplot_kw = {"projection": map_crs} if project else {}
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi, subplot_kw=subplot_kw)
    elif fig is None:
        fig = ax.get_figure()

    # =========================
    #        CONTOUR
    # =========================
    if project:
        contour_kw["transform"] = data_crs
    
    contour_kw.update(contour_kw or {})
    
    ax.contour(x, y, contour, **contour_kw)

    # =========================
    #      MAP (PROJECTED)
    # =========================
    if project:
        ax.coastlines(resolution="10m")
        ax.add_feature(cfeature.BORDERS, linestyle=":")
        ax.add_feature(cfeature.LAND, facecolor="lightgray")
        ax.add_feature(cfeature.OCEAN, facecolor="lightblue")
        gl = ax.gridlines(draw_labels=True)
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = gridlabel_kw
        gl.ylabel_style = gridlabel_kw

    # =========================
    #      MAP (CARTESIAN) 
    # =========================
    else:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect(aspect)
        ax.set_xlabel(**xlabel_kw)
        ax.set_ylabel(**ylabel_kw)
        ax.tick_params("x", **xticks_kw)
        ax.tick_params("y", **yticks_kw)

    ax.set_title(**title_kw)
    return fig, ax, None

def contourf(
    x: np.ndarray,
    y: np.ndarray,
    contourf: np.ndarray,
    fig: Figure | None = None,
    ax: Axes | None = None,
    dpi: int | None = 100,
    aspect: str | None = "auto",
    figsize: tuple | None = (20, 15),
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    contourf_kw: dict | None = None,
    title_kw: dict | None = None,
    xlabel_kw: dict | None = None,
    ylabel_kw: dict | None = None,
    xticks_kw: dict | None = None,
    yticks_kw: dict | None = None,
    project: bool = False,
    map_crs = ccrs.PlateCarree(), # Projection we want
    data_crs = ccrs.PlateCarree(), # Projection of the data
    gridlabel_kw: dict | None = None,
    ):
    # =========================
    #      kw HANDLING 
    # =========================
    util.check_type(x, (np.ndarray, list, tuple, xr.DataArray), "x")
    util.check_type(y, (np.ndarray, list, tuple, xr.DataArray), "y")
    util.check_type(contourf, (np.ndarray, xr.DataArray), "contourf")
    contourf_kw = {
        # "levels": [0.5, 1.5], 
        # "colors": "blue", 
        **(contourf_kw or {})
    }
    title_kw = {"label": "", "fontsize": 30, **(title_kw or {})}
    xlabel_kw = {"xlabel": "","fontsize": 20, **(xlabel_kw or {})}
    ylabel_kw = {"ylabel": "", "fontsize": 20, **(ylabel_kw or {})}
    xticks_kw = {
        "rotation": 0, "labelsize": 15, "top": True, "bottom": True,
        "left": True, "right": True, "direction": "out",
        **(xticks_kw or {})
    }
    yticks_kw = {
        "rotation": 0, "labelsize": 15, "top": True, "bottom": True,
        "left": True, "right": True, "direction": "out",
        **(yticks_kw or {})
    }
    gridlabel_kw = {"size": 15, **(gridlabel_kw or {})}

    # =========================
    #          FIGURE 
    # =========================
    if ax is None:
        subplot_kw = {"projection": map_crs} if project else {}
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi, subplot_kw=subplot_kw)
    elif fig is None:
        fig = ax.get_figure()

    # =========================
    #        CONTOUR
    # =========================
    if project:
        contourf_kw["transform"] = data_crs
    
    contourf_kw.update(contourf_kw or {})
    
    ax.contourf(x, y, contourf, **contourf_kw)

    # =========================
    #      MAP (PROJECTED)
    # =========================
    if project:
        ax.coastlines(resolution="10m")
        ax.add_feature(cfeature.BORDERS, linestyle=":")
        ax.add_feature(cfeature.LAND, facecolor="lightgray")
        ax.add_feature(cfeature.OCEAN, facecolor="lightblue")
        gl = ax.gridlines(draw_labels=True)
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = gridlabel_kw
        gl.ylabel_style = gridlabel_kw

    # =========================
    #      MAP (CARTESIAN) 
    # =========================
    else:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect(aspect)
        ax.set_xlabel(**xlabel_kw)
        ax.set_ylabel(**ylabel_kw)
        ax.tick_params("x", **xticks_kw)
        ax.tick_params("y", **yticks_kw)

    ax.set_title(**title_kw)
    return fig, ax, None

def pdf_cdf(
    data: xr.DataArray,
    fig: Figure | None = None,
    ax: Axes | None = None,
    vline: float | None = None,
    label: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    xscale: str | None = None,
    yscale: str | None = None,
    log: bool | None = None,
    figsize: tuple = (20, 15),
    dpi: int = 100,
    aspect: str = "auto",
    hist_kw: dict | None = None,
    title_kw: dict | None = None,
    xlabel_kw: dict | None = None,
    ylabel_kw: dict | None = None,
    xticks_kw: dict | None = None,
    yticks_kw: dict | None = None,
    grid_kw: dict | None = None,
    legend_kw: dict | None = None,
    vline_kw: dict | None = None,
    ):
    """
    Plots the Probability Density Function (PDF) or Cumulative Distribution Function (CDF)
    of a given data array. Supports linear and logarithmic scaling on both x and y axes.
    
    Parameters
    ----------
    data : xr.DataArray or array_like
        Data array to plot distribution for.
    fig : Figure, optional
        Matplotlib Figure object.
    ax : Axes, optional
        Matplotlib Axes object.
    vline : float, optional
        X-position to draw a vertical reference line.
    label : str, optional
        Label for histogram legend.
    xlim : tuple(float, float), optional
        Limits for x-axis.
    ylim : tuple(float, float), optional
        Limits for y-axis.
    xscale : str, optional
        Scale for x-axis ('linear', 'log', 'symlog').
    yscale : str, optional
        Scale for y-axis ('linear', 'log', 'symlog').
    log : bool, optional
        If True, enables logarithmic scale on y-axis (equivalent to yscale='log').
    figsize : tuple, default (20, 15)
        Figure size.
    dpi : int, default 100
        Figure resolution.
    aspect : str, default 'auto'
        Aspect ratio of the axes.
    hist_kw : dict, optional
        Keyword arguments forwarded to plt.hist (e.g. bins, density, cumulative, histtype, etc.).
    title_kw : dict, optional
        Keyword arguments for ax.set_title.
    xlabel_kw : dict, optional
        Keyword arguments for ax.set_xlabel.
    ylabel_kw : dict, optional
        Keyword arguments for ax.set_ylabel.
    xticks_kw : dict, optional
        Keyword arguments for x-axis tick params.
    yticks_kw : dict, optional
        Keyword arguments for y-axis tick params.
    grid_kw : dict, optional
        Keyword arguments for ax.grid.
    legend_kw : dict, optional
        Keyword arguments for ax.legend.
    vline_kw : dict, optional
        Keyword arguments for vertical reference line.
        
    Returns
    -------
    fig, ax : tuple
        Matplotlib Figure and Axes.
    """
    util.check_type(data, (xr.DataArray, np.ndarray, list, tuple), "data")
    try:
        # =========================
        #      kw HANDLING 
        # =========================
        hist_kw = {
            "fill": True, "bins": 200,
            "density": True,
            "cumulative": False,
            "histtype": "stepfilled",
            "color": None,
            "alpha": 1,
            "linewidth": 2,
            **(hist_kw or {})}
        title_kw = {"label": None, "fontsize": 30, **(title_kw or {})}
        xlabel_kw = {"xlabel": None, "fontsize": 20, **(xlabel_kw or {})}
        ylabel_kw = {"ylabel": None, "fontsize": 20, **(ylabel_kw or {})}
        xticks_kw = {
            "rotation": 0, "labelsize": 15, "top": True, "bottom": True,
            "left": True, "right": True, "direction": "out",
            **(xticks_kw or {})
        }
        yticks_kw = {
            "rotation": 0, "labelsize": 15, "top": True, "bottom": True,
            "left": True, "right": True, "direction": "out",
            **(yticks_kw or {})
        }
        grid_kw = {"visible": True, "alpha": 1, **(grid_kw or {})}
        legend_kw = {
            "fontsize": 20, "framealpha": 1, **(legend_kw or {})
        }
        vline_kw = {
            "label": "", **(vline_kw or {})
        }
        # =========================
        #      Scale & Log flags
        # =========================
        if log is True:
            yscale = yscale or "log"
        if yscale == "log":
            hist_kw.setdefault("log", True)
        elif hist_kw.get("log") is True:
            yscale = yscale or "log"

        # =========================
        #      Data & Axes
        # =========================
        if not isinstance(data, xr.DataArray):
            data = xr.DataArray(data)
        if fig is None and ax is None:
            fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)
        
        if ylabel_kw["ylabel"] is None:
            if hist_kw.get("density") is True:
                ylabel_kw["ylabel"] = 'Normalized Distribution'
            else:
                ylabel_kw["ylabel"] = 'Distribution'
        if xlabel_kw.get("xlabel") is None:
            if "units" in data.attrs:
                xlabel_kw["xlabel"] = data.units.strip()
            else:
                xlabel_kw["xlabel"] = ""
        if title_kw["label"] is None:
            if "long_name" in data.attrs:
                title_type = "CDF" if hist_kw.get("cumulative") else "PDF"
                title_kw["label"] = f"{data.long_name.strip()} {title_type}"
            else:
                title_kw["label"] = ""
        
        vals = np.array(data).flatten()
        vals = vals[~np.isnan(vals)]

        # If xscale is log and bins is an integer count, generate log-spaced bins
        if xscale == "log" and isinstance(hist_kw.get("bins"), int):
            vals_pos = vals[vals > 0]
            if vals_pos.size > 0:
                hist_kw["bins"] = np.logspace(
                    np.log10(vals_pos.min()),
                    np.log10(vals_pos.max()),
                    hist_kw["bins"]
                )

        if vals.size > 2 :
            ax.hist(
                vals,
                label=label,
                **hist_kw
            )
        else:
            ax.axvline(
                vals[0], color=hist_kw.get("color"),
                label=label, linewidth=hist_kw.get("linewidth", 3)
            )

        if vline is not None:
            ax.axvline(vline, **vline_kw)
    
        if label is not None or vline is not None:
            ax.legend(**legend_kw)

        if xscale is not None:
            ax.set_xscale(xscale)
        if yscale is not None:
            ax.set_yscale(yscale)

        ax.set_xlabel(**xlabel_kw)
        ax.set_ylabel(**ylabel_kw)
        ax.set_title(**title_kw)
        ax.set_aspect(aspect)
        ax.tick_params("x", **xticks_kw)
        ax.tick_params("y", **yticks_kw)
        ax.grid(**grid_kw)
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        
        return fig, ax
    except Exception:
        print(f"pdf failed\n{traceback.format_exc()}")
        return None, None

def map_transect(
        x: xr.DataArray,
        y: xr.DataArray,
        z: xr.DataArray,
        dim_x: str,
        dim_y: str,
        dim_z: str,
        map: xr.DataArray | None = None,
        zmap: int = 0,
        transect: dict | None = None,
        contour: xr.DataArray | None = None,
        hcontour: int = 0,
        title1: str = "",
        xlabel1: str = "",
        ylabel1: str = "",
        title2: str = "",
        xlabel2: str = "",
        ylabel2: str = "",
        cmap: str = "coolwarm",
        discrete_cmap: bool = False,
        num_colors: int = 10,
        vmin1: float | None = None,
        vmax1: float | None = None,
        vmin2: float | None = None,
        vmax2: float | None = None,
        figsize: tuple = (20, 15),
        dpi: int = 100,
        aspect: str = "equal",
        pcolor_kw: dict | None = None,
        contour_kw: dict | None = None,
        cbar_kw: dict | None = None,
        cbarlabel_kw: dict | None = None,
        title_kw: dict | None = None,
        xlabel_kw: dict | None = None,
        ylabel_kw: dict | None = None,
        xticks_kw: dict | None = None,
        yticks_kw: dict | None = None,
        project: bool = False,
        map_crs = ccrs.PlateCarree(), # Projection we want
        data_crs = ccrs.PlateCarree(), # Projection of the data
        gridlabel_kw: dict | None = None,
        patch_kw: dict | None = None,
    ):
    if transect is None:
        transect = {
            "axis": "x",
            "xmin": 0, "xmax": -1,
            "ymin": 0, "ymax": -1,
            "zmin": 0, "zmax": -1
        }
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"))
    util.check_type(x, (xr.DataArray, np.ndarray), "x")
    util.check_type(y, (xr.DataArray, np.ndarray), "y")
    util.check_type(z, (xr.DataArray, np.ndarray), "z")
    util.check_dataarray(map, "map")
    if contour is not None:
        util.check_dataarray(contour, "contour")
    if transect is not None:
        util.check_type(transect, dict, "transect")
    try:
        # =========================
        #      kw HANDLING 
        # =========================
        pcolor_kw = {} if pcolor_kw is None else pcolor_kw
        contour_kw = {"colors": "black", "linewidths": 3, **(contour_kw or {})}
        cbar_kw   = {} if cbar_kw is None else cbar_kw
        cbarlabel_kw = {"label": "", "size": 15, **(cbarlabel_kw or {})}
        title_kw = {"fontsize": 25, **(title_kw or {})}
        xlabel_kw = {"fontsize": 20, **(xlabel_kw or {})}
        ylabel_kw = {"fontsize": 20, **(ylabel_kw or {})}
        xticks_kw = {
            "rotation": 0, "labelsize": 15, "top": True, "bottom": True,
            "left": True, "right": True, "direction": "out",
            **(xticks_kw or {})
        }
        yticks_kw = {
            "rotation": 0, "labelsize": 15, "top": True, "bottom": True,
            "left": True, "right": True, "direction": "out",
            **(yticks_kw or {})
        }
        gridlabel_kw = {"size": 15, **(gridlabel_kw or {})}
        patch_kw = {
            "edgecolor": "green", "facecolor": "green",
            "fill": True, "alpha": 0.5, **(patch_kw or {})
        }
        if discrete_cmap:
            cmap = create_discrete_colormap(cmap=cmap, num_colors=num_colors)
        x_vals = x.values if isinstance(x, xr.DataArray) else np.asarray(x)
        y_vals = y.values if isinstance(y, xr.DataArray) else np.asarray(y)
        z_vals = z.values if isinstance(z, xr.DataArray) else np.asarray(z)
        # =========================
        #          FIGURE 
        # =========================
        fig = plt.figure(figsize=figsize, dpi=dpi)

        if project:
            ax1 = fig.add_subplot(1, 2, 1, projection=map_crs)
            ax1.coastlines(resolution="10m")
            ax1.add_feature(cfeature.BORDERS, linestyle=":")
            ax1.add_feature(cfeature.LAND, facecolor="lightgray")
            ax1.add_feature(cfeature.OCEAN, facecolor="lightblue")
            gl1 = ax1.gridlines(draw_labels=True)
            gl1.top_labels = False
            gl1.right_labels = False
        else:
            ax1 = fig.add_subplot(1, 2, 1)
            ax1.tick_params("x", **xticks_kw)
            ax1.tick_params("y", **yticks_kw)

        ax2 = fig.add_subplot(1, 2, 2)
        # =========================
        #           MAP (x,y)
        # =========================
        pcolor_defaults1 = dict(
            cmap=cmap,
            vmin=vmin1,
            vmax=vmax1,
            shading="auto"
        )
        if project:
            pcolor_defaults1["transform"] = data_crs
        pcolor_defaults1.update(pcolor_kw)
        
        sc1 = ax1.pcolormesh(x_vals, y_vals, map.isel({dim_z: zmap}), **pcolor_defaults1)
        cbar1 = fig.colorbar(sc1, ax=ax1, **cbar_kw)
        cbar1.set_label(**cbarlabel_kw)
        ax1.set_title(title1, **title_kw)
        ax1.set_xlabel(xlabel1, **xlabel_kw)
        ax1.set_ylabel(ylabel1, **ylabel_kw)
        ax1.set_aspect(aspect)

        if contour is not None:
            ax1.contour(x_vals, y_vals, contour, **contour_kw)
        # =========================
        #         TRANSECT
        # =========================
        axis = transect.get("axis")
        xmin = transect.get("xmin")
        xmax = transect.get("xmax")
        ymin = transect.get("ymin")
        ymax = transect.get("ymax")
        zmin = transect.get("zmin")
        zmax = transect.get("zmax")
        x_slice = slice(xmin, None if xmax == -1 else xmax)
        y_slice = slice(ymin, None if ymax == -1 else ymax)
        z_slice = slice(zmin, None if zmax == -1 else zmax)
        tx_vals = x_vals[x_slice]
        ty_vals = y_vals[y_slice]
        tz = z_vals[z_slice]
        if axis == "y":
            ax1.plot([x_vals[xmin], x_vals[xmin]], [ty_vals[0], ty_vals[-1]], c="green", linewidth=5, linestyle="-")
        else:
            ax1.plot([tx_vals[0], tx_vals[-1]], [y_vals[ymin], y_vals[ymin]], c="green", linewidth=5, linestyle="-")
        # =========================
        #     MAP (z, transect)
        # =========================
        if axis == "y":
            tmap = map.isel({
                dim_z: z_slice, 
                dim_y: y_slice,
                dim_x: xmin
            })
            tx = ty_vals
        else:
            tmap = map.isel({
                dim_z: z_slice, 
                dim_y: ymin,
                dim_x: x_slice,
            })
            tx = tx_vals

        pcolor_defaults2 = dict(
            cmap=cmap,
            vmin=vmin2,
            vmax=vmax2,
            shading="auto"
        )
        if project:
            pcolor_defaults2["transform"] = data_crs
        pcolor_defaults2.update(pcolor_kw)

        sc2 = ax2.pcolormesh(tx, tz, tmap, **pcolor_defaults2)
        cbar2 = fig.colorbar(sc2, ax=ax2, **cbar_kw)
        cbar2.set_label(**cbarlabel_kw)
        ax2.set_xlabel(xlabel2, **xlabel_kw)
        ax2.set_ylabel(ylabel2, **ylabel_kw)
        ax2.set_title(title2, **title_kw)
        
        if contour is not None:
            if axis == "y":
                tcontour = contour.isel({dim_x: xmin, dim_y: y_slice})
            else:
                tcontour = contour.isel({dim_x: x_slice, dim_y: ymin})
            
            dx = np.diff(tx)
            for i in range(len(tx)-1):
                if tcontour[i]:
                    ax2.add_patch(Rectangle(
                        (tx[i]-dx[i]/2, 0),    # x0, z0
                        dx[i],      # width
                        height = hcontour,
                        **patch_kw
                    ))
        
        fig.tight_layout()
        
        return fig, (ax1, ax2), (sc1, sc2), (cbar1, cbar2)
    except Exception:
        print(f"map_transect failed\n{traceback.format_exc()}")
        return None, None, None, None

#-----------------------------------------------------------------------------
# Interactive complete plot functions (map + contour, optional)
#-----------------------------------------------------------------------------
def show_map(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        dataset: xr.Dataset,
        variable: str,
        xdata: xr.DataArray,
        ydata: xr.DataArray,
        zdata: xr.DataArray | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        altitude_index: int = 0,
        time_index: int = 0,
        cmap: str = "coolwarm",
        discrete_cmap: bool = False, 
        num_colors: int = 10,
        fix_cbar: bool = False,
        contour1_name: str | None = None,
        contour1_show: bool = False,
        contour1_label: bool = False,
        contour2_name: str | None = None,
        contour2_show: bool = False,
        contour2_label: bool = False,
        mask_show: bool = False,
        mask_threshold: float = 0,
        vmin: float | None = None,
        vmax: float | None = None,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        output: bool = False,
        figsize: tuple = (20, 15),
        dpi: int = 100,
        aspect: str = "equal",
        pcolor_kw: dict | None = None,
        cbar_kw: dict | None = None,
        cbarlabel_kw: dict | None = None,
        cbarticks_kw: dict | None = None,
        title_kw: dict | None = None,
        xlabel_kw: dict | None = None,
        ylabel_kw: dict | None = None,
        xticks_kw: dict | None = None,
        yticks_kw: dict | None = None,
        contour1_kw: dict | None = None,
        contour2_kw: dict | None = None,
        mask_kw: dict | None = None,
        project: bool = False,
        map_crs = ccrs.PlateCarree(),
        data_crs = ccrs.PlateCarree(),
        gridlabel_kw: dict | None = None,
        transect_show: bool = False,
        transect_axis: str = "x",
        transect_fixed_dim: str | None = None,
        transect_dim1_index: int = 0,
        transect_dim2_index: int = 0,
        transect_line_kw: dict | None = None,
        transect_xlim: tuple[float, float] | None = None,
        transect_ylim: tuple[float, float] | None = None,
        zlim: tuple[float, float] | None = None,
        zlim_transect: tuple[float, float] | None = None,
        cmap_transect: str = "coolwarm",
        discrete_cmap_transect: bool = False,
        num_colors_transect: int = 10,
        fix_cbar_transect: bool = False,
        vmin_transect: float | None = None,
        vmax_transect: float | None = None,
        pcolor_transect_kw: dict | None = None,
        cbar_transect_kw: dict | None = None,
        cbarlabel_transect_kw: dict | None = None,
        cbarticks_transect_kw: dict | None = None,
        title_transect_kw: dict | None = None,
        xlabel_transect_kw: dict | None = None,
        ylabel_transect_kw: dict | None = None,
        xticks_transect_kw: dict | None = None,
        yticks_transect_kw: dict | None = None,
        aspect_transect: str = "auto",
        max_pixels: int | None = None,
    ):
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"), (dim_time, "dim_time"))
    util.check_dataset(dataset, "dataset", required_vars=[variable])
    util.check_dataarray(xdata, "xdata")
    util.check_dataarray(ydata, "ydata")
    if zdata is not None:
        util.check_dataarray(zdata, "zdata")
    try:
        contour1_kw = {"colors": "blue", "linewidths": 2, **(contour1_kw or {})}
        contour2_kw = {"colors": "green", "linewidths": 2, **(contour2_kw or {})}
        mask_kw = {"colors": "black", "linewidths": 2, **(mask_kw or {})}
        title_kw = {**(title_kw or {})}
        xlabel_kw = {**(xlabel_kw or {})}
        ylabel_kw = {**(ylabel_kw or {})}
        if xlabel is not None and "xlabel" not in xlabel_kw:
            xlabel_kw["xlabel"] = xlabel
        if ylabel is not None and "ylabel" not in ylabel_kw:
            ylabel_kw["ylabel"] = ylabel
        data = dataset[variable]

        if zlim_transect is not None:
            zlim = zlim_transect

        if zdata is None:
            if dim_z in dataset.coords or dim_z in dataset.dims:
                zdata = dataset[dim_z]
        
        if len(data.dims) < 3:
            data = make_xarray_plottable(
                coords=[dim_time, dim_z, dim_y, dim_x],
                xarray=data
            )
        title = f"\n{(data.name or variable or '').strip()}\n"
        
        if "units" in data.attrs:
            units = data.units.strip()
        else:
            units = ""
        
        # Select variable data at altitude and time chosen
        if dim_z in data.dims:
            altitudes = data[dim_z].values
            data_at_altitude = data.isel({dim_z: altitude_index})
            title += f"z = {altitudes[altitude_index]:.2f}m — "
        else:
            data_at_altitude = data
        
        if dim_time in data.dims:
            times = data[dim_time].values
            data_at_time = data.isel({dim_time: time_index})
            data_at_time_altitude = data_at_altitude.isel({dim_time: time_index})
            t_val = times[time_index]
            # Case 1: datetime64 (including numpy '<M8[ns]', datetime64[ns], etc.)
            if (
                np.issubdtype(times.dtype, np.datetime64)
                or (hasattr(times.dtype, "kind") and times.dtype.kind == "M")
                or str(times.dtype).startswith(("<M8", ">M8", "=M8", "M8", "datetime64"))
                or isinstance(t_val, np.datetime64)
            ):
                t_dt = np.datetime64(t_val)
                if str(t_dt.astype("datetime64[s]")).endswith(":00"):
                    t_datetime = t_dt.astype("datetime64[m]")
                else:
                    t_datetime = t_dt.astype("datetime64[s]")
                title += f"{str(t_datetime)}\n"
            # Case 2: cftime object or pandas Timestamp or python datetime
            elif hasattr(t_val, 'strftime'):
                if hasattr(t_val, "second") and t_val.second != 0:
                    title += f"{t_val.strftime('%Y-%m-%d %H:%M:%S')}\n"
                else:
                    title += f"{t_val.strftime('%Y-%m-%d %H:%M')}\n"
            # Case 3: float or int (e.g., days since t=0)
            elif np.issubdtype(times.dtype, np.number):
                day = int(np.floor(t_val))
                hour = (t_val - day) * 24
                title += f"day {day} — t = {hour:.2f} h\n"
            # Case 4: fallback
            else:
                title += f"time index = {time_index}\n"
        else:
            data_at_time = data
            data_at_time_altitude = data_at_altitude

        # Colorbar scale (from entire simulation min to max or only current snapshot)
        if fix_cbar==True:
            vmin, vmax = vmin, vmax
        else:
            vmin, vmax = None, None
        
        # Slice contours first, optionally stride huge 2D grids for display responsiveness,
        # and evaluate map + contours together in one dask.compute() batch.
        contour1 = None
        contour2 = None
        if contour1_show:
            contour1 = dataset[contour1_name]
            if dim_time in contour1.dims:
                contour1 = contour1.isel({dim_time: time_index})
        if contour2_show:
            contour2 = dataset[contour2_name]
            if dim_time in contour2.dims:
                contour2 = contour2.isel({dim_time: time_index})

        xdata_full = xdata
        ydata_full = ydata
        sy_disp, sx_disp = _stride_slices_for_display(xdata, ydata, max_pixels)
        if sy_disp > 1 or sx_disp > 1:
            spatial_stride = {}
            if dim_y in data_at_time_altitude.dims:
                spatial_stride[dim_y] = slice(None, None, sy_disp)
            if dim_x in data_at_time_altitude.dims:
                spatial_stride[dim_x] = slice(None, None, sx_disp)
            if spatial_stride:
                data_at_time_altitude = data_at_time_altitude.isel(spatial_stride)
            xdata = xdata.isel({dim_x: slice(None, None, sx_disp)}) if dim_x in xdata.dims else xdata[::sx_disp]
            ydata = ydata.isel({dim_y: slice(None, None, sy_disp)}) if dim_y in ydata.dims else ydata[::sy_disp]
            if contour1 is not None:
                c1_stride = {d: slice(None, None, sy_disp if d == dim_y else sx_disp) for d in (dim_y, dim_x) if d in contour1.dims}
                contour1 = contour1.isel(c1_stride) if c1_stride else contour1
            if contour2 is not None:
                c2_stride = {d: slice(None, None, sy_disp if d == dim_y else sx_disp) for d in (dim_y, dim_x) if d in contour2.dims}
                contour2 = contour2.isel(c2_stride) if c2_stride else contour2

        data_at_time_altitude, contour1, contour2 = _batch_compute_da([data_at_time_altitude, contour1, contour2])

        c_parts = []
        if contour1_show and contour1 is not None:
            number_of_objects1 = len(np.unique(contour1)) - 1    # 0 = background
            c_parts.append(f"{contour1_name} : {number_of_objects1}")

        if contour2_show and contour2 is not None:
            number_of_objects2 = len(np.unique(contour2)) - 1
            c_parts.append(f"{contour2_name} : {number_of_objects2}")

        if c_parts:
            title = title + " — ".join(c_parts)

        if title_kw.get("label") is None:
            title_kw["label"] = title
        cbarlabel_kw = {"label": units, **(cbarlabel_kw or {})}
        
        if not transect_show:
            # Plot single map
            fig, ax, cbar = map(
                x = xdata,
                y = ydata, 
                data = data_at_time_altitude,
                cmap = cmap,
                discrete_cmap = discrete_cmap, 
                num_colors = num_colors, 
                vmin = vmin,
                vmax = vmax,
                xlim = xlim,
                ylim = ylim,
                figsize = figsize,
                dpi = dpi,
                aspect = aspect,
                pcolor_kw = pcolor_kw,
                cbar_kw = cbar_kw,
                cbarlabel_kw = cbarlabel_kw,
                cbarticks_kw = cbarticks_kw,
                title_kw = title_kw,
                xlabel_kw = xlabel_kw,
                ylabel_kw = ylabel_kw,
                xticks_kw = xticks_kw,
                yticks_kw = yticks_kw,
                project = project,
                map_crs = map_crs,
                data_crs = data_crs,
                gridlabel_kw = gridlabel_kw,
            )
            
            # Add contours
            _draw_contours(
                ax, xdata, ydata,
                contour1, contour1_show, contour1_label, contour1_kw,
                contour2, contour2_show, contour2_label, contour2_kw,
                mask_show, data_at_time_altitude, mask_threshold, mask_kw,
            )
            
            if output:
                return fig, ax, cbar
            else:
                return None
        else:
            # Plot map (ax1) + transect (ax2)
            fig = plt.figure(figsize=figsize, dpi=dpi)
            if project:
                ax1 = fig.add_subplot(1, 2, 1, projection=map_crs)
            else:
                ax1 = fig.add_subplot(1, 2, 1)
            ax2 = fig.add_subplot(1, 2, 2)

            fig, ax1, cbar1 = map(
                x = xdata,
                y = ydata, 
                data = data_at_time_altitude,
                fig = fig,
                ax = ax1,
                cmap = cmap,
                discrete_cmap = discrete_cmap, 
                num_colors = num_colors, 
                vmin = vmin,
                vmax = vmax,
                xlim = xlim,
                ylim = ylim,
                figsize = figsize,
                dpi = dpi,
                aspect = aspect,
                pcolor_kw = pcolor_kw,
                cbar_kw = cbar_kw,
                cbarlabel_kw = cbarlabel_kw,
                cbarticks_kw = cbarticks_kw,
                title_kw = title_kw,
                xlabel_kw = xlabel_kw,
                ylabel_kw = ylabel_kw,
                xticks_kw = xticks_kw,
                yticks_kw = yticks_kw,
                project = project,
                map_crs = map_crs,
                data_crs = data_crs,
                gridlabel_kw = gridlabel_kw,
            )

            # Add contours to ax1
            _draw_contours(
                ax1, xdata, ydata,
                contour1, contour1_show, contour1_label, contour1_kw,
                contour2, contour2_show, contour2_label, contour2_kw,
                mask_show, data_at_time_altitude, mask_threshold, mask_kw,
            )

            # Determine fixed dimension for transect
            if transect_fixed_dim is not None:
                if transect_fixed_dim in [dim_x, "x", "dim1"]:
                    fixed_dim = "x"
                else:
                    fixed_dim = "y"
            else:
                if transect_axis in [dim_y, "y", "dim2"]:
                    fixed_dim = "x"
                else:
                    fixed_dim = "y"

            # Fallback to map limits if transect limits not explicitly provided
            if transect_xlim is None and xlim is not None:
                transect_xlim = xlim
            if transect_ylim is None and ylim is not None:
                transect_ylim = ylim

            # Draw transect cut on ax1
            line_kw = {"c": "green", "linewidth": 3, "linestyle": "-", **(transect_line_kw or {})}
            if project:
                line_kw["transform"] = data_crs

            dim1_idx = max(0, min(transect_dim1_index, len(xdata_full) - 1))
            dim2_idx = max(0, min(transect_dim2_index, len(ydata_full) - 1))
            x_vals = np.asarray(xdata_full.values)
            y_vals = np.asarray(ydata_full.values)

            if fixed_dim == "x":
                # Fixed along X, transect cut runs along Y
                if transect_ylim is not None:
                    y1 = min(transect_ylim[0], transect_ylim[1])
                    y2 = max(transect_ylim[0], transect_ylim[1])
                    y_domain_min = min(float(y_vals[0]), float(y_vals[-1]))
                    y_domain_max = max(float(y_vals[0]), float(y_vals[-1]))
                    y_line_start = max(y1, y_domain_min)
                    y_line_end = min(y2, y_domain_max)

                    j_start = int(np.argmin(np.abs(y_vals - y1)))
                    j_end = int(np.argmin(np.abs(y_vals - y2)))
                    j_min = max(0, min(j_start, j_end) - 1)
                    j_max = min(len(y_vals), max(j_start, j_end) + 2)
                    if j_max - j_min < 2:
                        if j_max < len(y_vals):
                            j_max = min(len(y_vals), j_min + 2)
                        elif j_min > 0:
                            j_min = max(0, j_max - 2)
                else:
                    j_min = 0
                    j_max = len(y_vals)
                    y_line_start = y_vals[0]
                    y_line_end = y_vals[-1]

                x_fixed = x_vals[dim1_idx]
                ax1.plot([x_fixed, x_fixed], [y_line_start, y_line_end], **line_kw)
            else:
                # Fixed along Y, transect cut runs along X
                if transect_xlim is not None:
                    x1 = min(transect_xlim[0], transect_xlim[1])
                    x2 = max(transect_xlim[0], transect_xlim[1])
                    x_domain_min = min(float(x_vals[0]), float(x_vals[-1]))
                    x_domain_max = max(float(x_vals[0]), float(x_vals[-1]))
                    x_line_start = max(x1, x_domain_min)
                    x_line_end = min(x2, x_domain_max)

                    i_start = int(np.argmin(np.abs(x_vals - x1)))
                    i_end = int(np.argmin(np.abs(x_vals - x2)))
                    i_min = max(0, min(i_start, i_end) - 1)
                    i_max = min(len(x_vals), max(i_start, i_end) + 2)
                    if i_max - i_min < 2:
                        if i_max < len(x_vals):
                            i_max = min(len(x_vals), i_min + 2)
                        elif i_min > 0:
                            i_min = max(0, i_max - 2)
                else:
                    i_min = 0
                    i_max = len(x_vals)
                    x_line_start = x_vals[0]
                    x_line_end = x_vals[-1]

                y_fixed = y_vals[dim2_idx]
                ax1.plot([x_line_start, x_line_end], [y_fixed, y_fixed], **line_kw)

            # Transect colormap and bounds
            c_cmap_transect = cmap_transect
            if discrete_cmap_transect:
                c_cmap_transect = create_discrete_colormap(cmap=c_cmap_transect, num_colors=num_colors_transect)

            # Plot transect on ax2
            if dim_z in data_at_time.dims:
                tz = zdata if zdata is not None else dataset[dim_z]
                if fixed_dim == "x":
                    tmap = data_at_time.isel({dim_x: dim1_idx, dim_y: slice(j_min, j_max)})
                    tx = ydata_full.isel({dim_y: slice(j_min, j_max)})
                    tx_label = ylabel_kw.get("ylabel") or dim_y
                    fixed_desc = f"{dim_x} = {x_fixed:.2f}" if np.issubdtype(xdata_full.dtype, np.number) else f"{dim_x} #{dim1_idx}"
                    if transect_ylim is not None:
                        ax2.set_xlim((min(transect_ylim), max(transect_ylim)))
                    elif ylim is not None:
                        ax2.set_xlim(ylim)
                else:
                    tmap = data_at_time.isel({dim_y: dim2_idx, dim_x: slice(i_min, i_max)})
                    tx = xdata_full.isel({dim_x: slice(i_min, i_max)})
                    tx_label = xlabel_kw.get("xlabel") or dim_x
                    fixed_desc = f"{dim_y} = {y_fixed:.2f}" if np.issubdtype(ydata_full.dtype, np.number) else f"{dim_y} #{dim2_idx}"
                    if transect_xlim is not None:
                        ax2.set_xlim((min(transect_xlim), max(transect_xlim)))
                    elif xlim is not None:
                        ax2.set_xlim(xlim)

                # Vertical coordinate slicing & mask
                tz_vals = np.asarray(tz.values)
                tx_vals = np.asarray(tx.values)

                if zlim is not None:
                    z_lo = min(float(zlim[0]), float(zlim[1]))
                    z_hi = max(float(zlim[0]), float(zlim[1]))
                    # Buffer by 1 cell on each side for seamless pcolormesh rendering
                    k_start = int(np.argmin(np.abs(tz_vals - z_lo)))
                    k_end = int(np.argmin(np.abs(tz_vals - z_hi)))
                    k_min = max(0, min(k_start, k_end) - 1)
                    k_max = min(len(tz_vals), max(k_start, k_end) + 2)
                    if k_max - k_min < 2:
                        if k_max < len(tz_vals):
                            k_max = min(len(tz_vals), k_min + 2)
                        elif k_min > 0:
                            k_min = max(0, k_max - 2)

                    if dim_z in tz.dims:
                        tz_plot = tz.isel({dim_z: slice(k_min, k_max)})
                    elif len(tz.dims) == 1:
                        tz_plot = tz.isel({list(tz.dims)[0]: slice(k_min, k_max)})
                    else:
                        tz_plot = tz[slice(k_min, k_max)]

                    tmap_plot = tmap.isel({dim_z: slice(k_min, k_max)})
                    tz_plot_vals = np.asarray(tz_plot.values)
                    z_mask = (tz_plot_vals >= z_lo) & (tz_plot_vals <= z_hi)
                    if not np.any(z_mask):
                        z_mask = np.ones(len(tz_plot_vals), dtype=bool)
                else:
                    tz_plot = tz
                    tmap_plot = tmap
                    z_mask = np.ones(len(tz_vals), dtype=bool)

                # Horizontal coordinate mask for colorbar scaling
                if fixed_dim == "x":
                    h_lim = transect_ylim if transect_ylim is not None else ylim
                else:
                    h_lim = transect_xlim if transect_xlim is not None else xlim

                if h_lim is not None:
                    h_lo = min(float(h_lim[0]), float(h_lim[1]))
                    h_hi = max(float(h_lim[0]), float(h_lim[1]))
                    h_mask = (tx_vals >= h_lo) & (tx_vals <= h_hi)
                    if not np.any(h_mask):
                        h_mask = np.ones(len(tx_vals), dtype=bool)
                else:
                    h_mask = np.ones(len(tx_vals), dtype=bool)

                # Compute lazy transect once so colorbar limits and pcolormesh share the materialized array
                if util.is_dask(tmap_plot):
                    tmap_plot = tmap_plot.compute()
                # Dynamically determine colorbar limits from visible data in transect
                tmap_visible_arr = tmap_plot.transpose(dim_z, ...).values
                sub_data = tmap_visible_arr[np.ix_(z_mask, h_mask)]
                valid_data = sub_data[np.isfinite(sub_data)]
                if valid_data.size > 0:
                    auto_vmin = float(np.min(valid_data))
                    auto_vmax = float(np.max(valid_data))
                    if auto_vmin == auto_vmax:
                        delta = abs(auto_vmin) * 0.05 if auto_vmin != 0 else 0.1
                        auto_vmin -= delta
                        auto_vmax += delta
                else:
                    auto_vmin, auto_vmax = None, None

                if fix_cbar_transect:
                    vmin2 = vmin_transect if vmin_transect is not None else auto_vmin
                    vmax2 = vmax_transect if vmax_transect is not None else auto_vmax
                else:
                    vmin2 = auto_vmin
                    vmax2 = auto_vmax

                pcol2_defaults = {
                    "cmap": c_cmap_transect,
                    "vmin": vmin2,
                    "vmax": vmax2,
                    "shading": "auto",
                    **(pcolor_transect_kw or {})
                }
                sc2 = ax2.pcolormesh(tx, tz_plot, tmap_plot.transpose(dim_z, ...), **pcol2_defaults)

                cbar2_defaults = {"ax": ax2, **(cbar_transect_kw or {})}
                cbar2 = fig.colorbar(sc2, **cbar2_defaults)
                cbarlabel2 = {"label": units, "fontsize": 15, **(cbarlabel_transect_kw or {})}
                cbar2.set_label(**cbarlabel2)
                if cbarticks_transect_kw:
                    cbar2.ax.tick_params(**cbarticks_transect_kw)

                title2_text = f"Transect ({fixed_desc})\n{variable}"
                t2_kw = {"label": title2_text, "fontsize": 20, **(title_transect_kw or {})}
                ax2.set_title(**t2_kw)

                xl2_kw = {"xlabel": tx_label, "fontsize": 15, **(xlabel_transect_kw or {})}
                ax2.set_xlabel(**xl2_kw)

                z_unit = tz.attrs.get("units", "m") if hasattr(tz, "attrs") else "m"
                yl2_kw = {"ylabel": f"{dim_z} [{z_unit}]", "fontsize": 15, **(ylabel_transect_kw or {})}
                ax2.set_ylabel(**yl2_kw)

                if xticks_transect_kw:
                    ax2.tick_params("x", **xticks_transect_kw)
                if yticks_transect_kw:
                    ax2.tick_params("y", **yticks_transect_kw)

                if zlim is not None:
                    ax2.set_ylim(zlim)

                ax2.set_aspect(aspect_transect)
            else:
                # 2D field without vertical dimension
                if fixed_dim == "x":
                    tmap = data_at_time.isel({dim_x: dim1_idx, dim_y: slice(j_min, j_max)})
                    tx = ydata_full.isel({dim_y: slice(j_min, j_max)})
                    tx_label = ylabel_kw.get("ylabel") or dim_y
                    fixed_desc = f"{dim_x} = {x_fixed:.2f}" if np.issubdtype(xdata_full.dtype, np.number) else f"{dim_x} #{dim1_idx}"
                    if transect_ylim is not None:
                        ax2.set_xlim((min(transect_ylim), max(transect_ylim)))
                    elif ylim is not None:
                        ax2.set_xlim(ylim)
                else:
                    tmap = data_at_time.isel({dim_y: dim2_idx, dim_x: slice(i_min, i_max)})
                    tx = xdata_full.isel({dim_x: slice(i_min, i_max)})
                    tx_label = xlabel_kw.get("xlabel") or dim_x
                    fixed_desc = f"{dim_y} = {y_fixed:.2f}" if np.issubdtype(ydata_full.dtype, np.number) else f"{dim_y} #{dim2_idx}"
                    if transect_xlim is not None:
                        ax2.set_xlim((min(transect_xlim), max(transect_xlim)))
                    elif xlim is not None:
                        ax2.set_xlim(xlim)

                ax2.plot(tx, tmap.values, color="black", linewidth=2)
                ax2.set_title(f"Transect ({fixed_desc})\n{variable}", fontsize=20)
                ax2.set_xlabel(tx_label, fontsize=15)
                ax2.set_ylabel(f"{variable} [{units}]", fontsize=15)
                ax2.grid(True)
                if zlim is not None:
                    ax2.set_ylim(zlim)
                cbar2 = None

            try:
                fig.tight_layout()
            except Exception:
                pass

            if output:
                return fig, (ax1, ax2), (cbar1, cbar2)
            else:
                return None
    except Exception:
        print(f"show_map failed\n{traceback.format_exc()}")
        return (None, None, None) if output else None

def show_map_save(
        dim_x: str, 
        dim_y: str, 
        dim_z: str,
        dim_time: str, 
        dataset: xr.Dataset,
        variable: str,
        xdata: xr.DataArray,
        ydata: xr.DataArray,
        zdata: xr.DataArray | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        altitude_index: int = 0,
        time_index: int = 0,
        cmap: str = "coolwarm",
        discrete_cmap: bool = False, 
        num_colors: int = 10,
        fix_cbar: bool = False, 
        contour1_name: str | None = None,
        contour1_show: bool = False,
        contour1_label: bool = False,
        contour2_name: str | None = None, 
        contour2_show: bool = False, 
        contour2_label: bool = False, 
        mask_show: bool = False,
        mask_threshold: float = 0, 
        vmin: float | None = None,
        vmax: float | None = None,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        figsize: tuple = (20, 15),
        dpi: int = 100,
        aspect: str = "equal",
        pcolor_kw: dict | None = None,
        cbar_kw: dict | None = None,
        cbarlabel_kw: dict | None = None,
        cbarticks_kw: dict | None = None,
        title_kw: dict | None = None,
        xlabel_kw: dict | None = None,
        ylabel_kw: dict | None = None,
        xticks_kw: dict | None = None,
        yticks_kw: dict | None = None,
        contour1_kw: dict | None = None,
        contour2_kw: dict | None = None,
        mask_kw: dict | None = None,
        project: bool = False,
        map_crs = ccrs.PlateCarree(),
        data_crs = ccrs.PlateCarree(),
        gridlabel_kw: dict | None = None,
        path: str = "",
        check_if_exist: bool = True,
        transect_show: bool = False,
        transect_axis: str = "x",
        transect_fixed_dim: str | None = None,
        transect_dim1_index: int = 0,
        transect_dim2_index: int = 0,
        transect_line_kw: dict | None = None,
        transect_xlim: tuple[float, float] | None = None,
        transect_ylim: tuple[float, float] | None = None,
        zlim: tuple[float, float] | None = None,
        zlim_transect: tuple[float, float] | None = None,
        cmap_transect: str = "coolwarm",
        discrete_cmap_transect: bool = False,
        num_colors_transect: int = 10,
        fix_cbar_transect: bool = False,
        vmin_transect: float | None = None,
        vmax_transect: float | None = None,
        pcolor_transect_kw: dict | None = None,
        cbar_transect_kw: dict | None = None,
        cbarlabel_transect_kw: dict | None = None,
        cbarticks_transect_kw: dict | None = None,
        title_transect_kw: dict | None = None,
        xlabel_transect_kw: dict | None = None,
        ylabel_transect_kw: dict | None = None,
        xticks_transect_kw: dict | None = None,
        yticks_transect_kw: dict | None = None,
        aspect_transect: str = "auto",
        max_pixels: int | None = None,
    ) -> None:
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"), (dim_time, "dim_time"))
    util.check_dataset(dataset, "dataset", required_vars=[variable])
    util.check_dataarray(xdata, "xdata")
    util.check_dataarray(ydata, "ydata")
    if zdata is not None:
        util.check_dataarray(zdata, "zdata")
    try:
        filename = path + (dataset[variable].name or variable).strip()
        if contour1_show:
            filename = filename + f"_{contour1_name}"
        if contour2_show:
            filename = filename + f"_{contour2_name}"
        if transect_show:
            filename = filename + f"_transect"
        filename = Path(filename)

        res = show_map(
            dim_x = dim_x, 
            dim_y = dim_y, 
            dim_z = dim_z, 
            dim_time = dim_time, 
            dataset = dataset, 
            variable = variable,
            xdata = xdata, 
            ydata = ydata,
            zdata = zdata,
            altitude_index = altitude_index, 
            time_index = time_index,
            cmap = cmap, 
            discrete_cmap = discrete_cmap, 
            num_colors = num_colors, 
            fix_cbar = fix_cbar, 
            contour1_name = contour1_name, 
            contour1_show = contour1_show, 
            contour1_label = contour1_label, 
            contour2_name = contour2_name, 
            contour2_show = contour2_show, 
            contour2_label = contour2_label, 
            mask_show = mask_show, 
            mask_threshold = mask_threshold, 
            vmin = vmin, 
            vmax = vmax,
            xlim = xlim,
            ylim = ylim,
            output = True,
            figsize = figsize,
            dpi = dpi,
            aspect = aspect,
            pcolor_kw = pcolor_kw,
            cbar_kw = cbar_kw,
            cbarlabel_kw = cbarlabel_kw,
            cbarticks_kw = cbarticks_kw,
            title_kw = title_kw,
            xlabel = xlabel,
            ylabel = ylabel,
            xlabel_kw = xlabel_kw,
            ylabel_kw = ylabel_kw,
            xticks_kw = xticks_kw,
            yticks_kw = yticks_kw,
            contour1_kw = contour1_kw,
            contour2_kw = contour2_kw,
            mask_kw = mask_kw,
            project = project,
            map_crs = map_crs,
            data_crs = data_crs,
            gridlabel_kw = gridlabel_kw,
            transect_show = transect_show,
            transect_axis = transect_axis,
            transect_fixed_dim = transect_fixed_dim,
            transect_dim1_index = transect_dim1_index,
            transect_dim2_index = transect_dim2_index,
            transect_line_kw = transect_line_kw,
            transect_xlim = transect_xlim,
            transect_ylim = transect_ylim,
            zlim = zlim,
            zlim_transect = zlim_transect,
            cmap_transect = cmap_transect,
            discrete_cmap_transect = discrete_cmap_transect,
            num_colors_transect = num_colors_transect,
            fix_cbar_transect = fix_cbar_transect,
            vmin_transect = vmin_transect,
            vmax_transect = vmax_transect,
            pcolor_transect_kw = pcolor_transect_kw,
            cbar_transect_kw = cbar_transect_kw,
            cbarlabel_transect_kw = cbarlabel_transect_kw,
            cbarticks_transect_kw = cbarticks_transect_kw,
            title_transect_kw = title_transect_kw,
            xlabel_transect_kw = xlabel_transect_kw,
            ylabel_transect_kw = ylabel_transect_kw,
            xticks_transect_kw = xticks_transect_kw,
            yticks_transect_kw = yticks_transect_kw,
            aspect_transect = aspect_transect,
            max_pixels = max_pixels,
        )
        if res is not None:
            fig = res[0]
            # Save image in /plot folder
            if check_if_exist:
                filename = check_filename(filepath=filename, extension=".png")
            else:
                filename = filename.with_suffix(".png")
                
            fig.savefig(filename, dpi=dpi)
            plt.close(fig)
            print(f"Image saved as {filename}")
        
        return None
    except Exception:
        print(f"show_map_save failed\n{traceback.format_exc()}")
        return None

def show_map_interactive_Jupyter(
        dim_x: str, 
        dim_y: str, 
        dim_z: str, 
        dim_time: str,
        dataset: xr.Dataset,
        xdata: xr.DataArray, 
        ydata: xr.DataArray,
        zdata: xr.DataArray | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        figsize: tuple = (20, 15),
        dpi: int = 100,
        aspect: str = "equal",
        pcolor_kw: dict | None = None,
        cbar_kw: dict | None = None,
        cbarlabel_kw: dict | None = None,
        cbarticks_kw: dict | None = None,
        title_kw: dict | None = None,
        xlabel_kw: dict | None = None,
        ylabel_kw: dict | None = None,
        xticks_kw: dict | None = None,
        yticks_kw: dict | None = None,
        contour1_kw: dict | None = None,
        contour2_kw: dict | None = None,
        mask_kw: dict | None = None,
        project: bool = False,
        map_crs = ccrs.PlateCarree(),
        data_crs = ccrs.PlateCarree(),
        gridlabel_kw: dict | None = None,
        path: str = "",
        check_if_exist: bool = True,
        transect_show: bool = False,
        transect_fixed_dim: str | None = None,
        transect_dim1_index: int | None = None,
        transect_dim2_index: int | None = None,
        transect_line_kw: dict | None = None,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        transect_xlim: tuple[float, float] | None = None,
        transect_ylim: tuple[float, float] | None = None,
        zlim: tuple[float, float] | None = None,
        zlim_transect: tuple[float, float] | None = None,
        cmap_transect: str = "coolwarm",
        fix_cbar_transect: bool = False,
        vmin_transect: float | None = None,
        vmax_transect: float | None = None,
        pcolor_transect_kw: dict | None = None,
        cbar_transect_kw: dict | None = None,
        cbarlabel_transect_kw: dict | None = None,
        cbarticks_transect_kw: dict | None = None,
        title_transect_kw: dict | None = None,
        xlabel_transect_kw: dict | None = None,
        ylabel_transect_kw: dict | None = None,
        xticks_transect_kw: dict | None = None,
        yticks_transect_kw: dict | None = None,
        aspect_transect: str = "auto",
        max_pixels: int | None = 1024,
        max_cache_frames: int = 16,
    ) -> None:
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"), (dim_time, "dim_time"))
    util.check_dataset(dataset, "dataset")
    util.check_dataarray(xdata, "xdata")
    util.check_dataarray(ydata, "ydata")
    if zdata is not None:
        util.check_dataarray(zdata, "zdata")
    try:
        xlabel_kw = dict(xlabel_kw or {})
        ylabel_kw = dict(ylabel_kw or {})
        if xlabel is not None and "xlabel" not in xlabel_kw:
            xlabel_kw["xlabel"] = xlabel
        if ylabel is not None and "ylabel" not in ylabel_kw:
            ylabel_kw["ylabel"] = ylabel

        if zdata is None:
            if dim_z in dataset.coords or dim_z in dataset.dims:
                zdata = dataset[dim_z]

        contour_option = []
        for var in list(dataset.data_vars.keys()):
            if "long_name" in dataset[var].attrs and "mask" in dataset[var].attrs["long_name"]:
                contour_option.append(var)
        if not contour_option:
            contour_option = ["None"]
        
        # Variable selection widget
        variable_dropdown = widgets.Dropdown(
            indent = False,
            options = list(dataset.data_vars.keys()),
            value = list(dataset.data_vars.keys())[0],   # Default variable selected
            description = "Var",
            style={'description_width': '50px'},
            layout = widgets.Layout(width='max-content', margin='0 1px 0 0')
        )
        # Contour selection widget
        contour_dropdown1 = widgets.Dropdown(
            options = contour_option,
            value = contour_option[0],   # Default contour selected
            description = '',
            style={'description_width': '0px'},
            layout = widgets.Layout(width='140px', margin='0 1px 0 0')
        )
        
        # Contour selection widget
        contour_dropdown2 = widgets.Dropdown(
            options = contour_option,
            value = contour_option[0],   # Default contour selected
            description = '',
            style={'description_width': '0px'},
            layout = widgets.Layout(width='140px', margin='0 1px 0 0')
        )
        
        cmap_dropdown = widgets.Text(
            value="RdBu_r",  # default value
            description="cmap",
            style={'description_width': '50px'},
            layout=widgets.Layout(width='140px', margin='0 1px 0 0')
        )
        # dim_z widget
        if dim_z in dataset.dims:   
            z_max = len(dataset[dim_z].values) - 1
            z_step = 1
        else:
            z_max = 0
            z_step = 0
        altitude_slider = widgets.BoundedIntText(
                min = 0,
                max = z_max,
                step = z_step,
                value = 0,
                description = "Altitude",
                style={'description_width': '50px'},
                layout = widgets.Layout(width='140px', margin='0 1px 0 0')
            )
        # dim_time widget
        if dim_time in dataset.dims:
            t_max = len(dataset[dim_time].values) - 1
            t_step = 1
        else:
            t_max = 0
            t_step = 0
        time_slider = widgets.BoundedIntText(
                min = 0,
                max = t_max,
                step = t_step,
                value = 0,
                description = "Time",
                style={'description_width': '50px'},
                layout = widgets.Layout(width='140px', margin='0 1px 0 0')
            )
        # Discrete colormap number of colors widget
        num_color_slider = widgets.BoundedIntText(
            indent = False,
            min = 2,
            max = 30,
            step = 1,
            value = 9,
            description = "Colors",
            style={'description_width': '50px'},
            layout = widgets.Layout(width='140px', margin='0 1px 0 0')
        )
        # Mask slider
        mask_slider = widgets.BoundedFloatText(
                min = -1000000,
                max = 1000000,
                step = 0.1,
                value = 0,
                description = "Mask (>)",
                style={'description_width': '60px'},
                layout = widgets.Layout(width='140px', margin='0 1px 0 0')
            )
        # Fix colorbar widget
        fix_cbar_checkbox = widgets.ToggleButton(
            value = False,
            description = "Fix cbar",
            button_style = '',
            icon = 'check',
            layout = widgets.Layout(width='100px', margin='0 1px 0 0')
        )
        # vmin slider
        vmin_slider = widgets.BoundedFloatText(
                min = -1000000,
                max = 1000000,
                step = 0.1,
                value = 0,
                description = "vmin",
                style={'description_width': '30px'},
                layout = widgets.Layout(width='100px', margin='0 1px 0 0')
            )
        # vmax slider
        vmax_slider = widgets.BoundedFloatText(
                min = -1000000,
                max = 1000000,
                step = 0.1,
                value = 0,
                description = "vmax",
                style={'description_width': '30px'},
                layout = widgets.Layout(width='100px', margin='0 1px 0 0')
            )
        # xlim slider
        xlim_toggle = widgets.ToggleButton(
            value = xlim is not None, description = 'xlim',
            layout = widgets.Layout(width='90px', margin='0 1px 0 0')
        )
        xmin = float(xdata.min())
        xmax = float(xdata.max())
        x_step = 0.1 if (xmax - xmin) < 100 else 1.0
        xlim1_val = xlim[0] if xlim is not None else xmin
        xlim2_val = xlim[1] if xlim is not None else xmax
        xlim1_slider = widgets.BoundedFloatText(
            min = min(xmin, xlim1_val),
            max = max(xmax, xlim1_val),
            step = x_step,
            value = xlim1_val,
            description = "xmin",
            style = {'description_width': '35px'},
            layout = widgets.Layout(width='90px', margin='0 1px 0 0')
        )
        xlim2_slider = widgets.BoundedFloatText(
            min = min(xmin, xlim2_val),
            max = max(xmax, xlim2_val),
            step = x_step,
            value = xlim2_val,
            description = "xmax",
            style = {'description_width': '35px'},
            layout = widgets.Layout(width='90px', margin='0 1px 0 0')
        )
        # ylim slider
        ylim_toggle = widgets.ToggleButton(
            value = ylim is not None, description = 'ylim',
            layout = widgets.Layout(width='90px', margin='0 1px 0 0')
        )
        ymin = float(ydata.min())
        ymax = float(ydata.max())
        y_step = 0.1 if (ymax - ymin) < 100 else 1.0
        ylim1_val = ylim[0] if ylim is not None else ymin
        ylim2_val = ylim[1] if ylim is not None else ymax
        ylim1_slider = widgets.BoundedFloatText(
            min = min(ymin, ylim1_val),
            max = max(ymax, ylim1_val),
            step = y_step,
            value = ylim1_val,
            description = "ymin",
            style = {'description_width': '35px'},
            layout = widgets.Layout(width='90px', margin='0 1px 0 0')
        )
        ylim2_slider = widgets.BoundedFloatText(
            min = min(ymin, ylim2_val),
            max = max(ymax, ylim2_val),
            step = y_step,
            value = ylim2_val,
            description = "ymax",
            style = {'description_width': '35px'},
            layout = widgets.Layout(width='90px', margin='0 1px 0 0')
        )
        # zlim slider (for transect vertical axis)
        target_zlim = zlim_transect if zlim_transect is not None else zlim
        zlim_toggle = widgets.ToggleButton(
            value = target_zlim is not None, description = 'zlim',
            layout = widgets.Layout(width='90px', margin='0 1px 0 0')
        )
        if zdata is not None:
            zmin = float(zdata.min())
            zmax = float(zdata.max())
        elif dim_z in dataset.dims or dim_z in dataset.coords:
            zmin = float(dataset[dim_z].min())
            zmax = float(dataset[dim_z].max())
        else:
            zmin, zmax = 0.0, 10000.0

        z_step = 0.1 if (zmax - zmin) < 100 else 10.0
        zlim1_val = target_zlim[0] if target_zlim is not None else zmin
        zlim2_val = target_zlim[1] if target_zlim is not None else zmax
        zlim1_slider = widgets.BoundedFloatText(
            min = min(zmin, zlim1_val),
            max = max(zmax, zlim1_val),
            step = z_step,
            value = zlim1_val,
            description = "zmin",
            style = {'description_width': '35px'},
            layout = widgets.Layout(width='90px', margin='0 1px 0 0')
        )
        zlim2_slider = widgets.BoundedFloatText(
            min = min(zmin, zlim2_val),
            max = max(zmax, zlim2_val),
            step = z_step,
            value = zlim2_val,
            description = "zmax",
            style = {'description_width': '35px'},
            layout = widgets.Layout(width='90px', margin='0 1px 0 0')
        )

        # Show contour widget
        contour_checkbox1 = widgets.ToggleButton(
            value = False,
            description = 'Contour 1',
            button_style = '',
            icon = 'check',
            layout = widgets.Layout(width='140px', margin='0 1px 0 0')
        )
        # Show contour label widget
        label_checkbox1 = widgets.ToggleButton(
            value = False,
            description = 'Contour 1 label',
            button_style = '',
            icon = 'check',
            layout = widgets.Layout(width='140px', margin='0 1px 0 0')
        )
        # Show contour widget
        contour_checkbox2 = widgets.ToggleButton(
            value = False,
            description = 'Contour 2',
            button_style = '',
            icon = 'check',
            layout = widgets.Layout(width='140px', margin='0 1px 0 0')
        )
        # Show contour label widget
        label_checkbox2 = widgets.ToggleButton(
            value = False,
            description = 'Contour 2 label',
            button_style = '',
            icon = 'check',
            layout = widgets.Layout(width='140px', margin='0 1px 0 0')
        )
        # Discrete colorbar widget
        discrete_cmap_checkbox = widgets.ToggleButton(
            value = False,
            description = 'Discrete cmap',
            button_style = '',
            icon = 'check',
            layout = widgets.Layout(width='140px', margin='0 1px 0 0')
        )
        # Show mask widget
        mask_checkbox = widgets.ToggleButton(
            value = False,
            description = 'Show Mask',
            button_style = '',
            icon = 'check',
            layout = widgets.Layout(width='140px', margin='0 1px 0 0')
        )
        # Button to save current image
        save_button = widgets.Button(
            description = "Save Plot",
            layout = widgets.Layout(width='140px', margin='0 1px 0 0')
        )

        # =========================
        #    TRANSECT WIDGETS
        # =========================
        transect_checkbox = widgets.ToggleButton(
            value = transect_show,
            description = 'Transect',
            button_style = '',
            icon = 'check',
            layout = widgets.Layout(width='140px', margin='0 1px 0 0')
        )

        initial_fix_x = (transect_fixed_dim in [dim_x, "x", "dim1"]) if transect_fixed_dim is not None else False
        fix_dim_checkbox = widgets.ToggleButton(
            value = initial_fix_x,
            description = f'Fix {dim_x}' if initial_fix_x else f'Fix {dim_y}',
            button_style = '',
            icon = 'check',
            layout = widgets.Layout(width='140px', margin='0 1px 0 0')
        )

        def on_fix_dim_change(change):
            if change['new']:
                fix_dim_checkbox.description = f'Fix {dim_x}'
            else:
                fix_dim_checkbox.description = f'Fix {dim_y}'

        fix_dim_checkbox.observe(on_fix_dim_change, names='value')

        dim1_max = len(xdata) - 1 if hasattr(xdata, '__len__') else 0
        dim2_max = len(ydata) - 1 if hasattr(ydata, '__len__') else 0

        initial_dim1 = transect_dim1_index if transect_dim1_index is not None else max(0, dim1_max // 2)
        initial_dim2 = transect_dim2_index if transect_dim2_index is not None else max(0, dim2_max // 2)

        dim1_slider = widgets.BoundedIntText(
            min = 0,
            max = max(0, dim1_max),
            step = 1 if dim1_max > 0 else 0,
            value = max(0, min(initial_dim1, dim1_max)),
            description = dim_x,
            style = {'description_width': '50px'},
            layout = widgets.Layout(width='140px', margin='0 1px 0 0')
        )

        dim2_slider = widgets.BoundedIntText(
            min = 0,
            max = max(0, dim2_max),
            step = 1 if dim2_max > 0 else 0,
            value = max(0, min(initial_dim2, dim2_max)),
            description = dim_y,
            style = {'description_width': '50px'},
            layout = widgets.Layout(width='140px', margin='0 1px 0 0')
        )

        # Transect Colorbar widgets
        fix_cbar_transect_checkbox = widgets.ToggleButton(
            value = fix_cbar_transect,
            description = "Fix cbar (T)",
            button_style = '',
            icon = 'check',
            layout = widgets.Layout(width='140px', margin='0 1px 0 0')
        )

        cmap_transect_text = widgets.Text(
            value = cmap_transect,
            description = "cmap (T)",
            style = {'description_width': '60px'},
            layout = widgets.Layout(width='140px', margin='0 1px 0 0')
        )

        vmin_transect_slider = widgets.BoundedFloatText(
            min = -1000000,
            max = 1000000,
            step = 0.1,
            value = vmin_transect if vmin_transect is not None else 0,
            description = "vmin (T)",
            style = {'description_width': '55px'},
            layout = widgets.Layout(width='140px', margin='0 1px 0 0')
        )

        vmax_transect_slider = widgets.BoundedFloatText(
            min = -1000000,
            max = 1000000,
            step = 0.1,
            value = vmax_transect if vmax_transect is not None else 0,
            description = "vmax (T)",
            style = {'description_width': '55px'},
            layout = widgets.Layout(width='140px', margin='0 1px 0 0')
        )

        # Transect length (xlim / ylim) widgets
        transect_xlim_toggle = widgets.ToggleButton(
            value = transect_xlim is not None,
            description = 'xlim (T)',
            layout = widgets.Layout(width='90px', margin='0 1px 0 0')
        )
        tx1_val = transect_xlim[0] if transect_xlim is not None else xmin
        tx2_val = transect_xlim[1] if transect_xlim is not None else xmax
        transect_xlim1_slider = widgets.BoundedFloatText(
            min = min(xmin, tx1_val),
            max = max(xmax, tx1_val),
            step = x_step,
            value = tx1_val,
            description = "xmin",
            style = {'description_width': '35px'},
            layout = widgets.Layout(width='90px', margin='0 1px 0 0')
        )
        transect_xlim2_slider = widgets.BoundedFloatText(
            min = min(xmin, tx2_val),
            max = max(xmax, tx2_val),
            step = x_step,
            value = tx2_val,
            description = "xmax",
            style = {'description_width': '35px'},
            layout = widgets.Layout(width='90px', margin='0 1px 0 0')
        )

        transect_ylim_toggle = widgets.ToggleButton(
            value = transect_ylim is not None,
            description = 'ylim (T)',
            layout = widgets.Layout(width='90px', margin='0 1px 0 0')
        )
        ty1_val = transect_ylim[0] if transect_ylim is not None else ymin
        ty2_val = transect_ylim[1] if transect_ylim is not None else ymax
        transect_ylim1_slider = widgets.BoundedFloatText(
            min = min(ymin, ty1_val),
            max = max(ymax, ty1_val),
            step = y_step,
            value = ty1_val,
            description = "ymin",
            style = {'description_width': '35px'},
            layout = widgets.Layout(width='90px', margin='0 1px 0 0')
        )
        transect_ylim2_slider = widgets.BoundedFloatText(
            min = min(ymin, ty2_val),
            max = max(ymax, ty2_val),
            step = y_step,
            value = ty2_val,
            description = "ymax",
            style = {'description_width': '35px'},
            layout = widgets.Layout(width='90px', margin='0 1px 0 0')
        )

        # Organize widgets side by side using HBox
        vbox1 = widgets.VBox([variable_dropdown, altitude_slider, time_slider])
        vbox2 = widgets.VBox([contour_checkbox1, label_checkbox1, contour_dropdown1])
        vbox3 = widgets.VBox([contour_checkbox2, label_checkbox2, contour_dropdown2])
        vbox4 = widgets.VBox([discrete_cmap_checkbox, cmap_dropdown, num_color_slider])
        vbox5 = widgets.VBox([fix_cbar_checkbox, vmax_slider, vmin_slider])
        vbox6 = widgets.VBox([save_button, mask_checkbox, mask_slider])
        vbox7 = widgets.VBox([xlim_toggle, xlim1_slider, xlim2_slider])
        vbox8 = widgets.VBox([ylim_toggle, ylim1_slider, ylim2_slider])
        vbox9 = widgets.VBox([zlim_toggle, zlim1_slider, zlim2_slider])
        vbox10 = widgets.VBox([transect_checkbox, fix_dim_checkbox, dim1_slider, dim2_slider])
        vbox11 = widgets.VBox([fix_cbar_transect_checkbox, cmap_transect_text, vmax_transect_slider, vmin_transect_slider])
        vbox12 = widgets.VBox([transect_xlim_toggle, transect_xlim1_slider, transect_xlim2_slider])
        vbox13 = widgets.VBox([transect_ylim_toggle, transect_ylim1_slider, transect_ylim2_slider])

        # Group all widgets together with wrapping layout
        controls_vbox = widgets.HBox(
            [vbox1, vbox2, vbox3, vbox4, vbox5, vbox6, vbox7, vbox8, vbox9, vbox10, vbox11, vbox12, vbox13],
            layout=widgets.Layout(flex_wrap='wrap')
        )
        
        # Function to save current image when button is pressed
        def on_save_button_clicked(b):
            show_map_save(
                dim_x = dim_x, 
                dim_y = dim_y, 
                dim_z = dim_z, 
                dim_time = dim_time,
                dataset = dataset,
                variable = variable_dropdown.value,
                xdata = xdata, 
                ydata = ydata,
                zdata = zdata,
                altitude_index = altitude_slider.value, 
                time_index = time_slider.value,
                cmap = cmap_dropdown.value,
                discrete_cmap = discrete_cmap_checkbox.value,
                num_colors = num_color_slider.value,
                fix_cbar = fix_cbar_checkbox.value,
                contour1_name = contour_dropdown1.value,
                contour1_show = contour_checkbox1.value,
                contour1_label = label_checkbox1.value,
                contour2_name = contour_dropdown2.value,
                contour2_show = contour_checkbox2.value,
                contour2_label = label_checkbox2.value,
                mask_show = mask_checkbox.value,
                mask_threshold = mask_slider.value,
                vmin = vmin_slider.value,
                vmax = vmax_slider.value,
                xlim = (xlim1_slider.value, xlim2_slider.value) if xlim_toggle.value else None,
                ylim = (ylim1_slider.value, ylim2_slider.value) if ylim_toggle.value else None,
                figsize = figsize,
                dpi = dpi,
                aspect = aspect,
                pcolor_kw = pcolor_kw,
                cbar_kw = cbar_kw,
                cbarlabel_kw = cbarlabel_kw,
                cbarticks_kw = cbarticks_kw,
                title_kw = title_kw,
                xlabel = xlabel,
                ylabel = ylabel,
                xlabel_kw = xlabel_kw,
                ylabel_kw = ylabel_kw,
                xticks_kw = xticks_kw,
                yticks_kw = yticks_kw,
                contour1_kw = contour1_kw,
                contour2_kw = contour2_kw,
                mask_kw = mask_kw,
                project = project,
                map_crs = map_crs,
                data_crs = data_crs,
                gridlabel_kw = gridlabel_kw,
                path = path,
                check_if_exist = check_if_exist,
                transect_show = transect_checkbox.value,
                transect_fixed_dim = dim_x if fix_dim_checkbox.value else dim_y,
                transect_dim1_index = dim1_slider.value,
                transect_dim2_index = dim2_slider.value,
                transect_line_kw = transect_line_kw,
                transect_xlim = (transect_xlim1_slider.value, transect_xlim2_slider.value) if transect_xlim_toggle.value else None,
                transect_ylim = (transect_ylim1_slider.value, transect_ylim2_slider.value) if transect_ylim_toggle.value else None,
                zlim = (zlim1_slider.value, zlim2_slider.value) if zlim_toggle.value else None,
                cmap_transect = cmap_transect_text.value,
                fix_cbar_transect = fix_cbar_transect_checkbox.value,
                vmin_transect = vmin_transect_slider.value,
                vmax_transect = vmax_transect_slider.value,
                pcolor_transect_kw = pcolor_transect_kw,
                cbar_transect_kw = cbar_transect_kw,
                cbarlabel_transect_kw = cbarlabel_transect_kw,
                cbarticks_transect_kw = cbarticks_transect_kw,
                title_transect_kw = title_transect_kw,
                xlabel_transect_kw = xlabel_transect_kw,
                ylabel_transect_kw = ylabel_transect_kw,
                xticks_transect_kw = xticks_transect_kw,
                yticks_transect_kw = yticks_transect_kw,
                aspect_transect = aspect_transect,
            )
                    
        # Link button to the save function
        save_button.on_click(on_save_button_clicked)

        # Bounded LRU cache for rendered frame slices so scrubbing styles/sliders or revisiting
        # recent frames does not recompute Dask graphs or re-fetch remote Zarr chunks.
        _frame_cache: OrderedDict[tuple, xr.Dataset] = OrderedDict()

        def _get_cached_frame_dataset(**kw):
            it = kw["time_index"]
            iz = kw["altitude_index"]
            need_c1 = kw["contour1_show"] and kw["contour1_name"] != "None"
            need_c2 = kw["contour2_show"] and kw["contour2_name"] != "None"
            transect_on = kw["transect_show"]
            key = (
                kw["variable"],
                None if transect_on else iz,
                it,
                kw["contour1_name"] if need_c1 else None,
                kw["contour2_name"] if need_c2 else None,
                transect_on,
            )
            if key in _frame_cache:
                _frame_cache.move_to_end(key)
                return _frame_cache[key], (iz if transect_on else 0), 0

            needed_vars = [kw["variable"]]
            if need_c1 and kw["contour1_name"] not in needed_vars:
                needed_vars.append(kw["contour1_name"])
            if need_c2 and kw["contour2_name"] not in needed_vars:
                needed_vars.append(kw["contour2_name"])

            sub_ds = dataset[needed_vars]
            if dim_time in sub_ds.dims:
                sub_ds = sub_ds.isel({dim_time: [it]})
            if (not transect_on) and (dim_z in sub_ds.dims):
                sub_ds = sub_ds.isel({dim_z: [iz]})
            if any(util.is_dask(sub_ds[v]) for v in needed_vars):
                sub_ds = sub_ds.compute()

            if max_cache_frames > 0:
                _frame_cache[key] = sub_ds
                while len(_frame_cache) > max_cache_frames:
                    _frame_cache.popitem(last=False)
            return sub_ds, (iz if transect_on else 0), 0

        def show_map_wrapper(**kw):
            frame_ds, frame_iz, frame_it = _get_cached_frame_dataset(**kw)
            res = show_map(
                dim_x           = dim_x, 
                dim_y           = dim_y, 
                dim_z           = dim_z, 
                dim_time        = dim_time,
                dataset         = frame_ds, 
                variable        = kw["variable"],
                xdata           = xdata, 
                ydata           = ydata,
                zdata           = zdata,
                altitude_index  = frame_iz,
                time_index      = frame_it,
                max_pixels      = max_pixels,
                cmap            = kw["cmap"], 
                discrete_cmap   = kw["discrete_cmap"],
                num_colors      = kw["num_colors"], 
                fix_cbar        = kw["fix_cbar"],
                contour1_name   = kw["contour1_name"],
                contour1_show   = kw["contour1_show"],
                contour1_label  = kw["contour1_label"],
                contour2_name   = kw["contour2_name"],
                contour2_show   = kw["contour2_show"],
                contour2_label  = kw["contour2_label"],
                mask_show       = kw["mask_show"],
                mask_threshold  = kw["mask_threshold"],
                vmin            = kw["vmin"], 
                vmax            = kw["vmax"],
                xlim            = (kw["xlim1"], kw["xlim2"]) if kw["use_xlim"] else None,
                ylim            = (kw["ylim1"], kw["ylim2"]) if kw["use_ylim"] else None,
                figsize         = figsize, 
                dpi             = dpi, 
                aspect          = aspect,
                pcolor_kw       = pcolor_kw, 
                cbar_kw         = cbar_kw,
                cbarlabel_kw    = cbarlabel_kw, 
                cbarticks_kw    = cbarticks_kw,
                title_kw        = title_kw,
                xlabel          = xlabel,
                ylabel          = ylabel,
                xlabel_kw       = xlabel_kw, 
                ylabel_kw       = ylabel_kw, 
                xticks_kw       = xticks_kw, 
                yticks_kw       = yticks_kw,
                contour1_kw     = contour1_kw, 
                contour2_kw     = contour2_kw,
                mask_kw         = mask_kw, 
                project         = project,
                map_crs         = map_crs, 
                data_crs        = data_crs,
                gridlabel_kw    = gridlabel_kw, 
                output          = True,
                transect_show   = kw["transect_show"],
                transect_fixed_dim = dim_x if kw["fix_dim"] else dim_y,
                transect_dim1_index = kw["dim1_index"],
                transect_dim2_index = kw["dim2_index"],
                transect_line_kw = transect_line_kw,
                transect_xlim   = (kw["transect_xlim1"], kw["transect_xlim2"]) if kw["use_transect_xlim"] else None,
                transect_ylim   = (kw["transect_ylim1"], kw["transect_ylim2"]) if kw["use_transect_ylim"] else None,
                zlim            = (kw["zlim1"], kw["zlim2"]) if kw["use_zlim"] else None,
                cmap_transect   = kw["cmap_transect"],
                fix_cbar_transect = kw["fix_cbar_transect"],
                vmin_transect   = kw["vmin_transect"],
                vmax_transect   = kw["vmax_transect"],
                pcolor_transect_kw = pcolor_transect_kw,
                cbar_transect_kw = cbar_transect_kw,
                cbarlabel_transect_kw = cbarlabel_transect_kw,
                cbarticks_transect_kw = cbarticks_transect_kw,
                title_transect_kw = title_transect_kw,
                xlabel_transect_kw = xlabel_transect_kw,
                ylabel_transect_kw = ylabel_transect_kw,
                xticks_transect_kw = xticks_transect_kw,
                yticks_transect_kw = yticks_transect_kw,
                aspect_transect = aspect_transect,
            )
            if res is not None and res[0] is not None:
                _display_jupyter_figure(res[0], dpi=dpi)

        # Connect all control widgets to a dedicated Output widget displayed *before*
        # rendering the initial plot so the frontend OutputView is mounted first.
        plot_out = widgets.Output()
        interactive_controls = {
            "variable"          : variable_dropdown,
            "altitude_index"    : altitude_slider,
            "time_index"        : time_slider,
            "cmap"              : cmap_dropdown,
            "discrete_cmap"     : discrete_cmap_checkbox,
            "num_colors"        : num_color_slider,
            "fix_cbar"          : fix_cbar_checkbox,
            "contour1_name"     : contour_dropdown1,
            "contour1_show"     : contour_checkbox1,
            "contour1_label"    : label_checkbox1,
            "contour2_name"     : contour_dropdown2,
            "contour2_show"     : contour_checkbox2,
            "contour2_label"    : label_checkbox2,
            "mask_show"         : mask_checkbox,
            "mask_threshold"    : mask_slider,
            "vmin"              : vmin_slider,
            "vmax"              : vmax_slider,
            "use_xlim"          : xlim_toggle,
            "xlim1"             : xlim1_slider,
            "xlim2"             : xlim2_slider,
            "use_ylim"          : ylim_toggle,
            "ylim1"             : ylim1_slider,
            "ylim2"             : ylim2_slider,
            "use_zlim"          : zlim_toggle,
            "zlim1"             : zlim1_slider,
            "zlim2"             : zlim2_slider,
            "transect_show"     : transect_checkbox,
            "fix_dim"           : fix_dim_checkbox,
            "dim1_index"        : dim1_slider,
            "dim2_index"        : dim2_slider,
            "fix_cbar_transect" : fix_cbar_transect_checkbox,
            "cmap_transect"     : cmap_transect_text,
            "vmin_transect"     : vmin_transect_slider,
            "vmax_transect"     : vmax_transect_slider,
            "use_transect_xlim" : transect_xlim_toggle,
            "transect_xlim1"    : transect_xlim1_slider,
            "transect_xlim2"    : transect_xlim2_slider,
            "use_transect_ylim" : transect_ylim_toggle,
            "transect_ylim1"    : transect_ylim1_slider,
            "transect_ylim2"    : transect_ylim2_slider,
        }

        def _render_current(_change=None):
            kw = {name: w.value for name, w in interactive_controls.items()}
            with plot_out:
                clear_output(wait=True)
                show_map_wrapper(**kw)

        for _w in interactive_controls.values():
            _w.observe(_render_current, names="value")

        # Display all widgets in a clean layout before triggering the initial draw
        display(controls_vbox, plot_out)
        _render_current()
        
        return None
    except Exception:
        print(f"show_map_interactive_Jupyter failed\n{traceback.format_exc()}")
        return None

def plotly_3D(
        x2d: np.ndarray,
        y2d: np.ndarray,
        z2d: np.ndarray,
        surf2d: np.ndarray,
        title2d: str,
        x3d: np.ndarray,
        y3d: np.ndarray,
        z3d: np.ndarray,
        vol3d: np.ndarray,
        title3d: str,
        title: str,
        figwidth: int = 960,
        figheight: int = 540,
        scatt3d: bool = False,
        scatter_kw: dict | None = None,
        surface_kw: dict | None = None,
        isosurface_kw: dict | None = None,
        layout_kw: dict | None = None,
        ):
        scatter_kw = {
            "mode" : "markers",
            "marker": {
                "size": 1, "color": "rgba(180,180,180,1)",
                "opacity": 1, "line":{
                                    "color": "rgba(130,130,130,1)",
                                    "width": 1
                                }
            },
            **(scatter_kw or {})
        }
        surface_kw = {
            "colorscale": "RdBu", "reversescale": True, "showscale": True,
            "name": title2d, 
            "colorbar": {"title": title2d, "x": 1.05, "thickness": 12,
                         "len": 0.5, "tickfont": {"size": 10},},
            **(surface_kw or {})
        }
        isosurface_kw = {
            "isomin": 0.1, "isomax": 1, "surface_count": 5,
            "opacity": 1, 
            "colorscale": [[0, 'rgba(180, 180, 180, 1)'],
                           [1, 'rgba(180,180,180,1)']],
            "flatshading": False, "showscale": False,
            "caps": {"x_show": True,"y_show": True,"z_show": False},
            "lighting": {"ambient": 0.65, "diffuse": 0.5, "fresnel": 0.25, 
                         "specular": 0.25, "roughness": 0.25,},
            "lightposition":{"x": -200, "y": 200, "z": 100,},
            **(isosurface_kw or {})
        }
        layout_kw = { # fig.layout.scene.camera
            "scene": {
                "aspectmode": "manual",
                "aspectratio": {"x": 1, "y": 1, "z": 0.2},
                "xaxis": {
                    "title": "x (km)",
                    "title_font": {"size": 10, "color": "black"},
                    "showbackground": True,
                    "backgroundcolor": "rgb(30,45,60)",
                    "showgrid": True,
                    "gridcolor": "white",
                    "zeroline": False,
                    "zerolinewidth": 2,
                    "zerolinecolor": "white",
                    "ticks": "outside",
                    "tickangle": 0,
                    "tickwidth": 2,
                    "ticklen": 5,
                    "tickmode": "array",
                    "tickcolor": "white",
                    "tickvals": [x2d.min(), x2d.max()],
                    "tickfont": {"size": 10, "color": "black"},
                },
                "yaxis": {
                    "title": "y (km)",
                    "title_font": {"size": 10, "color": "black"},
                    "showbackground": True,
                    "backgroundcolor": "rgb(30,45,60)",
                    "showgrid": True,
                    "gridcolor": "white",
                    "zeroline": False,
                    "zerolinewidth": 2,
                    "zerolinecolor": "white",
                    "ticks": "outside",
                    "tickangle": 0,
                    "tickwidth": 2,
                    "ticklen": 5,
                    "tickmode": "array",
                    "tickcolor": "white",
                    "tickvals": [y2d.min(), y2d.max()],
                    "tickfont": {"size": 10, "color": "black"},
                },
                "zaxis": {
                    "title": "z (km)",
                    "title_font": {"size": 10, "color": "black"},
                    "showbackground": True,
                    "backgroundcolor": "rgb(30,45,60)",
                    "showgrid": False,
                    "gridcolor": "white",
                    "zeroline": False,
                    "zerolinewidth": 2,
                    "zerolinecolor": "white",
                    "ticks": "inside",
                    "tickcolor": "white",
                    "tickangle": 0,
                    "tickwidth": 2,
                    "ticklen": 5,
                    "tickvals": [5, 10, 15, 20],
                    "ticktext": [str(z) for z in [5, 10, 15, 20]],
                    "tickfont": {"size": 10, "color": "black"},
                },
            },
            "scene_camera": {
                "center": {"x": -0.43, "y": -0.16, "z": 0.09},
                "eye": {"x": -1.15, "y": -1.24, "z": 0.48},
                "projection": {"type": "perspective"},
                "up": {"x": 0, "y": 0, "z": 1},
            },
            "title": {
                "text": title,
                "x": 0.5,
                "y": 0.8,
                "xanchor": "center",
                "font": {"size": 12},
            },
            "margin": {"l": 0, "r": 0, "b": 0, "t": 0},
            "showlegend": True,
            **(layout_kw or {})
        }
        if scatt3d:
            i = np.where(vol3d > 0)

            fig = go.FigureWidget(
                data=[
                    go.Scatter3d(
                        x=x3d[i],
                        y=y3d[i],
                        z=z3d[i],
                        **scatter_kw
                    ),
                    go.Surface(
                        z=z2d,
                        x=x2d,
                        y=y2d,
                        surfacecolor=surf2d,
                        **surface_kw
                    ),
                ]
            )
        else:
            fig = go.FigureWidget(
                data=[
                    go.Isosurface(
                        x=x3d.flatten(),
                        y=y3d.flatten(),
                        z=z3d.flatten(),
                        value=vol3d.flatten(),
                        name=title3d,
                        **isosurface_kw
                    ),
                    go.Surface(
                        z=z2d,
                        x=x2d,
                        y=y2d,
                        surfacecolor=surf2d,
                        **surface_kw
                    ),
                ]
            )
        
        fig.update_layout(
            width=figwidth,
            height=figheight,
            **layout_kw
        )

        return fig

#-----------------------------------------------------------------------------
# Animations (MP4, GIF)
#-----------------------------------------------------------------------------
def panel(
    fig,
    ax,
    plot_fn = None,
    plot_kw: dict | None = None,
    # Map parameters (optional, only used if plot_fn is None)
    it: int | None = None,
    x: np.ndarray | None = None,
    y: np.ndarray | None = None,
    data: xr.DataArray | None = None,
    dim_time: str | None = None,
    dim_z: str | None = None,
    iz: int = 0,
    contours: list | None = None,
    contour_label: bool | None = False,
    subtitles: list | None = None,
    common_kw: dict | None = None,
    map_kw: dict | None = None,
    contours_kw: list | None = None,
    verbose: bool = True,
    ):
    """
    Draw one complete titled panel.
    If plot_fn is provided: custom plot
    Otherwise: map + optional contours
    """
    
    # Custom plot mode
    if plot_fn is not None:
        plot_kw = plot_kw or {}
        # Call the custom plot function
        fig, ax, cbar = plot_fn(fig=fig, ax=ax, **plot_kw)
        
        return fig, ax, cbar
    
    # Map mode (original behavior)
    contours = contours or []
    contours_kw = contours_kw or [{"colors": "black", "linewidths": 2}] * len(contours)
    map_kw = map_kw or {}
    common_kw = common_kw or {}

    if verbose and len(contours) != len(contours_kw):
        print(
            f"Warning: contours ({len(contours)}) and contours_kw "
            f"({len(contours_kw)}) have different lengths, "
            "zip will stop at the shortest"
        )

    if (common_kw.get("title_kw") or {}).get("label") is None:
        if common_kw.get("title_kw") is None:
            common_kw["title_kw"] = {}
        common_kw["title_kw"]["label"] = build_title(
            data=data, dim_time=dim_time, 
            it=it, dim_z=dim_z, iz=iz,
            contours=contours, subtitles=subtitles,
        )
    
    data_it = safe_slice(arr=data, it=it, dim_time=dim_time, dim_z=dim_z, iz=iz)

    if "cbarlabel_kw" not in map_kw:
        map_kw["cbarlabel_kw"] = {}
    if "label" not in map_kw["cbarlabel_kw"]:
        map_kw["cbarlabel_kw"]["label"] = f"{data.attrs.get('long_name', '').strip()} [{data.attrs.get('units', '').strip()}]"

    fig, ax, cbar = map(
        x=x, y=y, data=data_it,
        fig=fig, ax=ax,
        **map_kw, **common_kw,
    )

    for c, c_kw in zip(contours, contours_kw):
        c_it = safe_slice(arr=c, it=it, dim_time=dim_time, dim_z=dim_z, iz=iz)
        fig, ax, _ = contour(
            x = x, 
            y = y, 
            contour = c_it if contour_label else c_it>0,
            fig = fig, 
            ax = ax,
            contour_kw = c_kw,
            **common_kw,
        )

    return fig, ax, cbar

def frame(
    it: int,
    panels: list[dict],
    figsize: tuple = (25, 15),
    dpi: int = 100,
    fig_kw: dict | None = {},
    panel_groups: list[list[int]] | None = None,
    ):
    """
    Draw a full figure with 1..N panels, for time index `it`.
    Each entry in `panels` is a dict of kwargs forwarded to `panel`.
    
    panel_groups: list of lists specifying which panels share axes.
    Example: panel_groups=[[0, 1], [2]] means panels 0&1 on same ax, 
    panel 2 separate.
    Note: All panels in a group must have compatible projections 
    (all None or same crs).
    """
    util.check_type(it, (int, np.integer), "it")
    util.check_type(panels, (list, tuple), "panels")
    try:
        fig_kw = fig_kw or {}
        gridspec_kw = fig_kw.pop("gridspec_kw", {})

        # Default: each panel on its own axis
        if panel_groups is None:
            panel_groups = [[i] for i in range(len(panels))]
        
        num_groups = len(panel_groups)

        # Each panel may request project=True with its own map_crs (passed
        # via common_kw, since that's what panel forwards into map). The
        # axis for a projected panel must be a GeoAxes built with that crs
        # up front — plt.subplots can't make all-plain axes and then turn
        # one into a GeoAxes after the fact.
        projections = []
        for group in panel_groups:
            # Check all panels in group for projection
            proj = None
            for panel_idx in group:
                spec = panels[panel_idx]
                common_kw = spec.get("common_kw", {}) or {}
                map_kw = spec.get("map_kw", {}) or {}
                project = common_kw.get("project", map_kw.get("project", False))
                map_crs = common_kw.get("map_crs", map_kw.get("map_crs", None))
                
                if project:
                    if proj is None:
                        proj = map_crs
                    elif proj != map_crs:
                        print("Warning: Incompatible projections in "
                              f"group {group}. Using first projection.")
            
            projections.append(proj)  # Move outside inner loop

        fig = plt.figure(figsize=figsize, dpi=dpi, **fig_kw)
        if gridspec_kw:
            gs = fig.add_gridspec(1, num_groups, **gridspec_kw)
            axes = [
                fig.add_subplot(gs[0, i], projection=proj) 
                for i, proj in enumerate(projections)
            ]
        else:
            axes = [
                fig.add_subplot(1, num_groups, i + 1, projection=proj)
                for i, proj in enumerate(projections)
            ]

        # Plot each panel on its corresponding axis
        for ax, group in zip(axes, panel_groups):
            for panel_idx in group:
                spec = panels[panel_idx]
                fig, ax, cbar = panel(it=it, fig=fig, ax=ax, **spec)

        return fig
    except Exception:
        print(f"frame failed\n{traceback.format_exc()}")
        return None

def animate(
    plot_fn,
    plot_fn_kw: dict,
    times: np.ndarray,
    fps: int = 5,
    dpi: int = 100,
    filepath: str = "",
    filename: str = "",
    output_fmt: str = "mp4",
    ) -> None:
    util.check_type(plot_fn_kw, dict, "plot_fn_kw")
    util.check_type(times, (np.ndarray, list, tuple, xr.DataArray), "times")
    util.check_positive(fps, "fps")
    try:
        # =========================
        #        FRAMES DIR
        # =========================
        filename = Path(filename)
        frames_dir = (Path(filepath) / filename).with_suffix("")
        frames_dir.mkdir(parents=True, exist_ok=True)

        # =========================
        #        FRAME LOOP
        # =========================
        frames = []
        for it in range(len(times)):
            print(f"Frame {it+1}/{len(times)}", end="\r")

            fig = plot_fn(it=it, **plot_fn_kw)
            if fig is None:
                print(f"\nSkipping frame {it}: plot_fn returned None")
                continue

            img_path = frames_dir / f"frame_{it:04d}.png"

            fig.savefig(img_path, dpi=dpi)

            # Append plot but argb to rgb (width, height, 4 -> 3)
            frames.append(imageio.imread(img_path)[:,:,:3])
            
            plt.close(fig)

        if not frames:
            print("No frames were produced, aborting save.")
            return None

        # =========================
        #           SAVE
        # =========================
        def save_output(ext, **kw):
            file = check_filename(filepath=frames_dir/filename, extension=ext)
            imageio.imwrite(file, frames, fps=fps, **kw)
            print(f"Saved: {file}")

        def save_mp4():
            save_output(".mp4")

        if output_fmt == "gif":
            save_output(".gif")
        elif output_fmt == "mp4":
            save_mp4()
        else:
            save_output(".gif")
            save_mp4()

        return None
    except Exception:
        print(f"animate failed\n{traceback.format_exc()}")
        return None

#-----------------------------------------------------------------------------
# Modular High-Level Figure & Animation API (deep_merge, render_figure, animate_figure)
#-----------------------------------------------------------------------------
import copy
from matplotlib.ticker import ScalarFormatter


def deep_merge(base: dict | None, override: dict | None) -> dict:
    """
    Recursively merge two dictionaries without mutating either input.

    Nested dictionaries are merged key-by-key so a per-axis or per-layer override
    (for example ``{"cbar_kw": {"extend": "neither"}}``) preserves sibling defaults
    (such as ``"fraction"`` and ``"pad"``) defined at the figure level.

    Parameters
    ----------
    base : dict or None
        Base dictionary providing default values.
    override : dict or None
        Override dictionary whose keys take precedence over ``base``.

    Returns
    -------
    dict
        New merged dictionary.
    """
    out = copy.deepcopy(base) if base else {}
    if not override:
        return out
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def format_axis_scientific(
    ax,
    axis: str = "y",
    fontsize: int = 32,
    xpad: float | None = None,
    ypad: float | None = None,
    use_math_text: bool = False,
    powerlimits: tuple[int, int] = (-2, 3),
    append_to_label: bool = False,
) -> None:
    """
    Apply scientific ``ScalarFormatter`` tick labels and relocate the scale multiplier.

    Parameters
    ----------
    ax : matplotlib.axes.Axes or None
        Target axes object.
    axis : {"x", "y", "both"}, default "y"
        Axis or axes to format.
    fontsize : int, default 32
        Font size for the relocated offset annotation when ``append_to_label=False``.
    xpad, ypad : float or None, optional
        Annotation point offsets relative to the axis corner.
    use_math_text : bool, default False
        Render the scientific scale factor using Matplotlib math text (e.g. ``10^3``).
    powerlimits : tuple of (int, int), default (-2, 3)
        Exponent thresholds outside which scientific formatting activates.
    append_to_label : bool, default False
        If True, append ``[<offset>]`` to the axis label instead of drawing an annotation.
    """
    if ax is None:
        return
    targets = ("y", "x") if axis == "both" else (axis,)
    for ax_name in targets:
        axis_obj = ax.yaxis if ax_name == "y" else ax.xaxis
        formatter = axis_obj.get_major_formatter()
        if not isinstance(formatter, ScalarFormatter):
            formatter = ScalarFormatter(useMathText=use_math_text)
            axis_obj.set_major_formatter(formatter)
        formatter.set_powerlimits(powerlimits)
        formatter.set_useMathText(use_math_text)
        axis_obj.get_offset_text().set_visible(False)
        formatter.set_locs(axis_obj.get_majorticklocs())
        offset = formatter.get_offset()
        if offset:
            if append_to_label:
                curr = ax.get_ylabel() if ax_name == "y" else ax.get_xlabel()
                if offset not in curr:
                    lbl = f"{curr} [{offset}]" if curr else offset
                    if ax_name == "y":
                        ax.set_ylabel(lbl)
                    else:
                        ax.set_xlabel(lbl)
            else:
                if ax_name == "y":
                    ax.annotate(
                        offset,
                        xy=(0.0, 1.0),
                        xycoords="axes fraction",
                        xytext=(0 if xpad is None else xpad, 10 if ypad is None else ypad),
                        textcoords="offset points",
                        fontsize=fontsize,
                        ha="left",
                        va="bottom",
                    )
                else:
                    ax.annotate(
                        offset,
                        xy=(1.0, 0.0),
                        xycoords="axes fraction",
                        xytext=(10 if xpad is None else xpad, -20 if ypad is None else ypad),
                        textcoords="offset points",
                        fontsize=fontsize,
                        ha="left",
                        va="top",
                    )


def format_cbar_scientific_bottom(
    cbar,
    fontsize: int = 36,
    xpad: float = -0.5,
    ypad: float = 1.0,
    use_math_text: bool = False,
    powerlimits: tuple[int, int] = (-2, 3),
) -> None:
    """
    Format a vertical colorbar using scientific notation and place the scale factor at the bottom.

    Parameters
    ----------
    cbar : matplotlib.colorbar.Colorbar or None
        Colorbar instance to format.
    fontsize : int, default 36
        Font size for the scientific offset label.
    xpad, ypad : float, default (-0.5, 1.0)
        Point offsets relative to the bottom-right corner of the colorbar axis.
    use_math_text : bool, default False
        Whether to format the scientific factor as math text.
    powerlimits : tuple of (int, int), default (-2, 3)
        Exponent thresholds for scientific notation.
    """
    if cbar is None:
        return
    cbar.formatter.set_powerlimits(powerlimits)
    cbar.formatter.set_useMathText(use_math_text)
    cbar.update_ticks()
    cbar.ax.yaxis.get_offset_text().set_visible(False)
    cbar.formatter.set_locs(cbar.ax.yaxis.get_majorticklocs())
    offset = cbar.formatter.get_offset()
    if offset:
        cbar.ax.annotate(
            offset,
            xy=(1.0, 0.0),
            xycoords="axes fraction",
            xytext=(xpad, ypad),
            textcoords="offset points",
            fontsize=fontsize,
            ha="left",
            va="top",
        )


def _slice_with_sel(arr, slice_sel: dict | None):
    """Slice an ``xr.DataArray`` along every dimension present in ``slice_sel``."""
    if arr is None or not slice_sel or not hasattr(arr, "dims"):
        return arr
    sel = {d: idx for d, idx in slice_sel.items() if d in arr.dims and idx is not None}
    return arr.isel(sel) if sel else arr


def _collect_finite_sample(data, max_samples: int = 4_000_000) -> np.ndarray:
    """
    Extract a compact 1D finite sample without loading huge 3D/4D arrays into RAM.
    """
    is_xr = hasattr(data, "dims") and hasattr(data, "isel")
    n_total = int(data.size) if hasattr(data, "size") else 0
    if n_total == 0:
        return np.empty(0, dtype=np.float32)

    def _to_finite_1d(obj) -> np.ndarray:
        if getattr(obj, "chunks", None) is not None and hasattr(obj, "compute"):
            raw = obj.compute().values
        else:
            raw = obj.values if hasattr(obj, "values") else np.asarray(obj)
        arr = np.asarray(raw)
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32, copy=False)
        return arr[np.isfinite(arr)]

    if n_total <= max_samples:
        return _to_finite_1d(data)

    ndim = int(data.ndim)
    shape = tuple(int(s) for s in data.shape)
    if ndim >= 3:
        n0 = shape[0]
        idx0 = np.unique(np.linspace(0, n0 - 1, min(n0, 32), dtype=int))
        slice_size = max(1, n_total // max(n0, 1))
        per_slice = max(1, max_samples // max(len(idx0), 1))
        spatial_stride = max(1, int(np.ceil(np.sqrt(slice_size / per_slice))))
        # Group sampled leading indices by Dask chunk (or single slab) so each HDF5 chunk is decompressed once
        if is_xr and getattr(data, "chunks", None) is not None and len(data.chunks) >= 1:
            d0 = data.dims[0]
            bounds = np.cumsum((0,) + tuple(int(c) for c in data.chunks[0]))
            groups = {}
            for i0 in idx0:
                c_idx = int(np.searchsorted(bounds, int(i0), side="right") - 1)
                groups.setdefault(c_idx, []).append(int(i0))
            parts = []
            for grp_idx in groups.values():
                sel_dict = {d0: grp_idx}
                if spatial_stride > 1 and ndim >= 2:
                    sel_dict[data.dims[-2]] = slice(None, None, spatial_stride)
                    sel_dict[data.dims[-1]] = slice(None, None, spatial_stride)
                fin = _to_finite_1d(data.isel(sel_dict))
                if fin.size > 0:
                    parts.append(fin)
            return np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)

        parts = []
        for i0 in idx0:
            if is_xr:
                d0 = data.dims[0]
                sl = data.isel({d0: int(i0)})
                if spatial_stride > 1 and sl.ndim >= 2:
                    sl = sl.isel({
                        sl.dims[-2]: slice(None, None, spatial_stride),
                        sl.dims[-1]: slice(None, None, spatial_stride),
                    })
            else:
                sl = data[int(i0)]
                if spatial_stride > 1 and sl.ndim >= 2:
                    sl = sl[..., ::spatial_stride, ::spatial_stride]
            fin = _to_finite_1d(sl)
            if fin.size > 0:
                parts.append(fin)
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)

    if ndim == 2:
        step = max(1, int(np.ceil(np.sqrt(n_total / max_samples))))
        if is_xr:
            sl = data.isel({data.dims[0]: slice(None, None, step), data.dims[1]: slice(None, None, step)})
        else:
            sl = data[::step, ::step]
        return _to_finite_1d(sl)

    step = max(1, int(np.ceil(n_total / max_samples)))
    sl = data.isel({data.dims[0]: slice(None, None, step)}) if is_xr else data[::step]
    return _to_finite_1d(sl)


def _compute_layer_bounds(
    data,
    vmin: float | None = None,
    vmax: float | None = None,
    qbounds: tuple[float, float] | None = None,
    symmetric: bool = False,
) -> tuple[float | None, float | None]:
    """
    Resolve finite ``(vmin, vmax)`` color limits with quantile and symmetric-bound support.

    Skips materializing ``data`` when explicit finite bounds are already supplied, and
    streams large/Dask arrays via compact finite sampling to avoid out-of-memory errors.
    """
    if symmetric:
        if vmin is not None and vmax is not None:
            return float(vmin), float(vmax)
        if vmin is None and vmax is not None:
            return -abs(float(vmax)), abs(float(vmax))
        if vmax is None and vmin is not None:
            return -abs(float(vmin)), abs(float(vmin))
        fin = _collect_finite_sample(data)
        q_hi = float(qbounds[1]) if (qbounds is not None and len(qbounds) == 2) else 0.99
        lim = float(np.quantile(np.abs(fin), q_hi)) if fin.size > 0 else 1.0
        lim = 1.0 if (not np.isfinite(lim) or lim == 0.0) else lim
        return -lim, lim

    if vmin is not None and vmax is not None:
        v0, v1 = float(vmin), float(vmax)
        if np.isfinite(v0) and np.isfinite(v1) and v1 > v0:
            return v0, v1

    if qbounds is None and vmin is None and vmax is None:
        return None, None

    fin = _collect_finite_sample(data)
    if qbounds is not None and len(qbounds) == 2:
        qmin, qmax = float(qbounds[0]), float(qbounds[1])
        if vmin is None and vmax is None:
            if fin.size > 0:
                q_lo, q_hi = np.quantile(fin, [qmin, qmax])
                vmin, vmax = float(q_lo), float(q_hi)
            else:
                vmin, vmax = 0.0, 1.0
        elif vmin is None:
            vmin = float(np.quantile(fin, qmin)) if fin.size > 0 else 0.0
        elif vmax is None:
            vmax = float(np.quantile(fin, qmax)) if fin.size > 0 else 1.0

    if vmin is not None and not np.isfinite(vmin):
        vmin = float(fin.min()) if fin.size > 0 else 0.0
    if vmax is not None and not np.isfinite(vmax):
        vmax = float(fin.max()) if fin.size > 0 else (0.0 if vmin is None else vmin) + 1.0
    if vmin is not None and vmax is not None and vmax <= vmin:
        dmax = float(fin.max()) if fin.size > 0 else vmin + 1.0
        vmax = dmax if (np.isfinite(dmax) and dmax > vmin) else vmin + 1.0
    return vmin, vmax


def _setup_geo_axis_once(ax, gridlabel_kw: dict | None = None, geo_kw: dict | None = None) -> None:
    """Configure coastlines, borders, land/ocean, and lat/lon gridlines once per Cartopy GeoAxes."""
    if getattr(ax, "_pyconv_geo_ready", False):
        return
    geo_opts = {
        "coastlines_res": "10m",
        "borders": True,
        "land": True,
        "ocean": True,
        "gridlines": True,
        **(geo_kw or {}),
    }
    if geo_opts.get("coastlines_res"):
        coast_kw = dict(geo_opts.get("coastlines_kw") or {})
        ax.coastlines(resolution=geo_opts["coastlines_res"], **coast_kw)
    if geo_opts.get("borders", True):
        borders_kw = {"linestyle": ":", **(geo_opts.get("borders_kw") or {})}
        ax.add_feature(cfeature.BORDERS, **borders_kw)
    if geo_opts.get("land", True):
        land_kw = {"facecolor": "lightgray", **(geo_opts.get("land_kw") or {})}
        ax.add_feature(cfeature.LAND, **land_kw)
    if geo_opts.get("ocean", True):
        ocean_kw = {"facecolor": "lightblue", **(geo_opts.get("ocean_kw") or {})}
        ax.add_feature(cfeature.OCEAN, **ocean_kw)
    if geo_opts.get("gridlines", True):
        gl_kw = {"draw_labels": True, **(geo_opts.get("gridlines_kw") or {})}
        gl = ax.gridlines(**gl_kw)
        gl.top_labels = False
        gl.right_labels = False
        gl_style = {"size": 15, **(gridlabel_kw or {})}
        gl.xlabel_style = gl_style
        gl.ylabel_style = gl_style
    ax._pyconv_geo_ready = True


def format_time_value(t_val, it: int | None = None, units: str | None = None) -> str:
    """
    Format a timestamp (``datetime64``, ``cftime``/``datetime``, or numeric day/hour/second)
    into a compact human-readable label for figure suptitles.
    """
    try:
        arr = np.asarray(t_val)
        val = arr[()] if arr.ndim == 0 else t_val
    except Exception:
        val = t_val

    try:
        if hasattr(val, "strftime"):
            return val.strftime("%Y-%m-%d %H:%M")
        if isinstance(val, np.datetime64) or np.issubdtype(type(val), np.datetime64):
            return np.datetime_as_string(np.datetime64(val, "m")).replace("T", " ")
        if isinstance(val, np.timedelta64) or np.issubdtype(type(val), np.timedelta64):
            total_min = int(round(val / np.timedelta64(1, "m")))
            day, rem = divmod(total_min, 1440)
            hh, mm = divmod(rem, 60)
            return f"Day {day} - {hh:02d}:{mm:02d}" if day > 0 else f"{hh:02d}:{mm:02d}"
        u = str(units or "").strip().lower()
        if isinstance(val, (int, np.integer)) and not u:
            return f"t = {int(val)}"
        fval = float(val)
        if not np.isfinite(fval):
            return f"t = {it}" if it is not None else ""
        if u.startswith("h"):
            total_min = int(round(fval * 60.0))
            hh, mm = divmod(total_min, 60)
            return f"{hh}h{mm:02d}"
        if u.startswith("s"):
            return f"t = {fval:.0f} s"
        day = int(np.floor(fval))
        total_min = int(round((fval - day) * 24.0 * 60.0))
        if total_min >= 1440:
            day += total_min // 1440
            total_min %= 1440
        hh, mm = divmod(total_min, 60)
        return f"Day {day} - {hh:02d}:{mm:02d}"
    except Exception:
        return f"t = {it}" if it is not None else str(val)


def _extract_coord_entry(panels: list[dict], dim_name: str, idx: int | None = None):
    """Return ``(value, units)`` for ``dim_name`` from the first xarray object found in ``panels``."""
    for pspec in panels:
        candidates = []
        for layer in (pspec.get("layers") or ()):
            for key in ("data", "u", "v", "w", "x", "y"):
                if key in layer and layer[key] is not None:
                    candidates.append(layer[key])
        for sub in (pspec.get("subtitles") or ()):
            candidates.append(sub)
        for obj in candidates:
            if not (hasattr(obj, "coords") and dim_name in obj.coords):
                continue
            coord = obj.coords[dim_name]
            units = (getattr(coord, "attrs", {}) or {}).get("units", "")
            arr = np.asarray(coord.values)
            if arr.ndim == 0:
                return arr[()], units
            if idx is not None and 0 <= int(idx) < len(arr):
                return arr[int(idx)], units
            if idx is None and len(arr) == 1:
                return arr[0], units
    return None, ""


def format_slice_time(ds_or_panels, slice_sel: dict | None = None, dim_time: str = "time") -> str:
    """
    Format the time coordinate for ``slice_sel`` from a Dataset, DataArray, or ``panels`` list.
    """
    idx = (slice_sel or {}).get(dim_time)
    if isinstance(ds_or_panels, list):
        val, units = _extract_coord_entry(ds_or_panels, dim_time, idx=idx)
        if val is not None:
            return format_time_value(val, it=idx, units=units)
        return f"t = {idx}" if idx is not None else ""
    if hasattr(ds_or_panels, "coords") and dim_time in ds_or_panels.coords:
        coord = ds_or_panels.coords[dim_time]
        units = (getattr(coord, "attrs", {}) or {}).get("units", "")
        arr = np.asarray(coord.values)
        if arr.ndim == 0:
            return format_time_value(arr[()], it=idx, units=units)
        if idx is not None and 0 <= int(idx) < len(arr):
            return format_time_value(arr[int(idx)], it=idx, units=units)
    return f"t = {idx}" if idx is not None else ""


def _resolve_suptitle(
    suptitle,
    panels: list[dict],
    slice_sel: dict | None,
    sweep_dim: str | None = None,
    sweep_coord=None,
) -> str | None:
    """Resolve static, dynamic callable, or automatic time/slice suptitle text."""
    if suptitle is None or suptitle is False or suptitle == "":
        return None
    if callable(suptitle):
        res = suptitle(slice_sel)
        return str(res) if res else None

    mode = str(suptitle)
    if mode not in ("time", "auto"):
        return mode

    sel = slice_sel or {}
    parts = []

    # 1. Time coordinate (prefer explicit time dim in slice_sel or scalar coord on panels)
    t_idx = sel.get("time")
    t_val, t_units = _extract_coord_entry(panels, "time", idx=t_idx)
    if t_val is None and sweep_dim == "time" and sweep_coord is not None and t_idx is not None:
        arr_sc = np.asarray(sweep_coord)
        if 0 <= int(t_idx) < len(arr_sc):
            t_val = arr_sc[int(t_idx)]
    if t_val is not None:
        parts.append(format_time_value(t_val, it=t_idx, units=t_units))
    elif t_idx is not None:
        parts.append(f"t = {int(t_idx)}")

    # 2. For mode=="auto", also append swept non-time coordinate (e.g. altitude sweep along z/zt)
    if mode == "auto":
        alt_dim = sweep_dim if (sweep_dim and sweep_dim != "time") else None
        if alt_dim is None and not parts:
            alt_dim = next((d for d in sel if d != "time" and sel[d] is not None), None)
        if alt_dim is not None and sel.get(alt_dim) is not None:
            a_idx = int(sel[alt_dim])
            a_val, a_units = _extract_coord_entry(panels, alt_dim, idx=a_idx)
            if a_val is None and sweep_dim == alt_dim and sweep_coord is not None:
                arr_sc = np.asarray(sweep_coord)
                if 0 <= a_idx < len(arr_sc):
                    a_val = arr_sc[a_idx]
            if alt_dim in ("z", "zt", "height") and a_val is not None:
                parts.append(f"z = {float(a_val):.1f} m")
            elif a_val is not None:
                u_sfx = f" {a_units}" if a_units else ""
                parts.append(f"{alt_dim} = {a_val}{u_sfx}")
            else:
                parts.append(f"{alt_dim} = {a_idx}")

    return "  |  ".join(parts) if parts else None


def _format_auto_panel_title(
    primary_data,
    mask_labels: list[str],
    subtitles: list,
    slice_sel: dict | None,
    z_coord=None,
    show_slice_info: bool = False,
) -> str:
    """Build a multi-line panel title from primary field metadata, scalar subtitles, and masks."""
    data_name = ""
    if primary_data is not None:
        attrs = getattr(primary_data, "attrs", {}) or {}
        data_name = str(attrs.get("long_name", getattr(primary_data, "name", "Field")) or "Field").strip()

    lines = []
    if data_name and (show_slice_info or (not subtitles and not mask_labels)):
        lines.append(data_name)

    if show_slice_info and slice_sel:
        info_bits = []
        for dim_name, idx in slice_sel.items():
            if idx is None:
                continue
            if dim_name in ("z", "zt", "height"):
                if z_coord is not None:
                    info_bits.append(f"{float(z_coord[idx]):.1f} m")
                elif primary_data is not None and hasattr(primary_data, "coords") and dim_name in primary_data.coords:
                    info_bits.append(f"{float(primary_data.coords[dim_name].values[idx]):.1f} m")
                else:
                    info_bits.append(f"{dim_name}={idx}")
            elif dim_name == "time":
                info_bits.append(f"t{idx}")
            else:
                info_bits.append(f"{dim_name}={idx}")
        if info_bits:
            lines.append(" - ".join(info_bits))

    if subtitles:
        sub_parts = []
        for s in subtitles:
            s_sl = _slice_with_sel(s, slice_sel)
            s_val = float(s_sl) if np.ndim(s_sl) == 0 else float(np.nanmean(s_sl))
            sub_parts.append(f"{getattr(s, 'name', 'metric')} {s_val:.2f}")
        lines.append(" ".join(sub_parts))

    if mask_labels:
        lines.append(" ".join(mask_labels))

    if not lines:
        return ""
    return "\n" + "\n".join(lines) + "\n"


def render_figure(
    panels: list[dict],
    x=None,
    y=None,
    nrows: int | None = None,
    ncols: int | None = None,
    figsize: tuple[float, float] | None = None,
    dpi: int = 100,
    layout: str | None = "compressed",
    gridspec_kw: dict | None = None,
    sharex: bool | str = False,
    sharey: bool | str = False,
    project: bool = False,
    map_crs=ccrs.PlateCarree(),
    data_crs=ccrs.PlateCarree(),
    slice_sel: dict | None = None,
    suptitle=None,
    suptitle_kw: dict | None = None,
    common_kw: dict | None = None,
    map_kw: dict | None = None,
    contour_kw: dict | None = None,
    contourf_kw: dict | None = None,
    plot_kw: dict | None = None,
    streamplot_kw: dict | None = None,
    layout_pad_kw: dict | None = None,
    return_axes: bool = False,
):
    """
    Build a modular single- or multi-axis Matplotlib figure from declarative panel specs.

    Each entry in ``panels`` describes one axis (projected Cartopy ``GeoAxes`` or
    Cartesian ``Axes``) containing any ordered stack of composable ``layers``
    (``"pcolormesh"``, ``"contourf"``, ``"contour"``, ``"streamplot"``, ``"quiver"``,
    ``"line"``, ``"scatter"``, ``"bar"``, ``"axvline"``, ``"axhline"``, ``"rect"``,
    or ``"custom"``). Every figure-level style dictionary (``common_kw``, ``map_kw``,
    ``contour_kw``, ``contourf_kw``, ``plot_kw``, ``streamplot_kw``) is recursively
    merged with per-panel and per-layer overrides via :func:`deep_merge`, allowing
    e.g. ``cbar_kw={"extend": "both"}`` on axis 1 and ``cbar_kw={"extend": "neither"}``
    on axis 2 without repeating unchanged colorbar options.

    Parameters
    ----------
    panels : list of dict
        Ordered list of panel specification dictionaries. Supported panel keys:

        - ``layers`` : list of dict
            Ordered drawing layers on this axis. Each layer dict specifies ``kind``
            (default ``"pcolormesh"`` if ``"data"`` is provided) plus layer options:

            * ``"pcolormesh"``: ``data``, optional ``x``/``y``, ``cmap``,
              ``discrete_cmap``, ``num_colors``, ``vmin``, ``vmax``, ``qbounds``
              (tuple ``(qmin, qmax)``), ``symmetric`` (bool), ``bounds_from_full``
              (bool, default ``False``), ``pcolor_kw``, ``cbar`` (bool, default True),
              ``cbar_group`` (str to share one colorbar across multiple panels),
              ``cbar_kw``, ``cbarlabel_kw``, ``cbarticks_kw``, ``cbar_nbins`` (int),
              ``cbar_sci_bottom`` (bool or dict), ``map_kw``.
            * ``"contourf"``: ``data``, optional ``x``/``y``, ``mask`` (bool: draws
              ``data > threshold`` with ``levels=[0.5, 1.5]``, skips empty masks),
              ``threshold`` (float, default ``0.0``), ``auto_levels`` (tuple
              ``(frac_lo, frac_hi, n_levels)`` for positive overlays such as 2D Gaussians),
              ``contourf_kw``, ``colors``/``cmap``/``levels``/``alpha``, ``cbar`` (bool),
              ``cbar_kw``, ``cbarlabel_kw``, ``cbarticks_kw``, ``label`` (str).
            * ``"contour"``: ``data``, optional ``x``/``y``, ``mask`` (bool: single
              ``levels=[0.5]`` boundary), ``threshold`` (float, default ``0.0``),
              ``contour_kw``, ``colors``/``linewidths``/``levels``, ``label`` (str).
            * ``"streamplot"``: ``u``, ``v`` (or ``w``), optional ``x``/``y``,
              ``streamplot_kw``.
            * ``"quiver"``: ``u``, ``v``, optional ``x``/``y``, ``quiver_kw``.
            * ``"line"`` (alias ``"plot"``): ``x``, ``y``, ``plot_kw`` (or inline style
              keys such as ``color``, ``linewidth``, ``linestyle``, ``marker``, ``label``).
            * ``"scatter"``: ``x``, ``y``, ``scatter_kw`` (or inline style keys).
            * ``"bar"``: ``x``, ``height`` (or ``y``), ``bar_kw`` (or inline style keys).
            * ``"axvline"`` / ``"axhline"``: ``pos`` (or ``x``/``y``), ``kw`` (or inline keys).
            * ``"rect"`` / ``"patch"``: ``xy``, ``width``, ``height``, ``patch_kw``
              (or pre-built ``patch`` artist).
            * ``"custom"``: ``fn`` callable ``fn(fig, ax, slice_sel)``.

        - ``x``, ``y`` : array-like, optional
            Panel-level coordinates overriding figure-level ``x``, ``y``.
        - ``project`` : bool, optional
            Override figure-level ``project`` for this axis (allows mixing Cartopy
            maps and Cartesian transects/curves in the same figure).
        - ``map_crs``, ``data_crs``, ``geo_kw`` : optional
            Per-panel Cartopy projection and map-feature options.
        - ``grid_pos`` : tuple, optional
            Explicit GridSpec position ``(row, col)`` (slices supported).
        - ``sharex_with``, ``sharey_with`` : int, optional
            Panel index whose x- or y-axis this panel shares.
        - ``title`` : str or ``"auto"``, optional
            Axis title string, or ``"auto"`` to compose title from field/subtitles/masks.
        - ``subtitles`` : list of xr.DataArray, optional
            Scalar or spatially averaged metrics appended to ``title="auto"``.
        - ``z_coord`` : array-like, optional
            Altitude coordinate used when ``show_slice_info=True`` in auto titles.
        - ``show_slice_info`` : bool, optional
            Include sliced ``z``/``time`` values in ``title="auto"``.
        - ``common_kw``, ``map_kw`` : dict, optional
            Per-panel style overrides deep-merged over figure defaults.
        - ``xlim``, ``ylim``, ``extent``, ``aspect``, ``invert_yaxis`` : optional
            Axis limits, geographic extent, aspect ratio, and y-axis inversion.
        - ``nbins`` : int or tuple of (int, int), optional
            Call ``ax.locator_params`` on Cartesian axes.
        - ``xticks``, ``yticks`` : sequence, optional
            Explicit tick positions.
        - ``grid_kw`` : dict, optional
            Passed to ``ax.grid(**grid_kw)``.
        - ``spine_kw`` : dict, optional
            Mapping ``{spine_name: bool}`` to toggle axis spines.
        - ``legend_kw`` : dict or bool, optional
            Legend configuration (``True`` uses defaults; dict forwards to ``ax.legend``).
        - ``legend_handles``, ``legend_labels`` : list, optional
            Explicit handles/labels passed to ``ax.legend``.
        - ``sci_axis`` : str or dict, optional
            Format axis ticks with :func:`format_axis_scientific` (e.g. ``"y"`` or
            ``{"axis": "y", "append_to_label": True}``).
        - ``post_fn`` : callable, optional
            Final callback ``post_fn(fig, ax)`` invoked after all layers and styling.
    x, y : array-like or None, optional
        Default horizontal/vertical coordinates shared by panels unless overridden.
    nrows, ncols : int or None, optional
        Subplot grid dimensions. When omitted, chosen automatically from ``len(panels)``.
    figsize : tuple of (float, float) or None, optional
        Figure size in inches. Defaults to ``(14 * ncols, 11 * nrows)``.
    dpi : int, default 100
        Figure resolution in dots per inch.
    layout : str or None, default "compressed"
        Matplotlib figure layout engine (``"compressed"``, ``"constrained"``, ``"tight"``, or ``None``).
    gridspec_kw : dict or None, optional
        Arguments forwarded to ``fig.add_gridspec`` (e.g. ``{"height_ratios": [3, 1]}``).
    sharex, sharey : bool or str, default False
        Share x- or y-axes across Cartesian panels (when ``True``, shares with first Cartesian axis).
    project : bool, default False
        Default Cartopy projection flag for panels that do not specify ``"project"``.
    map_crs, data_crs : cartopy.crs.CRS, default ccrs.PlateCarree()
        Default display and data CRS for projected panels.
    slice_sel : dict or None, optional
        Dimension-to-index mapping applied to every xarray layer before plotting
        (e.g. ``{"time": 0, "z": 0}``).
    suptitle : str or None, optional
        Optional figure-level title passed to ``fig.suptitle``.
    suptitle_kw : dict or None, optional
        Styling kwargs for ``fig.suptitle``.
    common_kw : dict or None, optional
        Figure-level defaults for ``title_kw``, ``xlabel_kw``, ``ylabel_kw``,
        ``xticks_kw``, ``yticks_kw``, and ``gridlabel_kw``.
    map_kw : dict or None, optional
        Figure-level defaults for ``pcolormesh`` layers (``cmap``, ``cbar_kw``,
        ``cbarlabel_kw``, ``cbarticks_kw``, ``pcolor_kw``, ``discrete_cmap``, ``num_colors``).
    contour_kw, contourf_kw, plot_kw, streamplot_kw : dict or None, optional
        Figure-level defaults for the corresponding layer kinds.
    layout_pad_kw : dict or None, optional
        Optional padding dictionary passed to ``fig.get_layout_engine().set(**layout_pad_kw)``.
    return_axes : bool, default False
        If True, return ``(fig, axes)``; otherwise return ``fig``.

    Returns
    -------
    matplotlib.figure.Figure or tuple of (Figure, list[Axes])
        The rendered figure (and axes list when ``return_axes=True``).
    """
    n_panels = len(panels)
    if n_panels == 0:
        raise ValueError("render_figure requires at least one panel specification in `panels`.")

    # Resolve subplot grid dimensions
    if nrows is None and ncols is None:
        ncols = 1 if n_panels == 1 else (2 if n_panels % 2 == 0 else min(3, n_panels))
        nrows = int(np.ceil(n_panels / ncols))
    elif nrows is None:
        nrows = int(np.ceil(n_panels / int(ncols)))
    elif ncols is None:
        ncols = int(np.ceil(n_panels / int(nrows)))
    nrows, ncols = int(nrows), int(ncols)

    if figsize is None:
        figsize = (14.0 * ncols, 11.0 * nrows)

    # Base styling defaults (can be overridden cleanly at figure, panel, or layer level)
    base_common_kw = deep_merge(
        {
            "title_kw":     {"fontsize": 30},
            "xlabel_kw":    {"xlabel": "", "fontsize": 20},
            "ylabel_kw":    {"ylabel": "", "fontsize": 20},
            "xticks_kw":    {"rotation": 0, "labelsize": 15, "top": True, "bottom": True, "left": True, "right": True, "direction": "out"},
            "yticks_kw":    {"rotation": 0, "labelsize": 15, "top": True, "bottom": True, "left": True, "right": True, "direction": "out"},
            "gridlabel_kw": {"size": 15},
        },
        common_kw,
    )
    base_map_kw = deep_merge(
        {
            "cmap":          "RdBu_r",
            "discrete_cmap": False,
            "num_colors":    10,
            "pcolor_kw":     {},
            "cbar_kw":       {"fraction": 0.06, "pad": 0.04, "orientation": "vertical", "extend": "both"},
            "cbarlabel_kw":  {"fontsize": 20},
            "cbarticks_kw":  {"labelsize": 15},
        },
        map_kw,
    )
    base_contour_kw    = deep_merge({"colors": "black", "linewidths": 2}, contour_kw)
    base_contourf_kw   = deep_merge({"antialiased": False}, contourf_kw)
    base_plot_kw       = deep_merge({}, plot_kw)
    base_streamplot_kw = deep_merge({"density": 2, "linewidth": 1.5, "color": "black", "arrowsize": 2}, streamplot_kw)

    eff_layout = layout
    if eff_layout == "compressed" and any(
        isinstance(p.get("grid_pos"), tuple) and any(isinstance(g, slice) for g in p["grid_pos"])
        for p in panels
    ):
        eff_layout = "constrained"
    fig_kwargs = {"figsize": figsize, "dpi": dpi}
    if eff_layout is not None:
        fig_kwargs["layout"] = eff_layout
    fig = plt.figure(**fig_kwargs)
    gs = fig.add_gridspec(nrows, ncols, **(gridspec_kw or {}))

    # Build axes (each panel independently chooses Cartopy GeoAxes or plain Cartesian Axes)
    axes = []
    first_cartesian_ax = None
    for idx, pspec in enumerate(panels):
        p_proj = bool(pspec.get("project", project))
        p_crs = pspec.get("map_crs", map_crs)
        gpos = pspec.get("grid_pos")
        slot = gs[gpos[0], gpos[1]] if gpos is not None else gs[idx // ncols, idx % ncols]

        sp_kw = {}
        if p_proj:
            sp_kw["projection"] = p_crs
        else:
            sx_with = pspec.get("sharex_with")
            sy_with = pspec.get("sharey_with")
            if sx_with is not None and 0 <= int(sx_with) < len(axes):
                sp_kw["sharex"] = axes[int(sx_with)]
            elif sharex is True and first_cartesian_ax is not None:
                sp_kw["sharex"] = first_cartesian_ax
            if sy_with is not None and 0 <= int(sy_with) < len(axes):
                sp_kw["sharey"] = axes[int(sy_with)]
            elif sharey is True and first_cartesian_ax is not None:
                sp_kw["sharey"] = first_cartesian_ax

        ax = fig.add_subplot(slot, **sp_kw)
        if not p_proj and first_cartesian_ax is None:
            first_cartesian_ax = ax
        axes.append(ax)

    # Track shared colorbar groups so one colorbar can span multiple axes cleanly
    shared_cbars = {}

    for idx, (ax, pspec) in enumerate(zip(axes, panels)):
        p_proj = bool(pspec.get("project", project))
        p_data_crs = pspec.get("data_crs", data_crs)
        p_x = pspec.get("x", x)
        p_y = pspec.get("y", y)
        ignore_dims = set(pspec.get("ignore_slice_dims") or ())
        p_slice_sel = {d: v for d, v in (slice_sel or {}).items() if d not in ignore_dims} if ignore_dims else slice_sel
        p_common = deep_merge(base_common_kw, pspec.get("common_kw"))
        p_map_kw = deep_merge(base_map_kw, pspec.get("map_kw"))
        # Allow convenient panel-level map shortcuts (e.g. panel["cbar_kw"] = {"extend": "neither"})
        for _pm_key in ("cmap", "discrete_cmap", "num_colors", "vmin", "vmax", "pcolor_kw", "cbar_kw", "cbarlabel_kw", "cbarticks_kw"):
            if _pm_key in pspec and pspec[_pm_key] is not None:
                if isinstance(pspec[_pm_key], dict) and isinstance(p_map_kw.get(_pm_key), dict):
                    p_map_kw[_pm_key] = deep_merge(p_map_kw[_pm_key], pspec[_pm_key])
                else:
                    p_map_kw[_pm_key] = copy.deepcopy(pspec[_pm_key])
        layers = pspec.get("layers") or []

        if p_proj:
            _setup_geo_axis_once(ax, gridlabel_kw=p_common.get("gridlabel_kw"), geo_kw=pspec.get("geo_kw"))

        primary_data = None
        mask_labels = []
        has_mesh_or_plot = False
        has_mask_only_layer = False
        mask_coord_pair = None

        for layer in layers:
            kind = str(layer.get("kind", "pcolormesh" if "data" in layer else "line")).lower()
            lx = layer.get("x", p_x)
            ly = layer.get("y", p_y)
            l_data_crs = layer.get("data_crs", p_data_crs)
            geo_transform_kw = {"transform": l_data_crs} if p_proj else {}

            if kind in ("pcolormesh", "pcolor", "map"):
                has_mesh_or_plot = True
                raw_data = layer["data"]
                if primary_data is None:
                    primary_data = raw_data
                sliced = _slice_with_sel(raw_data, p_slice_sel)

                l_mkw = deep_merge(p_map_kw, layer.get("map_kw"))
                for k_ov in ("cmap", "discrete_cmap", "num_colors", "vmin", "vmax", "pcolor_kw", "cbar_kw", "cbarlabel_kw", "cbarticks_kw"):
                    if k_ov in layer and layer[k_ov] is not None:
                        if isinstance(layer[k_ov], dict) and isinstance(l_mkw.get(k_ov), dict):
                            l_mkw[k_ov] = deep_merge(l_mkw[k_ov], layer[k_ov])
                        else:
                            l_mkw[k_ov] = copy.deepcopy(layer[k_ov])

                if layer.get("bounds_source") is not None:
                    bounds_src = layer["bounds_source"]
                elif layer.get("bounds_from_full", False):
                    # Keep vertical level fixed when computing full-time bounds on 4D fields
                    z_only_sel = {d: idx for d, idx in (p_slice_sel or {}).items() if d in ("z", "zt", "height")}
                    bounds_src = _slice_with_sel(raw_data, z_only_sel) if (z_only_sel and layer.get("bounds_keep_z", True)) else raw_data
                else:
                    bounds_src = sliced
                vmin, vmax = _compute_layer_bounds(
                    bounds_src,
                    vmin=l_mkw.get("vmin"),
                    vmax=l_mkw.get("vmax"),
                    qbounds=layer.get("qbounds"),
                    symmetric=bool(layer.get("symmetric", False)),
                )

                cmap_obj = l_mkw.get("cmap", "RdBu_r")
                if l_mkw.get("discrete_cmap", False):
                    cmap_obj = create_discrete_colormap(cmap=cmap_obj, num_colors=int(l_mkw.get("num_colors", 10)))

                pc_kw = deep_merge(l_mkw.get("pcolor_kw"), geo_transform_kw)
                arr_vals = sliced.values if hasattr(sliced, "values") else np.asarray(sliced)
                mesh = ax.pcolormesh(lx, ly, arr_vals, cmap=cmap_obj, vmin=vmin, vmax=vmax, **pc_kw)

                want_cbar = layer.get("cbar", True)
                cbar_group = layer.get("cbar_group")
                cbar_label_kw = copy.deepcopy(l_mkw.get("cbarlabel_kw") or {})
                if "label" not in cbar_label_kw:
                    attrs = getattr(raw_data, "attrs", {}) or {}
                    dname = str(attrs.get("long_name", getattr(raw_data, "name", "")) or "").strip()
                    dunits = str(attrs.get("units", "") or "").strip()
                    cbar_label_kw["label"] = f"{dname} [{dunits}]" if (dname and dunits) else dname

                if cbar_group is not None:
                    grp = shared_cbars.setdefault(
                        cbar_group,
                        {
                            "mappable": mesh,
                            "axes": [],
                            "cbar_kw": copy.deepcopy(l_mkw.get("cbar_kw") or {}),
                            "cbarlabel_kw": cbar_label_kw,
                            "cbarticks_kw": copy.deepcopy(l_mkw.get("cbarticks_kw") or {}),
                            "cbar_nbins": layer.get("cbar_nbins"),
                            "cbar_sci_bottom": layer.get("cbar_sci_bottom", False),
                        },
                    )
                    grp["axes"].append(ax)
                elif want_cbar:
                    cbar_opts = copy.deepcopy(l_mkw.get("cbar_kw") or {})
                    cbar_opts.pop("ax", None)
                    if cbar_opts.get("location") is not None:
                        cbar_opts.pop("orientation", None)
                    cbar = fig.colorbar(mesh, ax=ax, **cbar_opts)
                    lbl_text = cbar_label_kw.pop("label", "")
                    if lbl_text:
                        cbar.set_label(lbl_text, **cbar_label_kw)
                    cb_ticks_kw = copy.deepcopy(l_mkw.get("cbarticks_kw") or {})
                    if cb_ticks_kw:
                        cbar.ax.tick_params(**cb_ticks_kw)
                    if layer.get("cbar_nbins") is not None:
                        cbar.ax.locator_params(nbins=int(layer["cbar_nbins"]))
                    sci_opt = layer.get("cbar_sci_bottom", False)
                    if sci_opt:
                        sci_kw = sci_opt if isinstance(sci_opt, dict) else {"fontsize": cb_ticks_kw.get("labelsize", 36)}
                        format_cbar_scientific_bottom(cbar, **sci_kw)

            elif kind == "contourf":
                raw_data = layer["data"]
                sliced = _slice_with_sel(raw_data, p_slice_sel)
                is_mask = bool(layer.get("mask", False))
                l_cf_kw = deep_merge(base_contourf_kw, layer.get("contourf_kw"))
                for k_ov in ("colors", "cmap", "levels", "alpha", "hatches", "extend", "zorder", "antialiased"):
                    if k_ov in layer and layer[k_ov] is not None:
                        l_cf_kw[k_ov] = layer[k_ov]
                l_cf_kw.update(geo_transform_kw)

                if is_mask:
                    has_mask_only_layer = True
                    if mask_coord_pair is None and lx is not None and ly is not None:
                        mask_coord_pair = (lx, ly)
                    thresh = float(layer.get("threshold", 0.0))
                    arr_vals = np.asarray(sliced.values if hasattr(sliced, "values") else sliced)
                    mask_arr = arr_vals > thresh
                    color_lbl = l_cf_kw.get("colors", "red")
                    if isinstance(color_lbl, (list, tuple)) and color_lbl:
                        color_lbl = color_lbl[0]
                    lbl = layer.get("label") or getattr(raw_data, "name", "mask")
                    mask_labels.append(f"{lbl} ({color_lbl})")
                    if not np.any(mask_arr):
                        continue
                    l_cf_kw.setdefault("levels", [0.5, 1.5])
                    l_cf_kw.setdefault("colors", "red")
                    ax.contourf(lx, ly, mask_arr, **l_cf_kw)
                else:
                    has_mesh_or_plot = True
                    if primary_data is None:
                        primary_data = raw_data
                    l_mkw = deep_merge(p_map_kw, layer.get("map_kw"))
                    for k_ov in ("cmap", "discrete_cmap", "num_colors", "vmin", "vmax", "cbar_kw", "cbarlabel_kw", "cbarticks_kw"):
                        if k_ov in layer and layer[k_ov] is not None:
                            if isinstance(layer[k_ov], dict) and isinstance(l_mkw.get(k_ov), dict):
                                l_mkw[k_ov] = deep_merge(l_mkw[k_ov], layer[k_ov])
                            else:
                                l_mkw[k_ov] = copy.deepcopy(layer[k_ov])
                    arr_vals = np.asarray(sliced.values if hasattr(sliced, "values") else sliced, dtype=float)
                    if not np.any(np.isfinite(arr_vals)):
                        continue
                    auto_levels = l_cf_kw.pop("auto_levels", layer.get("auto_levels"))
                    if auto_levels is not None and "levels" not in l_cf_kw:
                        frac_lo, frac_hi, n_lev = auto_levels
                        g_max = float(np.nanmax(arr_vals))
                        if g_max <= 0.0:
                            continue
                        l_cf_kw["levels"] = np.linspace(float(frac_lo) * g_max, float(frac_hi) * g_max, int(n_lev))
                    elif "levels" not in l_cf_kw:
                        if layer.get("bounds_source") is not None:
                            b_src = layer["bounds_source"]
                        elif layer.get("bounds_from_full", False):
                            z_only_sel = {d: idx for d, idx in (p_slice_sel or {}).items() if d in ("z", "zt", "height")}
                            b_src = _slice_with_sel(raw_data, z_only_sel) if (z_only_sel and layer.get("bounds_keep_z", True)) else raw_data
                        else:
                            b_src = sliced
                        cf_vmin, cf_vmax = _compute_layer_bounds(
                            b_src,
                            vmin=l_mkw.get("vmin"),
                            vmax=l_mkw.get("vmax"),
                            qbounds=layer.get("qbounds"),
                            symmetric=bool(layer.get("symmetric", False)),
                        )
                        if cf_vmin is not None and cf_vmax is not None:
                            n_lev = int(layer.get("n_levels", 15))
                            l_cf_kw["levels"] = np.linspace(cf_vmin, cf_vmax, max(2, n_lev))
                    if "colors" not in l_cf_kw and "cmap" not in l_cf_kw:
                        cmap_obj = l_mkw.get("cmap", "RdBu_r")
                        if l_mkw.get("discrete_cmap", False):
                            cmap_obj = create_discrete_colormap(cmap=cmap_obj, num_colors=int(l_mkw.get("num_colors", 10)))
                        l_cf_kw["cmap"] = cmap_obj
                    cbar_group = layer.get("cbar_group")
                    has_cbar = bool(layer.get("cbar", False) or (cbar_group is not None))
                    if has_cbar and "extend" not in l_cf_kw and isinstance(l_mkw.get("cbar_kw"), dict) and "extend" in l_mkw["cbar_kw"]:
                        l_cf_kw["extend"] = l_mkw["cbar_kw"]["extend"]
                    cf = ax.contourf(lx, ly, arr_vals, **l_cf_kw)
                    cbar_label_kw = copy.deepcopy(l_mkw.get("cbarlabel_kw") or {})
                    if "label" not in cbar_label_kw:
                        attrs = getattr(raw_data, "attrs", {}) or {}
                        dname = str(attrs.get("long_name", getattr(raw_data, "name", "")) or "").strip()
                        dunits = str(attrs.get("units", "") or "").strip()
                        cbar_label_kw["label"] = f"{dname} [{dunits}]" if (dname and dunits) else dname
                    if cbar_group is not None:
                        grp = shared_cbars.setdefault(
                            cbar_group,
                            {
                                "mappable": cf,
                                "axes": [],
                                "cbar_kw": copy.deepcopy(l_mkw.get("cbar_kw") or {}),
                                "cbarlabel_kw": cbar_label_kw,
                                "cbarticks_kw": copy.deepcopy(l_mkw.get("cbarticks_kw") or {}),
                                "cbar_nbins": layer.get("cbar_nbins"),
                                "cbar_sci_bottom": layer.get("cbar_sci_bottom", False),
                            },
                        )
                        grp["axes"].append(ax)
                    elif layer.get("cbar", False):
                        cbar_opts = copy.deepcopy(l_mkw.get("cbar_kw") or {})
                        cbar_opts.pop("ax", None)
                        if cbar_opts.get("location") is not None:
                            cbar_opts.pop("orientation", None)
                        cbar = fig.colorbar(cf, ax=ax, **cbar_opts)
                        lbl_text = cbar_label_kw.pop("label", "")
                        if lbl_text:
                            cbar.set_label(lbl_text, **cbar_label_kw)
                        cb_ticks_kw = copy.deepcopy(l_mkw.get("cbarticks_kw") or {})
                        if cb_ticks_kw:
                            cbar.ax.tick_params(**cb_ticks_kw)
                        if layer.get("cbar_nbins") is not None:
                            cbar.ax.locator_params(nbins=int(layer["cbar_nbins"]))
                        sci_opt = layer.get("cbar_sci_bottom", False)
                        if sci_opt:
                            sci_kw = sci_opt if isinstance(sci_opt, dict) else {"fontsize": cb_ticks_kw.get("labelsize", 36)}
                            format_cbar_scientific_bottom(cbar, **sci_kw)

            elif kind == "contour":
                raw_data = layer["data"]
                sliced = _slice_with_sel(raw_data, p_slice_sel)
                is_mask = bool(layer.get("mask", False))
                l_c_kw = deep_merge(base_contour_kw, layer.get("contour_kw"))
                for k_ov in ("colors", "cmap", "levels", "linewidths", "linestyles", "alpha", "zorder"):
                    if k_ov in layer and layer[k_ov] is not None:
                        l_c_kw[k_ov] = layer[k_ov]
                l_c_kw.update(geo_transform_kw)
                arr_vals = np.asarray(sliced.values if hasattr(sliced, "values") else sliced)
                if is_mask:
                    has_mask_only_layer = True
                    if mask_coord_pair is None and lx is not None and ly is not None:
                        mask_coord_pair = (lx, ly)
                    thresh = float(layer.get("threshold", 0.0))
                    arr_vals = arr_vals > thresh
                    color_lbl = l_c_kw.get("colors", "black")
                    lbl = layer.get("label") or getattr(raw_data, "name", "contour")
                    mask_labels.append(f"{lbl} ({color_lbl})")
                    if not np.any(arr_vals):
                        continue
                    l_c_kw.setdefault("levels", [0.5])
                else:
                    if not np.any(np.isfinite(arr_vals)):
                        continue
                ax.contour(lx, ly, arr_vals, **l_c_kw)

            elif kind == "streamplot":
                has_mesh_or_plot = True
                u_arr = _slice_with_sel(layer["u"], p_slice_sel)
                v_arr = _slice_with_sel(layer.get("v", layer.get("w")), p_slice_sel)
                u_vals = np.asarray(u_arr.values if hasattr(u_arr, "values") else u_arr, dtype=float)
                v_vals = np.asarray(v_arr.values if hasattr(v_arr, "values") else v_arr, dtype=float)
                sp_kw = deep_merge(base_streamplot_kw, layer.get("streamplot_kw"))
                ax.streamplot(lx, ly, u_vals, v_vals, **sp_kw)

            elif kind == "quiver":
                has_mesh_or_plot = True
                u_arr = _slice_with_sel(layer["u"], p_slice_sel)
                v_arr = _slice_with_sel(layer.get("v", layer.get("w")), p_slice_sel)
                q_kw = deep_merge(layer.get("quiver_kw"), geo_transform_kw)
                ax.quiver(lx, ly, u_arr, v_arr, **q_kw)

            elif kind in ("line", "plot"):
                has_mesh_or_plot = True
                px = _slice_with_sel(layer["x"], p_slice_sel)
                py = _slice_with_sel(layer["y"], p_slice_sel)
                l_p_kw = deep_merge(base_plot_kw, layer.get("plot_kw"))
                for k_ov in ("color", "c", "linewidth", "lw", "linestyle", "ls", "marker", "markersize", "markeredgewidth", "markeredgecolor", "markerfacecolor", "alpha", "label", "zorder"):
                    if k_ov in layer and layer[k_ov] is not None:
                        l_p_kw[k_ov] = layer[k_ov]
                l_p_kw.update(geo_transform_kw)
                ax.plot(px, py, **l_p_kw)

            elif kind == "fill_between":
                has_mesh_or_plot = True
                fx = _slice_with_sel(layer["x"], p_slice_sel)
                fy1 = _slice_with_sel(layer["y1"], p_slice_sel)
                fy2 = _slice_with_sel(layer["y2"], p_slice_sel)
                fb_kw = copy.deepcopy(layer.get("kw") or {})
                for k_ov in ("color", "facecolor", "edgecolor", "alpha", "label", "zorder"):
                    if k_ov in layer and layer[k_ov] is not None:
                        fb_kw[k_ov] = layer[k_ov]
                ax.fill_between(fx, fy1, fy2, **fb_kw)

            elif kind == "fill_betweenx":
                has_mesh_or_plot = True
                fy = _slice_with_sel(layer["y"], p_slice_sel)
                fx1 = _slice_with_sel(layer["x1"], p_slice_sel)
                fx2 = _slice_with_sel(layer["x2"], p_slice_sel)
                fb_kw = copy.deepcopy(layer.get("kw") or {})
                for k_ov in ("color", "facecolor", "edgecolor", "alpha", "label", "zorder"):
                    if k_ov in layer and layer[k_ov] is not None:
                        fb_kw[k_ov] = layer[k_ov]
                ax.fill_betweenx(fy, fx1, fx2, **fb_kw)

            elif kind == "scatter":
                has_mesh_or_plot = True
                sx = _slice_with_sel(layer["x"], p_slice_sel)
                sy = _slice_with_sel(layer["y"], p_slice_sel)
                sc_kw = deep_merge(layer.get("scatter_kw"), geo_transform_kw)
                for k_ov in ("c", "color", "s", "marker", "linewidth", "linewidths", "edgecolor", "edgecolors", "alpha", "label", "zorder"):
                    if k_ov in layer and layer[k_ov] is not None:
                        sc_kw[k_ov] = layer[k_ov]
                ax.scatter(sx, sy, **sc_kw)

            elif kind == "bar":
                has_mesh_or_plot = True
                bx = _slice_with_sel(layer["x"], p_slice_sel)
                bh = _slice_with_sel(layer.get("height", layer.get("y")), p_slice_sel)
                b_kw = copy.deepcopy(layer.get("bar_kw") or {})
                for k_ov in ("width", "color", "alpha", "edgecolor", "align", "label", "zorder"):
                    if k_ov in layer and layer[k_ov] is not None:
                        b_kw[k_ov] = layer[k_ov]
                ax.bar(bx, bh, **b_kw)

            elif kind == "axvline":
                pos = layer.get("pos", layer.get("x"))
                av_kw = copy.deepcopy(layer.get("kw") or {})
                for k_ov in ("color", "linestyle", "linewidth", "alpha", "label", "zorder"):
                    if k_ov in layer and layer[k_ov] is not None:
                        av_kw[k_ov] = layer[k_ov]
                ax.axvline(pos, **av_kw)

            elif kind == "axhline":
                pos = layer.get("pos", layer.get("y"))
                ah_kw = copy.deepcopy(layer.get("kw") or {})
                for k_ov in ("color", "linestyle", "linewidth", "alpha", "label", "zorder"):
                    if k_ov in layer and layer[k_ov] is not None:
                        ah_kw[k_ov] = layer[k_ov]
                ax.axhline(pos, **ah_kw)

            elif kind in ("rect", "patch"):
                if "patch" in layer and layer["patch"] is not None:
                    ax.add_patch(layer["patch"])
                else:
                    p_kw = deep_merge(geo_transform_kw, layer.get("patch_kw"))
                    ax.add_patch(Rectangle(layer["xy"], layer["width"], layer["height"], **p_kw))

            elif kind == "text":
                tx = layer["x"]
                ty = layer["y"]
                ts = layer.get("s", layer.get("text", ""))
                t_opts = deep_merge(geo_transform_kw, layer.get("text_kw"))
                for k_ov in ("fontsize", "fontweight", "color", "ha", "va", "bbox", "zorder", "alpha", "rotation"):
                    if k_ov in layer and layer[k_ov] is not None:
                        t_opts[k_ov] = layer[k_ov]
                ax.text(tx, ty, str(ts), **t_opts)

            elif kind == "custom":
                fn = layer.get("fn")
                if callable(fn):
                    fn(fig, ax, p_slice_sel)
            else:
                raise ValueError(f"Unsupported layer kind in render_figure: {kind!r}")

        # Keep mask-only panels locked to their full domain even if every mask slice is empty
        if has_mask_only_layer and not has_mesh_or_plot and mask_coord_pair is not None:
            mx, my = mask_coord_pair
            xmin, xmax = float(np.nanmin(mx)), float(np.nanmax(mx))
            ymin, ymax = float(np.nanmin(my)), float(np.nanmax(my))
            if p_proj:
                ax.set_extent([xmin, xmax, ymin, ymax], crs=p_data_crs)
            else:
                if pspec.get("xlim") is None:
                    ax.set_xlim(xmin, xmax)
                if pspec.get("ylim") is None:
                    ax.set_ylim(ymin, ymax)

        # Panel-level Cartesian axis formatting
        if p_proj:
            if pspec.get("extent") is not None:
                ax.set_extent(pspec["extent"], crs=p_data_crs)
        else:
            if pspec.get("xlim") is not None and pspec["xlim"] != (None, None):
                ax.set_xlim(pspec["xlim"])
            if pspec.get("ylim") is not None and pspec["ylim"] != (None, None):
                ax.set_ylim(pspec["ylim"])
            if pspec.get("invert_yaxis", False):
                ax.invert_yaxis()
            ax.set_aspect(pspec.get("aspect", "auto"))

            xl_kw = copy.deepcopy(p_common.get("xlabel_kw") or {})
            yl_kw = copy.deepcopy(p_common.get("ylabel_kw") or {})
            if xl_kw.get("xlabel"):
                ax.set_xlabel(**xl_kw)
            if yl_kw.get("ylabel"):
                ax.set_ylabel(**yl_kw)

            xt_kw = copy.deepcopy(p_common.get("xticks_kw") or {})
            yt_kw = copy.deepcopy(p_common.get("yticks_kw") or {})
            if xt_kw:
                ax.tick_params(axis="x", **xt_kw)
            if yt_kw:
                ax.tick_params(axis="y", **yt_kw)
            if pspec.get("xticks") is not None:
                ax.set_xticks(pspec["xticks"])
            if pspec.get("yticks") is not None:
                ax.set_yticks(pspec["yticks"])
            if pspec.get("nbins") is not None:
                nb_val = pspec["nbins"]
                if isinstance(nb_val, (tuple, list)):
                    if nb_val[0] is not None:
                        ax.locator_params(axis="x", nbins=int(nb_val[0]))
                    if nb_val[1] is not None:
                        ax.locator_params(axis="y", nbins=int(nb_val[1]))
                else:
                    ax.locator_params(axis="both", nbins=int(nb_val))

            if pspec.get("grid_kw") is not None:
                g_opts = copy.deepcopy(pspec["grid_kw"])
                g_opts.pop("show", None)
                ax.grid(**g_opts)

            for spine_name, visible in (pspec.get("spine_kw") or {}).items():
                if spine_name in ax.spines:
                    ax.spines[spine_name].set_visible(bool(visible))

            sci_axis = pspec.get("sci_axis")
            if sci_axis:
                if isinstance(sci_axis, dict):
                    format_axis_scientific(ax, **sci_axis)
                else:
                    format_axis_scientific(ax, axis=str(sci_axis), fontsize=yt_kw.get("labelsize", 20))

        # Title handling ("auto" or explicit string)
        t_kw = copy.deepcopy(p_common.get("title_kw") or {})
        title_spec = pspec.get("title", t_kw.pop("label", None))
        if title_spec == "auto":
            title_text = _format_auto_panel_title(
                primary_data=primary_data,
                mask_labels=mask_labels,
                subtitles=pspec.get("subtitles") or [],
                slice_sel=p_slice_sel,
                z_coord=pspec.get("z_coord"),
                show_slice_info=bool(pspec.get("show_slice_info", False)),
            )
            if title_text:
                ax.set_title(title_text, **t_kw)
        elif title_spec is not None and str(title_spec) != "":
            ax.set_title(str(title_spec), **t_kw)

        # Legend handling
        leg_spec = pspec.get("legend_kw")
        leg_handles = pspec.get("legend_handles")
        leg_labels = pspec.get("legend_labels")
        if leg_handles is not None:
            l_kw = leg_spec if isinstance(leg_spec, dict) else {}
            ax.legend(handles=leg_handles, labels=leg_labels, **l_kw)
        elif leg_spec:
            l_kw = leg_spec if isinstance(leg_spec, dict) else {}
            handles, labels = ax.get_legend_handles_labels()
            if handles or "labels" in l_kw:
                ax.legend(**l_kw)

        # Optional per-panel post-processing hook
        post_fn = pspec.get("post_fn")
        if callable(post_fn):
            post_fn(fig, ax)

    # Finalize shared colorbars spanning multiple panels
    for grp in shared_cbars.values():
        cbar_opts = copy.deepcopy(grp["cbar_kw"])
        cbar_opts.pop("ax", None)
        if cbar_opts.get("location") is not None:
            cbar_opts.pop("orientation", None)
        cbar = fig.colorbar(grp["mappable"], ax=grp["axes"], **cbar_opts)
        cbar_label_kw = copy.deepcopy(grp["cbarlabel_kw"])
        lbl_text = cbar_label_kw.pop("label", "")
        if lbl_text:
            cbar.set_label(lbl_text, **cbar_label_kw)
        if grp["cbarticks_kw"]:
            cbar.ax.tick_params(**grp["cbarticks_kw"])
        if grp["cbar_nbins"] is not None:
            cbar.ax.locator_params(nbins=int(grp["cbar_nbins"]))
        if grp["cbar_sci_bottom"]:
            sci_opt = grp["cbar_sci_bottom"]
            sci_kw = sci_opt if isinstance(sci_opt, dict) else {"fontsize": grp["cbarticks_kw"].get("labelsize", 36)}
            format_cbar_scientific_bottom(cbar, **sci_kw)

    resolved_suptitle = _resolve_suptitle(suptitle, panels=panels, slice_sel=slice_sel)
    if resolved_suptitle:
        eff_suptitle_kw = dict(suptitle_kw or {})
        if "fontsize" not in eff_suptitle_kw:
            base_title_fs = int((base_common_kw.get("title_kw") or {}).get("fontsize", 30))
            eff_suptitle_kw["fontsize"] = max(base_title_fs + 4, 24)
        fig.suptitle(resolved_suptitle, **eff_suptitle_kw)

    if layout_pad_kw and fig.get_layout_engine() is not None:
        try:
            fig.get_layout_engine().set(**layout_pad_kw)
        except Exception:
            pass

    return (fig, axes) if return_axes else fig


def animate_figure(
    panels: list[dict],
    sweep_dim: str = "time",
    sweep_indices=None,
    sweep_coord=None,
    base_slice_sel: dict | None = None,
    fps: int = 5,
    dpi: int = 100,
    filepath: Path | str = "",
    filename: str = "animation",
    output_fmt: str = "mp4",
    render_kw: dict | None = None,
    keep_frames: bool = True,
    verbose: bool = True,
) -> list[Path]:
    """
    Animate any :func:`render_figure` specification along an arbitrary dimension.

    Unlike :func:`animate`, which assumes a time-only callback taking ``it=``,
    ``animate_figure`` sweeps any coordinate dimension (e.g. ``sweep_dim="time"``
    for time animations or ``sweep_dim="z"`` for altitude sweeps) by updating
    ``slice_sel={**base_slice_sel, sweep_dim: idx}`` on each frame and streaming
    PNG frames directly into ``.mp4`` and/or ``.gif`` output files.

    Parameters
    ----------
    panels : list of dict
        Panel specifications passed to :func:`render_figure`.
    sweep_dim : str, default "time"
        Dimension name to iterate over (e.g. ``"time"``, ``"z"``, ``"zt"``).
    sweep_indices : sequence of int or None, optional
        Explicit integer indices along ``sweep_dim``. If None, inferred from
        ``sweep_coord`` length.
    sweep_coord : array-like or None, optional
        Coordinate array used to infer ``range(len(sweep_coord))`` when
        ``sweep_indices`` is None.
    base_slice_sel : dict or None, optional
        Fixed dimension indices held constant across all frames (e.g. ``{"z": 0}``
        for a time animation, or ``{"time": 0}`` for an altitude sweep).
    fps : int, default 5
        Output animation frames per second.
    dpi : int, default 100
        Rendered frame DPI.
    filepath : Path or str, default ""
        Parent directory in which frame images and animation files are written.
    filename : str, default "animation"
        Base output filename stem (without extension).
    output_fmt : {"mp4", "gif", "both"}, default "mp4"
        Target animation format(s).
    render_kw : dict or None, optional
        Additional keyword arguments forwarded to :func:`render_figure`
        (e.g. ``x``, ``y``, ``nrows``, ``ncols``, ``figsize``, ``project``,
        ``common_kw``, ``map_kw``, ``layout_pad_kw``).
    keep_frames : bool, default True
        Keep individual rendered PNG frames inside ``<filepath>/<filename>/``.
    verbose : bool, default True
        Print progress and saved output paths.

    Returns
    -------
    list of Path
        List of written animation file paths.
    """
    import imageio.v2 as imageio_v2

    util.check_positive(fps, "fps")
    if sweep_indices is None:
        if sweep_coord is None:
            raise ValueError("Provide either `sweep_indices` or `sweep_coord` to animate_figure.")
        indices = list(range(len(sweep_coord)))
    else:
        indices = list(sweep_indices)
    if not indices:
        if verbose:
            print("animate_figure: empty sweep_indices, nothing to render.")
        return []

    fname_path = Path(filename)
    frames_dir = (Path(filepath) / fname_path).with_suffix("")
    frames_dir.mkdir(parents=True, exist_ok=True)

    r_kw = dict(render_kw or {})
    r_kw.setdefault("dpi", dpi)

    # Pre-resolve fixed (vmin, vmax) once across the swept subset for layers using qbounds/symmetric
    # (avoids per-frame colorbar flickering and avoids recomputing quantiles on every frame)
    anim_panels = []
    for pspec in panels:
        p_copy = dict(pspec)
        p_layers = []
        for layer in (pspec.get("layers") or ()):
            l_copy = dict(layer)
            kind = str(l_copy.get("kind", "pcolormesh" if "data" in l_copy else "line")).lower()
            is_bounded_2d = (kind in ("pcolormesh", "pcolor", "map")) or (kind == "contourf" and not l_copy.get("mask", False))
            if (
                is_bounded_2d
                and not l_copy.get("dynamic_bounds", False)
                and (l_copy.get("qbounds") is not None or l_copy.get("symmetric", False))
            ):
                cur_vmin = l_copy.get("vmin", (l_copy.get("map_kw") or {}).get("vmin"))
                cur_vmax = l_copy.get("vmax", (l_copy.get("map_kw") or {}).get("vmax"))
                if cur_vmin is None or cur_vmax is None:
                    p_ign = set(pspec.get("ignore_slice_dims") or ())
                    eff_base = {d: v for d, v in (base_slice_sel or {}).items() if d not in p_ign} if p_ign else base_slice_sel
                    b_src = l_copy.get("bounds_source")
                    if b_src is None:
                        b_src = _slice_with_sel(l_copy["data"], eff_base)
                        if hasattr(b_src, "dims") and sweep_dim in b_src.dims:
                            b_src = b_src.isel({sweep_dim: indices})
                    c_vmin, c_vmax = _compute_layer_bounds(
                        b_src,
                        vmin=cur_vmin,
                        vmax=cur_vmax,
                        qbounds=l_copy.get("qbounds"),
                        symmetric=bool(l_copy.get("symmetric", False)),
                    )
                    if c_vmin is not None:
                        l_copy["vmin"] = c_vmin
                    if c_vmax is not None:
                        l_copy["vmax"] = c_vmax
            p_layers.append(l_copy)
        p_copy["layers"] = p_layers
        anim_panels.append(p_copy)

    raw_suptitle = r_kw.get("suptitle")
    frame_paths = []

    for k, idx in enumerate(indices):
        if verbose:
            print(f"Frame {k + 1}/{len(indices)} ({sweep_dim}={idx})", end="\r", flush=True)
        cur_sel = {**(base_slice_sel or {}), sweep_dim: int(idx)}
        frame_r_kw = dict(r_kw)
        if raw_suptitle in ("time", "auto"):
            frame_r_kw["suptitle"] = _resolve_suptitle(
                raw_suptitle,
                panels=anim_panels,
                slice_sel=cur_sel,
                sweep_dim=sweep_dim,
                sweep_coord=sweep_coord,
            )
        fig = render_figure(panels=anim_panels, slice_sel=cur_sel, **frame_r_kw)
        if fig is None:
            continue
        img_path = frames_dir / f"frame_{k:04d}.png"
        fig.savefig(img_path, dpi=dpi)
        plt.close(fig)
        frame_paths.append(img_path)

    if verbose:
        print()

    if not frame_paths:
        if verbose:
            print("animate_figure: no frames produced, aborting save.")
        return []

    fmt = str(output_fmt).lower()
    exts = (".gif",) if fmt == "gif" else ((".mp4",) if fmt == "mp4" else (".gif", ".mp4"))
    saved_files = []
    for ext in exts:
        out_file = check_filename(filepath=frames_dir / fname_path.stem, extension=ext)
        writer_kw = {"macro_block_size": 1} if ext == ".mp4" else {}
        with imageio_v2.get_writer(out_file, fps=fps, **writer_kw) as writer:
            for p in frame_paths:
                writer.append_data(imageio_v2.imread(p)[:, :, :3])
        saved_files.append(out_file)
        if verbose:
            print(f"Saved: {out_file}")

    if not keep_frames:
        for p in frame_paths:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    return saved_files
