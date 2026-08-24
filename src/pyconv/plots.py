#%%
import os
import re
import pandas as pd
import xarray as xr
import numpy as np
import imageio.v3 as imageio
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
from collections import defaultdict
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import ipywidgets as widgets
from IPython.display import display
from pathlib import Path
import traceback
        
#-----------------------------------------------------------------------------
# Helper functions
#-----------------------------------------------------------------------------
def _create_discrete_colormap(cmap: str = "RdBu_r", num_colors: int = 10):
    """
    Create a discrete colormap from a continuous colormap.
    
    Parameters
    ----------
    cmap : str, optional
        The name of the continuous colormap to use. Default is "coolwarm".
    
    num_colors : int, optional
        The number of discrete colors to generate. Default is 10.
    
    Returns
    -------
    discrete_cmap : matplotlib.colors.ListedColormap
        The discrete colormap created from the specified continuous colormap.
    """
    base = plt.colormaps[cmap]
    colors = base(np.linspace(0, 1, num_colors))
    return LinearSegmentedColormap.from_list(f"{cmap}_discrete", colors, N=num_colors)

def _make_xarray_plottable(coords: list,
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
    try:
        # Force xr.DataArray format
        if isinstance(xarray, xr.Dataset):
            dataarray = xarray.to_dataarray()
        else:
            dataarray = xarray
        
        # List missing coords
        ALL_COORDS = coords
        dataarray_coords = list(dataarray.coords)
        missing_coords = list(set(ALL_COORDS) - set(dataarray_coords))
        
        # Add missing coords
        for missing_coord in missing_coords:
            dataarray = dataarray.assign_coords({missing_coord: 0}).expand_dims({missing_coord: 1})
        
        # Transpose coords in the right order
        return dataarray.transpose(coords[0], coords[1], coords[2], coords[3])
    except Exception:
        print(f"_make_xarray_plottable failed\n{traceback.format_exc()}")
        return None

def _check_filename(filepath: Path | str, extension: str) -> Path:
    """
    Check if the given filepath already exists. If it does, append a number 
    to the filename to avoid overwriting.
    
    Parameters
    ----------
    filepath : Path or str
        The path of the file.
        If extension is contained in filepath, it is replaced by 'extension' parameter.
    
    extension : str
        The file extension to use, e.g., ".gif", ".png".
    
    Returns
    -------
    corrected_filepath : Path
        The corrected filepath with the extension, ensuring it doesn't overwrite an existing file.
    """
    if isinstance(filepath, str):
        filepath = Path(filepath)
    
    filepath = filepath.with_suffix(extension)
    new_filename = filepath
    counter = 1
    while new_filename.exists():    # Change filename if already exists
        new_filename = filepath.with_stem(f"{filepath.stem}_{counter}").with_suffix(extension)
        counter += 1
    return new_filename

def _build_title(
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
    contours = contours or []
    subtitles = subtitles or []

    name = (data.name or "").strip()
    title = f"\n{name}\n" if name else ""

    if (dim_z is not None) and (dim_z in data.dims):
        altitudes = data[dim_z].values
        title += f"z = {altitudes[iz]:.2f} m — "

    if (dim_time is not None) and (dim_time in data.dims):
        times = data[dim_time].values
        tval = times[it]
        if np.issubdtype(tval.dtype, np.datetime64):
            title += f"time = {np.datetime64(tval).astype('datetime64[m]')}"
        elif np.issubdtype(times.dtype, np.number):
            day = int(np.floor(tval))
            hour = (tval - day) * 24
            title += f"day {day} — t = {hour:.2f} h"
        elif hasattr(tval, "strftime"):
            title += f"{tval.strftime('%Y-%m-%d %H:%M')}"
        else:
            title += f"time index = {it}"

    parts = []
    for contour in contours:
        if contour is not None:
            n = len(np.unique(contour.isel({dim_time: it}))) - 1
            parts.append(f"{contour.name} : {n}")
    for sub in subtitles:
        if sub is not None:
            if isinstance(sub, str):
                parts.append(sub)
            else:
                parts.append(f"{sub.name} : {sub.isel({dim_time: it}).item()}")
                

    if parts:
        title += "\n" + " — ".join(parts)

    title += "\n"
    return title

def _safe_slice(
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
    out = arr
    if dim_z is not None and dim_z in out.dims:
        out = out.isel({dim_z: iz})
    if dim_time is not None and dim_time in out.dims:
        out = out.isel({dim_time: it})
    return out
#-----------------------------------------------------------------------------
# General plot functions
#-----------------------------------------------------------------------------
def _plot(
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

def _map(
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
        cmap = _create_discrete_colormap(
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

def _contour(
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

def _contourf(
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

def _pdf_cdf(
    data: xr.DataArray,
    fig: Figure | None = None,
    ax: Axes | None = None,
    vline: float | None = None,
    label: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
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
            "color": "r", "label": "", **(vline_kw or {})
        }
        # =========================
        #      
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

        ax.set_xlabel(**xlabel_kw)
        ax.set_ylabel(**ylabel_kw)
        ax.set_title(**title_kw)
        ax.set_aspect(aspect)
        ax.tick_params("x", **xticks_kw)
        ax.tick_params("y", **yticks_kw)
        ax.grid(**grid_kw)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        
        return fig, ax
    except Exception:
        print(f"pdf failed\n{traceback.format_exc()}")
        return None

def _map_transect(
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
        
        sc1 = ax1.pcolormesh(x, y, map[{dim_z: zmap}], **pcolor_defaults1)
        cbar1 = fig.colorbar(sc1, ax=ax1, **cbar_kw)
        cbar1.set_label(**cbarlabel_kw)
        ax1.set_title(title1, **title_kw)
        ax1.set_xlabel(xlabel1, **xlabel_kw)
        ax1.set_ylabel(ylabel1, **ylabel_kw)
        ax1.set_aspect(aspect)

        if contour is not None:
            ax1.contour(x, y, contour, **contour_kw)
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
        if axis == "y":
            ax1.plot([x[xmin], x[xmin]], [y[ymin], y[ymax]], c="green", linewidth=5, linestyle="-")
        else:
            ax1.plot([x[xmin], x[xmax]], [y[ymin], y[ymin]], c="green", linewidth=5, linestyle="-")
        # =========================
        #     MAP (z, transect)
        # =========================
        tz = z.isel({dim_z: slice(zmin, zmax)})
        if axis == "y":
            tmap = map.isel({
                dim_z: slice(zmin, zmax), 
                dim_y: slice(ymin, ymax),
                dim_x: xmin
            })
            tx = y.isel({dim_y: slice(ymin, ymax)})
        else:
            tmap = map.isel({
                dim_z: slice(zmin, zmax), 
                dim_y: ymin,
                dim_x: slice(xmin, xmax),
            })
            tx = x.isel({dim_x: slice(xmin, xmax)})

        pcolor_defaults2 = dict(
            cmap=cmap,
            vmin=vmin2,
            vmax=vmax2,
            shading="auto"
        )
        if project:
            pcolor_defaults2["transform"] = data_crs
        pcolor_defaults2.update(pcolor_kw)

        sc2 = ax2.pcolormesh( tx, tz, tmap, **pcolor_defaults2)
        cbar2 = fig.colorbar(sc2, ax=ax2, **cbar_kw)
        cbar1.set_label(**cbarlabel_kw)
        ax2.set_xlabel(xlabel2, **xlabel_kw)
        ax2.set_ylabel(ylabel2, **ylabel_kw)
        ax2.set_title(title2, **title_kw)
        
        if contour is not None:
            if axis == "y":
                tcontour = contour.isel({dim_x: xmin, dim_y: slice(ymin,ymax)})
            else:
                tcontour = contour.isel({dim_x: slice(xmin,xmax), dim_y: ymin})
            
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
        print(f"_map_transect failed\n{traceback.format_exc()}")
        return None

#-----------------------------------------------------------------------------
# Interactive complete plot functions (map + contour, optional)
#-----------------------------------------------------------------------------
def _show_map(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        dataset: xr.Dataset,
        variable: str,
        xdata: xr.DataArray,
        ydata: xr.DataArray,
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
    ):
    try:
        contour1_kw = {"colors": "blue", "linewidths": 2, **(contour1_kw or {})}
        contour2_kw = {"colors": "green", "linewidths": 2, **(contour2_kw or {})}
        mask_kw = {"colors": "black", "linewidths": 2, **(mask_kw or {})}
        data = dataset[variable]
        
        if len(data.dims) < 3:
            data = _make_xarray_plottable(
                coords=[dim_time, dim_z, dim_y, dim_x],
                xarray=data
            )
        title = f"\n{data.name.strip()}\n"
        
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
            data_at_time_altitude = data_at_altitude.isel({dim_time: time_index})
            t_val = times[time_index]
            # Case 1: datetime64
            if np.issubdtype(times.dtype, np.datetime64):
                t_datetime = np.datetime64(t_val).astype('datetime64[m]')
                title += f"{str(t_datetime)}\n"
            # Case 2: float or int (e.g., days since t=0)
            elif np.issubdtype(times.dtype, np.number):
                day = int(np.floor(t_val))
                hour = (t_val - day) * 24
                title += f"day {day} — t = {hour:.2f} h\n"
            # Case 3: cftime object (e.g., Datetime360Day, DatetimeNoLeap, etc.)
            elif hasattr(t_val, 'strftime'):
                title += f"{t_val.strftime('%Y-%m-%d %H:%M')}\n"
            # Case 4: fallback
            else:
                title += f"time index = {time_index}\n"
        else:
            data_at_time_altitude = data_at_altitude

        # Colorbar scale (from entire simulation min to max or only current snapshot)
        if fix_cbar==True:
            vmin, vmax = vmin, vmax
        else:
            vmin, vmax = None, None
        
        # Add contour name to title is selected
        if contour1_show:
            contour1 = dataset[contour1_name]
            if dim_time in contour1.dims:
                contour1 = contour1.isel({dim_time: time_index})
            number_of_objects1 = len(np.unique(contour1)) - 1    # 0 = background
            title = title + f"{contour1_name} : {number_of_objects1} — "
        
        if contour2_show:
            contour2 = dataset[contour2_name]
            if dim_time in contour2.dims:
                contour2 = contour2.isel({dim_time: time_index})
            number_of_objects2 = len(np.unique(contour2)) - 1
            title = title + f"{contour2_name} : {number_of_objects2}"

        title_kw["label"] = title
        
        # Plot
        fig, ax, cbar = _map(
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
        
        cbar.set_label(units)
        
        # Add contours
        if contour1_show:
            if contour1_label:
                contour1 = contour1
            else:
                contour1 = contour1 > 0
            ax.contour(xdata, ydata, contour1, **contour1_kw)
        
        if contour2_show:
            if contour2_label:
                contour2 = contour2
            else:
                contour2 = contour2 > 0
            ax.contour(xdata, ydata, contour2, **contour2_kw)
        
        if mask_show:
            mask = data_at_time_altitude >= mask_threshold
            ax.contour(xdata, ydata, mask, **mask_kw)
        
        if output:
            return fig, ax, cbar
        else:
            return None
    except Exception:
        print(f"_show_map failed\n{traceback.format_exc()}")
        return None

def _show_map_save(
        dim_x: str, 
        dim_y: str, 
        dim_z: str,
        dim_time: str, 
        dataset: xr.Dataset,
        variable: str,
        xdata: xr.DataArray,
        ydata: xr.DataArray,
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
    ) -> None:
    try:
        filename = path + dataset[variable].name.strip()
        if contour1_show:
            filename = filename + f"_{contour1_name}"
        if contour2_show:
            filename = filename + f"_{contour2_name}"
        filename = Path(filename)

        fig, ax, cbar = _show_map(
            dim_x = dim_x, 
            dim_y = dim_y, 
            dim_z = dim_z, 
            dim_time = dim_time, 
            dataset = dataset, 
            variable = variable,
            xdata = xdata,
            ydata = ydata,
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
        )
        # Save image in /plot folder
        if check_if_exist:
            filename = _check_filename(filepath=filename, extension=".png")
        else:
            filename = filename.with_suffix(".png")
            
        plt.savefig(filename, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"Image saved as {filename}")
        
        return None
    except Exception:
        print(f"_show_map_save failed\n{traceback.format_exc()}")
        return None

def _show_map_interactive_Jupyter(
        dim_x: str, 
        dim_y: str, 
        dim_z: str, 
        dim_time: str,
        dataset: xr.Dataset,
        xdata: xr.DataArray, 
        ydata: xr.DataArray,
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
    ) -> None:
    try:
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
            value=False, description='xlim',
            layout=widgets.Layout(width='90px', margin='0 1px 0 0')
        )
        xmin = xdata.min().item()
        xmax = xdata.max().item()
        xlim1_slider = widgets.BoundedFloatText(
                min = xmin,
                max = xmax,
                step = 0.1,
                value = xmin,
                description = "xmin",
                style={'description_width': '35px'},
                layout = widgets.Layout(width='90px', margin='0 1px 0 0')
            )
        xlim2_slider = widgets.BoundedFloatText(
                min = xmin,
                max = xmax,
                step = 0.1,
                value = xmax,
                description = "xmax",
                style={'description_width': '35px'},
                layout = widgets.Layout(width='90px', margin='0 1px 0 0')
            )
        # ylim slider
        ylim_toggle = widgets.ToggleButton(
            value=False, description='ylim',
            layout=widgets.Layout(width='90px', margin='0 1px 0 0')
        )
        ymin = ydata.min().item()
        ymax = ydata.max().item()
        ylim1_slider = widgets.BoundedFloatText(
                min = ymin,
                max = ymax,
                step = 0.1,
                value = ymin,
                description = "ymin",
                style={'description_width': '35px'},
                layout = widgets.Layout(width='90px', margin='0 1px 0 0')
            )
        ylim2_slider = widgets.BoundedFloatText(
                min = ymin,
                max = ymax,
                step = 0.1,
                value = ymax,
                description = "ymax",
                style={'description_width': '35px'},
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
        
        # Organize widgets side by side using HBox
        vbox1 = widgets.VBox([variable_dropdown, altitude_slider, time_slider])
        vbox2 = widgets.VBox([contour_checkbox1, label_checkbox1, contour_dropdown1])
        vbox3 = widgets.VBox([contour_checkbox2, label_checkbox2, contour_dropdown2])
        vbox4 = widgets.VBox([discrete_cmap_checkbox, cmap_dropdown, num_color_slider])
        vbox5 = widgets.VBox([fix_cbar_checkbox, vmax_slider, vmin_slider])
        vbox6 = widgets.VBox([save_button, mask_checkbox, mask_slider])
        vbox7 = widgets.VBox([xlim_toggle, xlim1_slider, xlim2_slider])
        vbox8 = widgets.VBox([ylim_toggle, ylim1_slider, ylim2_slider])
        # Group all widgets together
        controls_vbox = widgets.HBox([vbox1, vbox2, vbox3, vbox4, vbox5, vbox6, vbox7, vbox8])
        
        # Fun to save current image when button is pressed
        def on_save_button_clicked(b):
            _show_map_save(
                dim_x = dim_x, 
                dim_y = dim_y, 
                dim_z = dim_z, 
                dim_time = dim_time,
                dataset = dataset,
                variable = variable_dropdown.value,
                xdata = xdata, 
                ydata = ydata,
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
            )
                    
        # Link button to the save function
        save_button.on_click(on_save_button_clicked)
        
        def _show_map_wrapper(**kw):
            _show_map(
                dim_x           = dim_x, 
                dim_y           = dim_y, 
                dim_z           = dim_z, 
                dim_time        = dim_time,
                dataset         = dataset, 
                variable        = kw["variable"],
                xdata           = xdata, 
                ydata           = ydata,
                altitude_index  = kw["altitude_index"],
                time_index      = kw["time_index"],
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
                vmin            = kw["vmin"], vmax=kw["vmax"],
                xlim            = (kw["xlim1"], kw["xlim2"]) if xlim_toggle.value else None,
                ylim            = (kw["ylim1"], kw["ylim2"]) if ylim_toggle.value else None,
                figsize         = figsize, 
                dpi             = dpi, 
                aspect          = aspect,
                pcolor_kw       = pcolor_kw, 
                cbar_kw         = cbar_kw,
                cbarlabel_kw    = cbarlabel_kw, 
                cbarticks_kw    = cbarticks_kw,
                title_kw        = title_kw,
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
                output          = False,
            )

        # Create interactive plot without displaying widgets twice
        interactive_plot = widgets.interactive(
            _show_map_wrapper,
            variable        = variable_dropdown,
            altitude_index  = altitude_slider,
            time_index      = time_slider,
            cmap            = cmap_dropdown,
            discrete_cmap   = discrete_cmap_checkbox,
            num_colors      = num_color_slider,
            fix_cbar        = fix_cbar_checkbox,
            contour1_name   = contour_dropdown1,
            contour1_show   = contour_checkbox1,
            contour1_label  = label_checkbox1,
            contour2_name   = contour_dropdown2,
            contour2_show   = contour_checkbox2,
            contour2_label  = label_checkbox2,
            mask_show       = mask_checkbox,
            mask_threshold  = mask_slider,
            vmin            = vmin_slider,
            vmax            = vmax_slider,
            xlim1           = xlim1_slider,
            xlim2           = xlim2_slider,
            ylim1           = ylim1_slider,
            ylim2           = ylim2_slider,
        )
        
        # Display all widgets in a clean layout
        display(controls_vbox, interactive_plot.children[-1])  # Display controls + plot only
        
        return None
    except Exception:
        print(f"show_map_interactive_Jupyter failed\n{traceback.format_exc()}")
        return None

def _plotly_3D(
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
def _panel(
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

    if common_kw.get("title_kw", {}).get("label") is None:
        common_kw.setdefault("title_kw", {})["label"] = _build_title(
            data=data, dim_time=dim_time, 
            it=it, dim_z=dim_z, iz=iz,
            contours=contours, subtitles=subtitles,
        )
    
    data_it = _safe_slice(arr=data, it=it, dim_time=dim_time, dim_z=dim_z, iz=iz)

    if "cbarlabel_kw" not in map_kw:
        map_kw["cbarlabel_kw"] = {}
    if "label" not in map_kw["cbarlabel_kw"]:
        map_kw["cbarlabel_kw"]["label"] = f"{data.attrs.get("long_name", "").strip()} [{data.attrs.get("units", "").strip()}]"

    fig, ax, cbar = _map(
        x=x, y=y, data=data_it,
        fig=fig, ax=ax,
        **map_kw, **common_kw,
    )

    for c, c_kw in zip(contours, contours_kw):
        c_it = _safe_slice(arr=c, it=it, dim_time=dim_time, dim_z=dim_z, iz=iz)
        fig, ax = _contour(
            x = x, 
            y = y, 
            contour = c_it if contour_label else c_it>0,
            fig = fig, 
            ax = ax,
            contour_kw = c_kw,
            **common_kw,
        )

    return fig, ax, cbar

def _frame(
    it: int,
    panels: list[dict],
    figsize: tuple = (25, 15),
    dpi: int = 100,
    fig_kw: dict | None = {},
    panel_groups: list[list[int]] | None = None,
    ):
    """
    Draw a full figure with 1..N panels, for time index `it`.
    Each entry in `panels` is a dict of kwargs forwarded to `_panel`.
    
    panel_groups: list of lists specifying which panels share axes.
    Example: panel_groups=[[0, 1], [2]] means panels 0&1 on same ax, 
    panel 2 separate.
    Note: All panels in a group must have compatible projections 
    (all None or same crs).
    """
    try:
        fig_kw = fig_kw or {}
        gridspec_kw = fig_kw.pop("gridspec_kw", {})

        # Default: each panel on its own axis
        if panel_groups is None:
            panel_groups = [[i] for i in range(len(panels))]
        
        num_groups = len(panel_groups)

        # Each panel may request project=True with its own map_crs (passed
        # via common_kw, since that's what _panel forwards into _map). The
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
                fig, ax, cbar = _panel(it=it, fig=fig, ax=ax, **spec)

        return fig
    except Exception:
        print(f"_frame failed\n{traceback.format_exc()}")
        return None

def _animate(
    plot_fn,
    plot_fn_kw: dict,
    times: np.ndarray,
    fps: int = 5,
    dpi: int = 100,
    filepath: str = "",
    filename: str = "",
    output_fmt: str = "mp4",
    ) -> None:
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

            fig.savefig(img_path, dpi=dpi) #, bbox_inches="tight")

            # Append plot but argb to rgb (width, height, 4 -> 3)
            frames.append(imageio.imread(img_path)[:,:,:3])
            
            plt.close(fig)

        if not frames:
            print("No frames were produced, aborting save.")
            return None

        # =========================
        #           SAVE
        # =========================
        def _save_output(ext, **kw):
            file = _check_filename(filepath=frames_dir/filename, extension=ext)
            imageio.imwrite(file, frames, fps=fps, **kw)
            print(f"Saved: {file}")

        if output_fmt == "gif":
            _save_output(".gif")
        elif output_fmt == "mp4":
            _save_output(".mp4", plugin="pyav", codec="libopenh264")
        else:
            _save_output(".gif")
            _save_output(".mp4", plugin="pyav", codec="libopenh264")

        return None
    except Exception:
        print(f"_animate failed\n{traceback.format_exc()}")
        return None

#-----------------------------------------------------------------------------
# Statistical plots and csv managing functions
#-----------------------------------------------------------------------------
def _load_sim_csv(
        directory: str,
        csv_keywords: list
) -> dict:
    """
    Load all CSV in 'directory', return dict classified by 'variables'.
    
    Parameters
    ----------
    directory : str
        Path to the folder containing CSV datas
    
    csv_keywords : list
        Keywords in csv filename (ex: "DENS", "Iorg", "UP"),
        Only read csv files containing at least one keyword.
    
    Returns
    -------
    data_dict
        Structured dictionary: {'variable1_sim1': DataFrame,
                                'variable1_sim2': DataFrame,
                                ...
                                }
    """
    data_dict = {}
    
    for fname in os.listdir(directory):
        if not fname.endswith(".csv"):
            print(f"'{fname}' is not a csv file")
            continue
        
        for word in csv_keywords:
            if re.search(word, fname):
                filepath = os.path.join(directory, fname)
                try:
                    df = pd.read_csv(filepath, header=None) # Adds csv file
                    key = os.path.splitext(fname)[0] # Create correspongind key
                    data_dict[key] = df # Adds dataframe and links it to the key
                except Exception as e:
                    print(f"Failed loading {fname} : {e}")
                break # To not match several variables at the same time

    return data_dict

def _group_sim_csv(
        csvdata: dict, 
        csv_keywords: list,
        n_values: int | None = None
) -> dict:
    """
    Group different variable dataframes from one sim.
    
    Parameters
    ----------
    csvdata : dict
        dictionary containing all
        dataframes: {'df_variable1_sim1': DataFrame,
                    'df_variable1_sim2': DataFrame,
                    ...
                    }

    csv_keywords : list
        Keywords in csv filename (ex: "DENS", "Iorg", "UP"),
        Only read csv files containing at least one keyword.
    
    n_values : int, optional
        Number of values to select from each row. If None, all values are kept.
        Accepts negative integers to select from the end (e.g. -4 = last 4 values).

    Returns
    -------
    dict(grouped) : dict
        Structured dictionary:
        {'sim1': {'variable1': list,
                  'variable2': list,
                  ...},
         'sim2': {'variable1': list,
                  'variable2': list,
                  ...},
          ...
        }
    """
    grouped = defaultdict(dict)

    for full_key, df in csvdata.items():
        # Example full_key : 'Lorg_sim1'
        #   Loop on outputs (written in csv names)
        for word in csv_keywords:
            # Example out : 'Lorg'
            if full_key.startswith(word):
                sim_name = full_key.replace(f"{word}", "")
                # Loop on variables
                # Example variables : 'Lorg_updraft'
                first_col = df.columns[0]
                for _, row in df.iterrows(): # row by row loop
                    var_name = row[first_col]   # var_name = first column
                    vals = row.iloc[1:].tolist()
                    grouped[sim_name][var_name] = vals[:n_values] if n_values is not None else vals

    grouped_sorted = dict(sorted(grouped.items()))

    return grouped_sorted

def _stats_plot_R(
    csvdata: dict,
    x_var: str,
    y_var: str,
    xlabel: str,
    ylabel: str,
    title: str,
    cmap: str,
    fig: Figure | None = None,
    ax: Axes | None = None,
    xscale: float | None = 1,
    yscale: float | None = 1,
    legend1_config: dict | None = None,
    legend2_config: dict | None = None,
    xlim: float | None = None,
    ylim: float | None = None,
    annotate: bool = False,
    mean: bool = False,
    filter_zeros: tuple = (False, "xy"),
    x_mapping: dict | None = None,
    y_mapping: dict | None = None,
    figsize: tuple = (20, 15),
    dpi: int = 100,
    plot_kw: dict | None = None,
    annotate_kw: dict | None = None,
    handles1_kw: dict | None = None,
    handles2_kw: dict | None = None,
    legend1_kw: dict | None = None,
    legend2_kw: dict | None = None,
    title_kw: dict | None = None,
    xlabel_kw: dict | None = None,
    ylabel_kw: dict | None = None,
    xticks_kw: dict | None = None,
    yticks_kw: dict | None = None,
    grid_kw: dict = {},
    xerror: str | None = None,
    yerror: str | None = None,
    verbose: bool = True,
    ):
    """
    Plot y = f(x1) or y = f(x1/x2) if x2_var is not None.
    Marker color = f(shear values from 'shear_config')
    Marker type = f(subsidence from hPad_config)
    Ignores zero values in x/y for statistics.
    legend1 and legend2 are generic (user-defined meaning and titles).

    [Full docstring parameters remain the same...]
    """
    # =========================
    #      kw HANDLING 
    # =========================
    if mean:
        plot_kw = {
            "fmt": "o", "markersize": 10,
            "color": "r", "alpha": 1, 
            "elinewidth": 1, "capsize": 2,
            **(plot_kw or {})
        }
    else:
        plot_kw = {
            "marker": "o", "s": 10,
            "color": "r", "alpha": 1,
            **(plot_kw or {})
        }
    annotate_kw = {
        "fontsize": 8, "xytext": (5,5), "textcoords": "offset points",
        **(annotate_kw or {})
    }
    handles1_kw = {
        "color": "black", "marker": "o", 
        "linestyle": 'None', "markersize": 8,
        **(handles1_kw or {})
    }
    handles2_kw = {
        "color": plot_kw["color"], "marker": "s", 
        "linestyle": 'None', "markersize": 8,
        **(handles2_kw or {})
    }
    title_kw = {"fontsize": 30, **(title_kw or {})}
    xlabel_kw = {"fontsize": 20, **(xlabel_kw or {})}
    ylabel_kw = {"fontsize": 20, **(ylabel_kw or {})}
    xticks_kw = {
        "rotation": 0, "labelsize": 15, "top": False, "bottom": True,
        "left": False, "right": False, "direction": "out",
        **(xticks_kw or {})
    }
    yticks_kw = {
        "rotation": 0, "labelsize": 15, "top": False, "bottom": False,
        "left": True, "right": False, "direction": "out",
        **(yticks_kw or {})
    }
    legend1_kw = {
        "title": "", "loc": "upper right", "fontsize": 12,
        "title_fontsize": 15, "framealpha": 0.3,
        **(legend1_kw or {})
    }
    legend2_kw = {
        "title": "", "loc": "center right", "fontsize": 12,
        "title_fontsize": 15, "framealpha": 0.3,
        **(legend2_kw or {})
    }
    grid_kw = {"alpha": 1, **(grid_kw or {})}
    try:
        # =========================
        #          FIGURE     
        # =========================
        if fig is None and ax is None:
            fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)
        # =========================
        #     GLOBAL CATEGORIES    
        # =========================
        def _is_numeric_list(lst):
            try:
                np.array(lst, dtype=float)
                return True
            except Exception:
                return False
        
        x_all_labels, y_all_labels = [], []
        x_is_numeric = y_is_numeric = True

        for dic in csvdata.values():
            if x_var in dic:
                x_is_numeric = _is_numeric_list(dic[x_var])
                if not x_is_numeric:
                    x_all_labels += list(map(str, dic[x_var]))
            if y_var in dic:
                y_is_numeric = _is_numeric_list(dic[y_var])
                if not y_is_numeric:
                    y_all_labels += list(map(str, dic[y_var]))

        x_unique = None if x_is_numeric else list(dict.fromkeys(x_all_labels))
        y_unique = None if y_is_numeric else list(dict.fromkeys(y_all_labels))
        x_mapping = None if x_is_numeric else (x_mapping or {lab: i for i, lab in enumerate(x_unique)})
        y_mapping = None if y_is_numeric else (y_mapping or {lab: i for i, lab in enumerate(y_unique)})
        # =========================
        #      LOOP ON EACH SIM     
        # =========================
        # Lists to hold handles and labels for each legend
        legend1_config = legend1_config or {}
        legend2_config = legend2_config or {}
        
        legend1_handles = {}
        legend2_handles = {}
        i = -1
        for key, dic in csvdata.items():
            i += 1
            # =========================
            #      LEGEND1 (marker)
            # =========================
            legend1_print = ""
            legend1_label = None
            if legend1_config:
                for k1, v1 in legend1_config.items():
                    if k1 in key:
                        legend1_label = v1.get("label")
                        if mean:
                            plot_kw["fmt"] = v1.get("marker", "o")
                        else:
                            plot_kw["marker"] = v1.get("marker", "o")
                        handles1_kw["marker"] = v1.get("marker", "o")
                        legend1_print = f"\t{v1.get("val")}"
                        break
                # Skip only if legend1_config exists but no match found
                if legend1_label is None:
                    continue
            # =========================
            #       LEGEND2 (color)    
            # =========================   
            legend2_print = ""
            legend2_label = None
            legend2_val = None
            if legend2_config:
                for k2, v2 in legend2_config.items():
                    if k2 in key:
                        legend2_label = v2.get("label")
                        legend2_val = v2.get("val")
                        legend2_print = f"\t{legend2_label}"
                        break
                # Skip only if legend2_config exists but no match found
                if legend2_label is None:
                    continue
            # =========================
            #         COLORMAP     
            # =========================
            cmap_obj = plt.get_cmap(cmap)

            # Colormap normalization based on legend2 numeric labels (if available)
            if legend2_config:
                try:
                    cmap_vals = [cfg["val"] for cfg in legend2_config.values()]
                    cmap_norm = Normalize(vmin=min(cmap_vals), vmax=max(cmap_vals))
                except Exception:
                    # si la structure n'est pas conforme, on n'utilise pas la normalisation
                    cmap_norm = None
            else:
                cmap_norm = None
                
            # Choix de la couleur : normalisée si legend2_norm existe, sinon couleur par défaut
            if cmap_norm is not None and legend2_val is not None:
                plot_kw["color"] = cmap_obj(cmap_norm(legend2_val))
                handles2_kw["color"] = cmap_obj(cmap_norm(legend2_val))

            if verbose:
                print(f"Simu {i:>2d}: {key:<50} {legend1_print}{legend2_print}")
            # =========================
            #      DATA EXTRACTION     
            # =========================
            if x_var not in dic:
                print(f"\t{x_var} not found, skip")
                continue
            if y_var not in dic:
                print(f"\t{y_var} not found, skip")
                continue
            
            x_raw = dic[x_var]
            y_raw = dic[y_var]
            
            # Normalize scalars to single-element lists up front
            # so that later the mapping treat element by element correctly
            if isinstance(x_raw, str):
                x_raw = [x_raw]
            if isinstance(y_raw, str):
                y_raw = [y_raw]
            
            def _is_nan_like(v):
                if v is None:
                    return True
                if isinstance(v, float) and np.isnan(v):
                    return True
                if isinstance(v, str) and v.lower() in ("nan", "none", ""):
                    return True
                return False
            
            def _is_inf_like(v):
                if isinstance(v, float) and np.isinf(v):
                    return True
                if isinstance(v, str) and v.strip().lower() in ('inf', '-inf', '+inf'):
                    return True
                return False
            
            # Ignore NaN or inf (both numeric and str)
            mask_valid = np.array([
                not (_is_nan_like(xv) or _is_nan_like(yv)
                     or _is_inf_like(xv) or _is_inf_like(yv))
                for xv, yv in zip(x_raw, y_raw)
            ])
            # Apply mask on raw data
            x_raw = [v for v, m in zip(x_raw, mask_valid) if m]
            y_raw = [v for v, m in zip(y_raw, mask_valid) if m]
            # =========================
            #      TYPE HANDLING
            # =========================
            if x_is_numeric:
                x = np.array(x_raw, dtype=float)
                x_labels = None
            else:
                try:
                    x = np.array([x_mapping[str(v)] for v in x_raw])
                except KeyError as e:
                    raise ValueError(f"x value {e} not found in x_mapping")
                x_labels = list(x_mapping.keys())
            if y_is_numeric:
                y = np.array(y_raw, dtype=float)
                y_labels = None
            else:
                try:
                    y = np.array([y_mapping[str(v)] for v in y_raw])
                except KeyError as e:
                    raise ValueError(f"y value {e} not found in y_mapping")
                y_labels = list(y_mapping.keys())
            # =========================
            #      IGNORE ZEROS     
            # =========================
            if filter_zeros[0] is True:
                if filter_zeros[1] == "x":
                    mask0 = (x != 0)
                elif filter_zeros[1] == "y":
                    mask0 = (y != 0)
                else:
                    mask0 = ((x != 0) & (y != 0))
                x = x[mask0]
                y = y[mask0]
            
            if len(x) == 0 or len(y) == 0:
                print(f"Skip Simu {i} : All values = 0 or NaN")
                continue
            # =========================
            #          AVERAGE         
            # =========================
            if mean:
                xmean = np.mean(x)
                ymean = np.mean(y)
                if xerror is not None:
                    xsem = np.array(dic[xerror])
                else:
                    if len(x) > 1:
                        xstd = np.std(x, ddof=1)
                        xsem = 2.576 * xstd / np.sqrt(len(x))
                    else:
                        xstd = 0.0
                        xsem = 0.0
                if yerror is not None:
                    ysem = np.array(dic[yerror])
                else:
                    if len(y) > 1:
                        ystd = np.std(y, ddof=1)
                        ysem = 2.576 * ystd / np.sqrt(len(y))
                    else:
                        ystd = 0.0
                        ysem = 0.0

            # =========================
            #          PLOT         
            # =========================
            if mean:
                X = xscale*xmean
                Y = yscale*ymean
                Xerr = xscale*xsem
                Yerr = yscale*ysem
                ax.errorbar(X, Y, xerr=Xerr, yerr=Yerr, **plot_kw)
                if annotate: # Show simulation index
                    ax.annotate(str(i), xy=(X, Y), **annotate_kw)
            else:
                X = xscale*x
                Y = yscale*y
                ax.scatter(x=X, y=Y, **plot_kw)
            # =========================
            #      HANDLES LEGEND
            # =========================
            if (legend1_config 
                and (legend1_label is not None)
                and (legend1_label not in legend1_handles)):
                legend1_handles[legend1_label] = Line2D(
                    [], [], label=f"{legend1_label}", **handles1_kw
                )
            if (legend2_config
                and (legend2_label is not None) 
                and (legend2_label not in legend2_handles)):
                legend2_handles[legend2_label] = Line2D(
                    [], [], label=f"{legend2_label}", **handles2_kw
                )

        # =========================
        #         AX kw
        # =========================
        if xscale != 1.0:
            xlabel += f" × {1/xscale:.0e}"
        if yscale != 1.0:
            ylabel += f" × {1/yscale:.0e}"
        ax.set_title(title, **title_kw)
        ax.set_xlabel(xlabel, **xlabel_kw)
        ax.set_ylabel(ylabel, **ylabel_kw)
        ax.tick_params("x", **xticks_kw)
        ax.tick_params("y", **yticks_kw)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.grid(**grid_kw)
        
        if x_labels is not None:
            ax.set_xticks(range(len(x_labels)))
            ax.set_xticklabels(
                x_labels, 
                rotation=xticks_kw["rotation"],
                fontsize=xticks_kw["labelsize"]
            )
        if y_labels is not None:
            ax.set_yticks(range(len(y_labels)))
            ax.set_yticklabels(
                y_labels, 
                rotation=yticks_kw["rotation"],
                fontsize=yticks_kw["labelsize"]
            )
        # =========================
        #         LEGEND kw
        # =========================
        if len(legend1_handles) > 0:
            legend1 = ax.legend(
                handles=list(legend1_handles.values()),
                **legend1_kw
            )
            ax.add_artist(legend1)

        if len(legend2_handles) > 0:
            order = {
                cfg["label"]: cfg["val"] for i, cfg in enumerate(legend2_config.values())
            }
            sorted_handles = sorted(
                legend2_handles.items(), key=lambda x: order.get(x[0], 1e9)
            )
            ax.legend(
                handles=[h[1] for h in sorted_handles],
                **legend2_kw
            )
        # plt.show()
        return fig, ax
    except Exception:
        print(f"_plot_R failed\n{traceback.format_exc()}")
        return None
   
def _stats_plot_dict(
        csvdata: dict,
        title: str,
        cmap: str,
        xconfig: dict,
        xtitle: str,
        yconfig: dict,
        ytitle: str,
        legend_config: dict | None = None,
        legend_title: str | None = None,
        legend_loc: str = "upper center",
        alpha_legend: float = 0.3,
        alpha: float | None = 0.6,
        xscale: float = 1.0,
        yscale: float = 1.0,
        xlim = None,
        ylim = None,
        annotate: bool = False,
        ticksrot: int = 0):
    """
    Plot y = f(shear)
    Marker color = f(subsidence values from 'legend1_config')

    [Full docstring parameters remain the same...]
    """
    try:
        # Lists to hold handles and labels
        legend_config = legend_config or {}
        legend_handles = {}

        cmap_obj = plt.get_cmap(cmap)

        # Normalization based on legend2 numeric labels (if available)
        if legend_config:
            try:
                cmap_vals = [cfg["val"] for cfg in legend_config.values()]
                cmap_norm = Normalize(vmin=min(cmap_vals), vmax=max(cmap_vals))
            except Exception:
                # si la structure n'est pas conforme, on n'utilise pas la normalisation
                cmap_norm = None
        else:
            cmap_norm = None
        
        fig, ax = plt.subplots(1, 1, figsize=(7, 5))
        
        # Loop on each simulation
        i = 0
        for key, dic in csvdata.items():
            # ---- Identify x value ----
            xval = None
            for xkey, xdic in xconfig.items():
                if xkey in key:
                    xval = xdic.get("val")
                    break  # Only one shear matches
            if xval is None:
                    continue  # Ignore sims without x values
            
            # ---- Identify y value ----
            yval = None
            for ykey, ydic in yconfig.items():
                if ykey in key:
                    yval = ydic.get("val")
                    break  # Only one shear matches
            if yval is None:
                    continue  # Ignore sims without selected y values
            
            # ---- Find legend1 (color) if config provided ----
            legend_label = None
            legend_val = None
            if legend_config:
                for legend_key, legend_vals in legend_config.items():
                    if legend_key in key:
                        legend_label = legend_vals.get("label")
                        legend_val = legend_vals.get("val")
                        break  # Only one subsidence matches
                if legend_label is None:
                        continue  # Ignore sims without selected subsidences
            
            i += 1
            print(f"{i}: {key}\t{xval}\t{yval}")

            # Colormap for the current subsidence
            if cmap_norm is not None and legend_val is not None:
                color = cmap_obj(cmap_norm(legend_val))
            else:
                # fallback : couleur fixe (on prend milieu de la colormap)
                color = cmap_obj(0.5)
            
            ax.scatter(
                xval,
                yval,
                marker='o',
                color=color,
                alpha=alpha,
                linestyle='None'
                )
                
            if annotate: # Show simulation index
                ax.annotate(str(i), xy=(xval, yval), fontsize=8,
                            textcoords="offset points", xytext=(1, 2))

            # legend handle once
            if legend_config and (legend_label is not None) and (legend_label not in legend_handles):
                legend_handles[legend_label] = Line2D(
                    [], [], 
                    color=color, 
                    marker="o", 
                    linestyle='None',
                    markersize=6, 
                    label=f"{legend_label}"
                    )
        
        ax.tick_params("x", rotation=ticksrot)
        if xscale != 1.0:
            xtitle += f" × {1/xscale:.0e}"
        ax.set_xlabel(xtitle)
        if yscale != 1.0:
            ytitle += f" × {1/yscale:.0e}"
        ax.set_ylabel(ytitle)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(title)

        # --- Legends only if title is not None ---
        if legend_title and len(legend_handles) > 0:
            legend = ax.legend(
                handles = list(legend_handles.values()), 
                title = legend_title,
                fontsize = 8, 
                title_fontsize = 8,
                framealpha = alpha_legend,
                loc = legend_loc
                )
            ax.add_artist(legend)

        ax.grid()
        plt.show()
        
        return fig
    except Exception:
        print(f"_plot_dict failed\n{traceback.format_exc()}")
        return None

def _stats_pdf_ldg(
        csvdata: dict,
        var: str,
        legend_config: dict,
        categories: dict,  # NEW: {label: {"name": str, "color": str}, ...}
        mean: bool = True,
        filter_zeros: bool = True,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        pdf_cdf_kw: dict | None = {},
        fig = None,
        ax = None,
        verbose: bool = True
        ):
    
    # Initialize data storage dynamically
    category_data = {label: [] for label in categories.keys()}
    
    for i, (key, dic) in enumerate(csvdata.items(), start=0):
        label = None
        for k, v in legend_config.items():
            if k in key:
                label = v.get("label")
                break
        
        x = np.array(csvdata[key][var], dtype=float)
        if filter_zeros:
            mask = ((x != 0) & ~np.isnan(x))
        else:
            mask = ~np.isnan(x)
        x = x[mask]

        if x.size == 0:
            if filter_zeros:
                print(f"full NaN or zero values in simulation - skip")
            else:
                print(f"full NaN values in simulation - skip")
            continue
        
        if mean:
            x = np.array([np.mean(x)])
        
        # Store in appropriate category if it exists
        if label in category_data:
            category_data[label].append(x)
        else:
            label = "not in category : SKIP"
        
        if verbose:
            print(f"Simu {i:>2d}: {key:<50}\t{label}")
    
    # Concatenate and plot for each category
    for label, config in categories.items():
        data = np.concatenate(category_data[label]) if category_data[label] else np.array([])
        pdf_cdf_kw["hist_kw"]["edgecolor"] = config.get("color")
        pdf_cdf_kw["hist_kw"]["linestyle"] = config.get("linestyle", "-")
        if data.flatten().size >= 1:
            if fig is None:
                # First plot: create new figure
                fig, ax = _pdf_cdf(
                    data=data,
                    label=config["name"],
                    **pdf_cdf_kw
                )
            else:
                # Subsequent plots: add to existing figure
                fig, ax = _pdf_cdf(
                    data=data,
                    fig=fig,
                    ax=ax,
                    label=config["name"],
                    **pdf_cdf_kw
                )
    
    if ax is not None:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
    
    return fig, ax

#%% Test
if __name__ == "__main__":
    from pyconv import netcdf
    path = "/data/msegueni/SAMRCE/"
    rule = "(.*).nc"
    # path = "/bdd/NARVAL/narval2/"
    # rule = "(.*)2016082600(.*)afr.nc"
    ds, filename = netcdf._open(path=path, rule=rule)
    ds = ds.isel(time=slice(None,90))
    # ds = netcdf._standardize_units(
    #     ds,
    #     units = {
    #         'p': {'factor': 100, 'to': 'Pa'},
    #         'QV': {'factor': 1/1000, 'to': 'kg/kg'},
    #         'QR': {'factor': 1/1000, 'to': 'kg/kg'},
    #         'QC': {'factor': 1/1000, 'to': 'kg/kg'},
    #         'QI': {'factor': 1/1000, 'to': 'kg/kg'}}
    #     )
    # ds = netcdf._open_and_merge(
    #     files = {
    #         'pres': path + 'dei4_NARVALII_2016082600_ll_DOM01_ML_pres_afr.nc',
    #         'qv': path + 'dei4_NARVALII_2016082600_ll_DOM01_ML_qv_afr.nc',
    #         'qc': path + 'dei4_NARVALII_2016082600_ll_DOM01_ML_qc_afr.nc',
    #         'qr': path + 'dei4_NARVALII_2016082600_ll_DOM01_ML_qr_afr.nc',
    #         'temp': path + 'dei4_NARVALII_2016082600_ll_DOM01_ML_temp_afr.nc',
    #         'u': path + 'dei4_NARVALII_2016082600_ll_DOM01_ML_u_afr.nc',
    #         'v': path + 'dei4_NARVALII_2016082600_ll_DOM01_ML_v_afr.nc',
    #         'w': path + 'dei4_NARVALII_2016082600_ll_DOM01_ML_w_afr.nc',
    #         })
    #%% _build_title
    a = _build_title(
        ds.TABS,
        dim_time="time",
        dim_z = "z",
        it = 0,
        iz = 0,
        contours=[ds.W>1, ds.U>5],
        subtitles = [ds.W.mean(dim=["x", "y", "z"])],
    )
    print(a)
    #%% _safe_slice
    b = _safe_slice(
        arr = ds.TABS,
        it = 0,
        dim_time = "time",
        dim_z = "z",
        iz = 0,
    )
    #%% _plot
    fig, ax = _plot(
        x = np.arange(0,10,1),
        y = np.arange(0,10,1),
        title_kw = {
            "label": "test",
            },
        xlabel_kw = {
            "xlabel": "x",
            },
        ylabel_kw = {
            "ylabel": "y",
            },
    )
    #%% _map
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(25,10))

    fig, ax1, cbar1 = _map(
        x = ds.x/1e3,
        y = ds.y/1e3,
        data = ds.TABS.isel(time=0, z=0),
        fig = fig,
        ax = ax1,
        cbar_kw={"fraction": 0.046, "pad": 0.04},
        title_kw = {"label": "\nTABS\n"},
        xlabel_kw = {"xlabel": "x [km]"},
        ylabel_kw = {"ylabel": "y [km]"},
    )
    fig, ax2, cbar2 = _map(
        x = ds.x/1e3,
        y = ds.y/1e3,
        data = ds.W.isel(time=0).sel(z=2500, method="nearest"),
        fig = fig,
        ax = ax2,
        title_kw = {"label": "\nW\n"},
        xlabel_kw = {"xlabel": "x [km]"},
        ylabel_kw = {"ylabel": "y [km]"},
        cbar_kw={"fraction": 0.046, "pad": 0.04}
    )
    plt.show()
    #%% _contour
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20,10))

    fig, ax = _contour(
        x = ds.x/1e3,
        y = ds.y/1e3,
        contour = ds.TABS.isel(time=0, z=0)>300,
        title_kw = {"label": "\nTABS\n"},
        xlabel_kw = {"xlabel": "x [km]"},
        ylabel_kw = {"ylabel": "y [km]"},
        fig = fig,
        ax = ax1,
        contour_kw = {"colors": 'blue'},
    )   
    fig, ax = _contour(
        x = ds.x/1e3,
        y = ds.y/1e3,
        contour = ds.W.isel(time=0).sel(z=2500, method="nearest") > 1,
        title_kw = {"label": "\nW\n"},
        xlabel_kw = {"xlabel": "x [km]"},
        ylabel_kw = {"ylabel": "y [km]"},
        fig = fig,
        ax = ax2,
        contour_kw = {"colors": 'red'},
    )
    plt.show()
    #%% show_map
    fig, ax, cbar = _show_map(
        dim_x = "x",
        dim_y = "y",
        dim_z = "z",
        dim_time = "time",
        dataset = ds,
        variable = "TABS",
        xdata = ds.x/1e3,
        ydata = ds.y/1e3,
        altitude_index = 0,
        time_index = 0,
        cmap = "RdBu_r",
        discrete_cmap = False, 
        num_colors = 10,
        fix_cbar = False, 
        contour1_name = None,
        contour1_show = False,
        contour1_label = False,
        contour2_name = None, 
        contour2_show = False,
        contour2_label = False, 
        mask_show = False,
        mask_threshold = 0, 
        vmin = None,
        vmax = None,
        output = True,
        figsize = (20, 15),
        dpi = 100,
        aspect = "equal",
        project = False,
        map_crs = ccrs.PlateCarree(),
        data_crs = ccrs.PlateCarree(),
        pcolor_kw = None,
        cbar_kw = None,
        cbarlabel_kw = {},
        title_kw = {"label": "\nTABS\n"},
        xlabel_kw = {"xlabel": "x [km]"},
        ylabel_kw = {"ylabel": "y [km]"},
        xticks_kw = None,
        yticks_kw = None,
        gridlabel_kw = None,
    )
    #%% show_map_save
    _show_map_save(
        dim_x = "x",
        dim_y = "y",
        dim_z = "z",
        dim_time = "time",
        dataset = ds,
        variable = "TABS",
        xdata = ds.x/1e3,
        ydata = ds.y/1e3,
        altitude_index = 0,
        time_index = 0,
        cmap = "coolwarm",
        discrete_cmap = False, 
        num_colors = 10,
        fix_cbar = False, 
        contour1_name = None,
        contour1_show = False,
        contour1_label = False,
        contour2_name = None, 
        contour2_show = False,
        contour2_label = False, 
        mask_show = False,
        mask_threshold = 0, 
        vmin = None,
        vmax = None,
        figsize = (20, 15),
        dpi = 100,
        aspect = "equal",
        project = False,
        map_crs = ccrs.PlateCarree(),
        data_crs = ccrs.PlateCarree(),
        pcolor_kw = None,
        cbar_kw = None,
        cbarlabel_kw = {},
        title_kw = {"label": "\nTABS\n"},
        xlabel_kw = {"xlabel": "x [km]"},
        ylabel_kw = {"ylabel": "y [km]"},
        xticks_kw = None,
        yticks_kw = None,
        gridlabel_kw = None,
        path = "",
        check_if_exist = True,
    )
    #%% map_interactive
    _show_map_interactive_Jupyter(
        dim_x = "x",
        dim_y = "y",
        dim_z = "z",
        dim_time = "time",
        dataset = ds,
        xdata = ds.x/1e3,
        ydata = ds.y/1e3,
        figsize = (20, 15),
        dpi = 100,
        aspect = "equal",
        pcolor_kw = None,
        cbar_kw = None,
        cbarlabel_kw = {"fontsize": 20},
        cbarticks_kw = {"labelsize": 20},
        title_kw = {"label": "\nTABS\n", "fontsize": 30},
        xlabel_kw = {"xlabel": "x [km]", "fontsize": 20},
        ylabel_kw = {"ylabel": "y [km]", "fontsize": 20},
        xticks_kw = {"labelsize": 20},
        yticks_kw = {"labelsize": 20},
        contour1_kw = None,
        contour2_kw = None,
        mask_kw = None,
        project = False,
        map_crs = ccrs.PlateCarree(),
        data_crs = ccrs.PlateCarree(),
        gridlabel_kw = None,
        path = "",
        check_if_exist = True,
    )
    #%%
    profile = ds.U.mean(dim=["x", "y", "time"])
    plt.plot(profile, ds.z, color="red", label="U")
    plt.ylim(0, 2500)
    #%% map_transect
    vmin = -1
    vmax = 1
    fig, (ax1, ax2), (sc1, sc2), (cbar1, cbar2) = _map_transect(
        x = ds.x/1e3,
        y = ds.y/1e3,
        z = ds.z/1e3,
        dim_x = "x",
        dim_y = "y",
        dim_z = "z",
        map = ds.W.isel(time=0),
        zmap = 5,
        transect = {
            "axis": "x",
            "xmin":90, "xmax":115,
            "ymin":105, "ymax":-1,
            "zmin":0, "zmax":20
        },
        contour = None,
        title1 = "W", 
        xlabel1 = "x [km]", 
        ylabel1 = "y [km]",
        title2 = "transect", 
        xlabel2 = "x [km]", 
        ylabel2 = "z [km]",
        vmin1 = vmin,
        vmax1 = vmax,
        vmin2 = vmin,
        vmax2 = vmax,
        cmap = "seismic",
        discrete_cmap = False,
        num_colors = 10,
        figsize = (20, 9),
        dpi = 100,
        aspect = "equal",
        pcolor_kw = None,
        contour_kw = None,
        cbar_kw = None,
        cbarlabel_kw = None,
        title_kw = None,
        xlabel_kw = None,
        ylabel_kw = None,
        xticks_kw = None,
        yticks_kw = None,
        project = False,
        map_crs = ccrs.PlateCarree(), # Projection we want
        data_crs = ccrs.PlateCarree(), # Projection of the data
        gridlabel_kw = None,
        patch_kw = None,
    )
    #%% _panel
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(30,15), gridspec_kw={"width_ratios": [3, 1]})
    fig, ax1, cbar =_panel(
        fig = fig,
        ax = ax1,
        it = 0,
        x = ds.x/1e3,
        y = ds.y/1e3,
        data = ds.TABS,
        dim_time = "time",
        dim_z = "z",
        iz = 0,
        contours = [ds.TABS > 300],
        subtitles = [ds.W.isel(z=1).max(dim=["x", "y"]).round(2)],
        common_kw = {
            "xlabel": "x [km]",
            "ylabel": "y [km]",
            "title_kw": None, 
            "xlabel_kw": {"fontsize": 25}, 
            "ylabel_kw": {"fontsize": 25},
            "xticks_kw": {"labelsize": 20}, "yticks_kw": {"labelsize": 20}, 
            "project": False,
            "map_crs": ccrs.PlateCarree(), "data_crs": ccrs.PlateCarree(),
            "gridlabel_kw": None,
        },
        map_kw = {
            "vmin": ds.TABS.isel(z=0).quantile(0.01),
            "vmax": ds.TABS.isel(z=0).quantile(0.99),
            "cbar_kw"       : {"fraction": 0.046, "pad": 0.04},
            "cbarlabel_kw"  : {"weight": "bold", "fontsize": 20, "labelpad":20},
        },
        contours_kw = [
            {"colors": "black",  "linewidths": 2},
            # {"colors": "green",  "linewidths": 2},
            # {"colors": "purple", "linewidths": 2}
        ],
        title = None,
        verbose = True,
    )
    fig, ax2, cbar =_panel(
        fig     = fig,
        ax      = ax2,
        plot_fn = _plot,
        plot_kw = {
            "x"         : ds.U.mean(dim=["x", "y", "time"]),
            "y"         : ds.z,
            "plot_kw"   : {"c": "red"},
        },
        verbose = True,
    )
    fig, ax2, cbar =_panel(
        fig     = fig,
        ax      = ax2,
        plot_fn = _plot,
        plot_kw = {
            "x"         : ds.V.mean(dim=["x", "y", "time"]),
            "y"         : ds.z,
            "xlim"      : (-1, 20),
            "ylim"      : (0, 2500),
            "plot_kw"   : {"c": "green"},
            "title_kw"  : {"label": "\nmean vertical profile\n"},
            "xlabel_kw" : {"xlabel": "U [m/s]", "fontsize": 25},
            "ylabel_kw" : {"ylabel": "z [km]", "fontsize": 25},
            "legend_kw" : {"labels": ["U", "V"], "fontsize": 20},
            "xticks_kw" : {"labelsize": 20},
            "yticks_kw" : {"labelsize": 20},
        },
        verbose = True,
    )
    fig.tight_layout()
    plt.show()
    #%% _frame
    panel_spec1 = {
        "x": ds.x/1e3,
        "y": ds.y/1e3,
        "data": ds.TABS,
        "dim_time": "time",
        "dim_z": "z",
        "iz": 0,
        "contours": [ds.TABS > 300],
        "subtitles": [ds.W.isel(z=1).max(dim=["x", "y"]).round(2)],
        "common_kw": {
            "title_kw": {"fontsize": 25}, "xlabel_kw": None, "ylabel_kw": None,
            "xticks_kw": None, "yticks_kw": None, "project": False,
            "map_crs": ccrs.PlateCarree(), "data_crs": ccrs.PlateCarree(),
            "gridlabel_kw": None,
        },
        "map_kw": {
            "vmin": ds.TABS.isel(z=0).quantile(0.01),
            "vmax": ds.TABS.isel(z=0).quantile(0.99),
            "cbar_kw": {"fraction": 0.046, "pad": 0.04}
        },
        "contours_kw": [
            {"colors": "black",  "linewidths": 2},
            # {"colors": "green",  "linewidths": 2},
            # {"colors": "purple", "linewidths": 2}
        ]
    }
    panel_spec2 = {
        "x": ds.x/1e3,
        "y": ds.y/1e3,
        "data": ds.U,
        "dim_time": "time",
        "dim_z": "z",
        "iz": 0,
        "contours": [ds.W.sel(z=2500, method="nearest") > 1],
        "subtitles": ["str"],
        "common_kw": {
            "title_kw": {"fontsize": 25}, "xlabel_kw": None, "ylabel_kw": None,
            "xticks_kw": None, "yticks_kw": None, "project": False,
            "map_crs": ccrs.PlateCarree(), "data_crs": ccrs.PlateCarree(),
            "gridlabel_kw": None,
        },
        "map_kw": {
            "vmin": ds.U.isel(z=0).quantile(0.01),
            "vmax": ds.U.isel(z=0).quantile(0.99),
            "cbar_kw": {"fraction": 0.046, "pad": 0.04}
        },
        "contours_kw": [
            {"colors": "black",  "linewidths": 2},
            # {"colors": "green",  "linewidths": 2},
            # {"colors": "purple", "linewidths": 2}
        ]
    }
    panel_spec3 = {
        "plot_fn" : _plot,
        "plot_kw" : {
            "x"         : ds.U.mean(dim=["x", "y", "time"]),
            "y"         : ds.z,
            "xlim"      : (-1, 30),
            "ylim"      : (0, 2500),
            "plot_kw"   : {"c": "red"},
            "title_kw"  : {"label": "\nmean U vertical profile\n"},
            "xlabel_kw" : {"xlabel": "U [m/s]"},
            "ylabel_kw" : {"ylabel": "z [km]"},
        },
    }
    panel_spec4 = {
        "plot_fn" : _plot,
        "plot_kw" : {
            "x"         : ds.V.mean(dim=["x", "y", "time"]),
            "y"         : ds.z,
            "xlim"      : (-1, 30),
            "ylim"      : (0, 2500),
            "plot_kw"   : {"c": "green"},
            "title_kw"  : {"label": "\nmean vertical profile\n"},
            "xlabel_kw" : {"xlabel": "U [m/s]"},
            "ylabel_kw" : {"ylabel": "z [km]"},
            "legend_kw" : {"labels": ["U", "V"]}
        },
    }
    fig1 = _frame(
        it      = 0,
        panels  = [panel_spec1, panel_spec2, panel_spec3, panel_spec4], 
        figsize = (32, 10),
        fig_kw  = {"gridspec_kw": {"width_ratios": [3, 3, 1], "wspace": 0.3}},
        panel_groups = [[0],[1],[2, 3]]
        )
    # fig.tight_layout()
    plt.show()
    #%% _animate
    panel_spec = {
        "dim_z"     : "z",
        "dim_time"  : "time",
        "x"         : ds.x/1e3,
        "y"         : ds.y/1e3,
        "data"      : ds.TABS,
        "iz"        : 0,
        "contours"  : [ds.TABS > 300],
        "subtitles" : [ds.W.isel(z=1).max(dim=["x", "y"]).round(2)],
        "common_kw" : {
            "title_kw": {"fontsize": 25}, "xlabel_kw": None, "ylabel_kw": None,
            "xticks_kw": None, "yticks_kw": None, "project": False,
            "map_crs": ccrs.PlateCarree(), "data_crs": ccrs.PlateCarree(),
            "gridlabel_kw": None,
            "xlabel": "x [km]", "ylabel": "y [km]",
        },
        "map_kw": {
            "vmin": ds.TABS.isel(z=0).quantile(0.01),
            "vmax": ds.TABS.isel(z=0).quantile(0.99),
            "cbar_kw": {"fraction": 0.046, "pad": 0.04},
            "cbarlabel_kw": {"weight":"bold"},
        },
        "contours_kw": [
            {"colors": "black",  "linewidths": 2},
            {"colors": "green",  "linewidths": 2},
            {"colors": "purple", "linewidths": 2}
        ],
        "verbose": False,
    }
    panel_spec2 = {
        "x": ds.x/1e3,
        "y": ds.y/1e3,
        "data": ds.U,
        "dim_time": "time",
        "dim_z": "z",
        "iz": 0,
        "contours": [ds.W.sel(z=2500, method="nearest") > 1],
        "subtitles": ["str"],
        "common_kw": {
            "title_kw": {"fontsize": 25}, "xlabel_kw": None, "ylabel_kw": None,
            "xticks_kw": None, "yticks_kw": None, "project": False,
            "map_crs": ccrs.PlateCarree(), "data_crs": ccrs.PlateCarree(),
            "gridlabel_kw": None, 
            "xlabel": "x [km]", "ylabel": "y [km]",
        },
        "map_kw": {
            "vmin": ds.U.isel(z=0).quantile(0.01),
            "vmax": ds.U.isel(z=0).quantile(0.99),
            "cbar_kw": {"fraction": 0.046, "pad": 0.04},
            "cbarlabel_kw": {"weight":"bold"},
        },
        "contours_kw": [
            {"colors": "purple", "linewidths": 2}
        ],
        "verbose": False,
    }
    _animate(
        plot_fn=_frame,
        plot_fn_kw={
            "panels": [panel_spec, panel_spec2], 
            "figsize": (30, 20), "dpi": 100,
        },
        times=ds.time.values, 
        fps=5,
        dpi=100,
        filepath="test", 
        filename="test",
        output_fmt="mp4",
    )
    #%% pdf_cdf
    fig, ax = _pdf_cdf(
        data = ds.U.isel(time=0,z=0),
        xlabel = None,
        ylabel = None,
        title = None,
        color = "orange",
        bins = 200,
        density = True,
        cdf = False,
        alpha = 0.2,
        element = "bars",
        label = "PDF U",
        figsize = (20, 15),
        dpi = 100,
        aspect = "auto",
        title_kw = None,
        xlabel_kw = None,
        ylabel_kw = None,
        xticks_kw = None,
        yticks_kw = None,
        grid_kw = None,
        legend_kw = None,
    )
    fig, ax = _pdf_cdf(
        data=ds.U.isel(time=0,z=0),
        fig=fig,
        ax=ax,
        color="blue",
        density=True,
        cdf=True,
        element="step",
        alpha=0.2,
        label="CDF U",
        figsize = (20, 15),
        dpi = 100,
        aspect = "auto",
        title_kw = None,
        xlabel_kw = None,
        ylabel_kw = None,
        xticks_kw = None,
        yticks_kw = None,
        grid_kw = {"alpha": 1},
        legend_kw = None,
    )
    #%% plotly 3D
    ds2 = ds.isel(time=0)#.sel(z=slice(None, 10000)).isel(x=slice(70,120), y=slice(70,120))

    qc_threshold = 1e-6

    z_vals = ds2.z.values/1000
    y_vals = ds2.y.values/1000
    x_vals = ds2.x.values/1000
    z3d, y3d, x3d = np.meshgrid(z_vals, y_vals, x_vals, indexing='ij')

    qcqi = ds2.QC + ds2.QI
    mask_cloud = (qcqi > qc_threshold)
    mask_float = mask_cloud.astype(float).values

    y2d, x2d = np.meshgrid(y_vals, x_vals, indexing='ij')
    z2d = np.full_like(y2d, fill_value=z_vals[0])
    
    tabs2d = ds2.TABS.isel(z=0).values
        #%%
    fig = _plotly_3D(
        x2d = x2d,
        y2d = y2d,
        z2d = z2d,
        surf2d = tabs2d,
        title2d= 'TABS [K]',
        x3d = x3d,
        y3d = y3d,
        z3d = z3d,
        vol3d = mask_float,
        title3d = 'Clouds (QC+QI)',
        title = filename,
        figwidth = 1920,
        figheight = 1080,
        scatt3d = False,
        # layout_kw = {
        #     "scene": {"camera": {
        #         "center": {"x": -0.43, "y": -0.16, "z": 0.09},
        #         "eye": {"x": -1.15, "y": -1.24, "z": 0.48},
        #         "projection": {"type": "perspective"},
        #         "up": {"x": 0, "y": 0, "z": 1},
        #         }
        #     },
        # }
    )
    fig.show()