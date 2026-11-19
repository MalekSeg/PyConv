import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from collections import defaultdict
import traceback
from PyConv import util


def load_sim_csv(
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
    util.check_type(directory, (str, os.PathLike), "directory")
    util.check_type(csv_keywords, (list, tuple, set), "csv_keywords")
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


def group_sim_csv(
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
    util.check_type(csvdata, dict, "csvdata")
    util.check_type(csv_keywords, (list, tuple, set), "csv_keywords")
    if n_values is not None:
        util.check_type(n_values, (int, np.integer), "n_values")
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


def plot_stat(
    csvdata: dict,
    x_var: str,
    y_var: str,
    xlabel: str,
    ylabel: str,
    title: str,
    mean: bool = False,
    fig: Figure | None = None,
    ax: Axes | None = None,
    xscale: float | None = 1,
    yscale: float | None = 1,
    legend1_config: dict | None = None,
    legend1_kw: dict | None = None,
    handles1_kw: dict | None = None,
    legend2_config: dict | None = None,
    legend2_kw: dict | None = None,
    handles2_kw: dict | None = None,
    curve: bool = True,
    curve_kw: dict | None = None,
    curve_sort: bool | str | None = True,
    sort_curve: bool | str | None = None,
    smooth: bool = False,
    change_marker: bool = False,
    xlim: float | None = None,
    ylim: float | None = None,
    filter_zeros: tuple = (False, "xy"),
    x_mapping: dict | None = None,
    y_mapping: dict | None = None,
    dpi: int = 100,
    figsize: tuple = (20, 15),
    annotate: bool = False,
    annotate_shown_only: bool = False,
    annotate_kw: dict | None = None,
    plot_kw: dict | None = None,
    title_kw: dict | None = None,
    xlabel_kw: dict | None = None,
    ylabel_kw: dict | None = None,
    xticks_kw: dict | None = None,
    yticks_kw: dict | None = None,
    grid_kw: dict = {},
    cmap: str | None = "viridis",
    c_var: str | None = None,
    cscale: float | None = 1,
    colorbar: bool = False,
    cbar: bool | None = None,
    cbar_label: str | None = None,
    clim: tuple[float, float] | None = None,
    cbar_kw: dict | None = None,
    cbarlabel_kw: dict | None = None,
    cbarticks_kw: dict | None = None,
    xerror: str | float | int | None = None,
    yerror: str | float | int | None = None,
    verbose: bool = True,
    ):
    """
    Plot statistical relationship y = f(x) across simulations.
    
    Parameters
    ----------
    csvdata : dict
        Structured dictionary containing simulation datasets:
        {'sim1': {'var1': list | np.ndarray, ...}, ...}
    x_var : str
        Variable name for the x-axis in csvdata.
    y_var : str
        Variable name for the y-axis in csvdata.
    xlabel : str
        Label of the x-axis.
    ylabel : str
        Label of the y-axis.
    title : str
        Figure title.
    cmap : str
        Colormap name (e.g. 'viridis', 'plasma', 'berlin').
    fig : Figure, optional
        Matplotlib Figure object to plot on. If None, a new figure is created.
    ax : Axes, optional
        Matplotlib Axes object to plot on. If None, a new axis is created.
    xscale : float, optional, default 1.0
        Multiplicative scaling factor applied to x values.
    yscale : float, optional, default 1.0
        Multiplicative scaling factor applied to y values.
    legend1_config : dict, optional
        Group configuration dictionary mapping key substrings to curve/marker styles:
        {key_substring: {'label': str, 'val': float | int, 'linestyle': str, 'color': str, 'markercolor': str}}
    legend1_kw : dict, optional
        Keyword arguments passed to ax.legend for legend1 (e.g. title, loc, fontsize).
    handles1_kw : dict, optional
        Keyword arguments for legend1 Line2D handles (e.g. markersize, color, markercolor, markerfacecolor, markeredgecolor).
    legend2_config : dict, optional
        Color configuration dictionary mapping key substrings to colors/values:
        {key_substring: {'label': str, 'val': float}}
    legend2_kw : dict, optional
        Keyword arguments passed to ax.legend for legend2 (e.g. title, loc, fontsize).
    handles2_kw : dict, optional
        Keyword arguments for legend2 Line2D handles.
    curve : bool, optional, default True
        If True, links markers belonging to each legend1_config group with a curve/line.
    curve_kw : dict, optional
        Keyword arguments passed to ax.plot for the curves (e.g. linewidth, alpha, color, zorder).
    curve_sort : bool | str | callable, optional, default True
        Controls the ordering of points along each curve:
        - True or 'x' (default): sorts points by ascending x coordinate.
        - False, 'order', or 'none': links points in the order they appear in csvdata (e.g. sim 1 -> 2 -> 3).
        - 'y': sorts points by ascending y coordinate.
        - str (variable name): sorts points by that variable in csvdata.
        - callable: custom sort key function applied to simulation names.
    sort_curve : bool | str | callable, optional
        Alias for curve_sort.
    smooth : bool, optional, default False
        If True, uses monotonic cubic spline interpolation (PchipInterpolator) to draw smooth curves.
    change_marker : bool, optional, default False
        If True, changes the marker shape for each legend1_config group instead of keeping a uniform marker.
    xlim : tuple(float, float), optional
        Limits of the x-axis.
    ylim : tuple(float, float), optional
        Limits of the y-axis.
    filter_zeros : tuple, optional, default (False, "xy")
        Tuple (apply_filter, 'x'|'y'|'xy'|'c') indicating whether to mask out zero and NaN values.
    x_mapping : dict, optional
        Mapping dictionary for categorical x values to numeric positions.
    y_mapping : dict, optional
        Mapping dictionary for categorical y values to numeric positions.
    dpi : int, optional, default 100
        Figure DPI resolution.
    figsize : tuple(float, float), optional, default (20, 15)
        Figure size in inches.
    annotate : bool, optional, default False
        If True, displays the simulation index next to each point.
    annotate_shown_only : bool, optional, default False
        If True, scatter plot numbers count only shown/plotted simulations (consecutive: 0, 1, 2, ...),
        ignoring skipped/unshown simulations.
        If False (default), numbers reflect global simulation indices in csvdata (can have jumps like 35 -> 43).
    annotate_kw : dict, optional
        Keyword arguments passed to ax.annotate.
    mean : bool, optional, default False
        If True, computes the temporal mean for each simulation and plots
        the 99% confidence interval as error bars.
    plot_kw : dict, optional
        Keyword arguments passed to ax.errorbar (mean=True) or ax.scatter (mean=False).
    title_kw : dict, optional
        Keyword arguments passed to ax.set_title.
    xlabel_kw : dict, optional
        Keyword arguments passed to ax.set_xlabel.
    ylabel_kw : dict, optional
        Keyword arguments passed to ax.set_ylabel.
    xticks_kw : dict, optional
        Keyword arguments passed to ax.tick_params('x').
    yticks_kw : dict, optional
        Keyword arguments passed to ax.tick_params('y').
    grid_kw : dict, optional
        Keyword arguments passed to ax.grid.
    c_var : str, optional
        Variable name in csvdata used to color markers (e.g. 'Lorg').
    cscale : float, optional, default 1.0
        Multiplicative scaling factor for c_var color values.
    colorbar / cbar : bool, optional, default False
        If True, renders a colorbar instead of discrete legend2 handles.
    cbar_label : str, optional
        Label for the colorbar. Defaults to c_var if not specified.
    clim : tuple(float, float), optional
        Explicit (vmin, vmax) normalization limits for the colormap.
    cbar_kw : dict, optional
        Keyword arguments passed to fig.colorbar.
    cbarlabel_kw : dict, optional
        Keyword arguments passed to cbar.set_label.
    cbarticks_kw : dict, optional
        Keyword arguments passed to cbar.ax.tick_params (e.g. labelsize, rotation).
    xerror : str, optional
        Variable name in csvdata used for custom x error bar values.
    yerror : str, optional
        Variable name in csvdata used for custom y error bar values.
    verbose : bool, optional, default True
        If True, prints simulation details and warnings during execution.

    Returns
    -------
    tuple
        (fig, ax, cbar) if colorbar is True, otherwise (fig, ax).
    """
    # =========================
    #      VALIDATION & kw HANDLING 
    # =========================
    util.check_type(csvdata, dict, "csvdata")
    util.check_type(x_var, str, "x_var")
    util.check_type(y_var, str, "y_var")
    if legend1_config is not None:
        util.check_type(legend1_config, dict, "legend1_config")
    if legend2_config is not None:
        util.check_type(legend2_config, dict, "legend2_config")

    use_colorbar = colorbar or (cbar is True)
    xscale = 1.0 if xscale is None else xscale
    yscale = 1.0 if yscale is None else yscale
    cscale = 1.0 if cscale is None else cscale

    if mean:
        plot_kw = {
            "fmt": "o", "markersize": 10,
            "color": "r", "alpha": 1, 
            **(plot_kw or {})
        }
    else:
        plot_kw = {
            "marker": "o", "s": 10,
            "color": "r", "alpha": 1,
            **(plot_kw or {})
        }
    annotate_kw = {
        "fontsize": 8, "xytext": (5, 5), "textcoords": "offset points",
        **(annotate_kw or {})
    }
    user_handles1_kw = dict(handles1_kw) if handles1_kw is not None else {}
    handles1_kw = dict(handles1_kw or {})
    curve_kw = {
        "linewidth": 2,
        "alpha": 0.8,
        "zorder": 1.5,
        **(curve_kw or {})
    }
    if sort_curve is not None:
        curve_sort = sort_curve
    if "sort" in curve_kw:
        curve_sort = curve_kw.get("sort")
    default_linestyles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 5))]
    handles2_kw = dict(handles2_kw or {})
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
    cbar_kw = {
        "pad": 0.02, "fraction": 0.046,
        **(cbar_kw or {})
    }
    cbarlabel_kw = {
        "fontsize": 15,
        **(cbarlabel_kw or {})
    }
    cbarticks_kw = {
        "labelsize": 15, "rotation": 0,
        **(cbarticks_kw or {})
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
        def is_numeric_list(lst):
            try:
                np.array(lst, dtype=float)
                return True
            except Exception:
                return False
        
        x_all_labels, y_all_labels = [], []
        x_is_numeric = y_is_numeric = True

        for dic in csvdata.values():
            if x_var in dic:
                x_is_numeric = is_numeric_list(dic[x_var])
                if not x_is_numeric:
                    x_all_labels += list(map(str, dic[x_var]))
            if y_var in dic:
                y_is_numeric = is_numeric_list(dic[y_var])
                if not y_is_numeric:
                    y_all_labels += list(map(str, dic[y_var]))

        x_unique = None if x_is_numeric else list(dict.fromkeys(x_all_labels))
        y_unique = None if y_is_numeric else list(dict.fromkeys(y_all_labels))
        x_mapping = None if x_is_numeric else (x_mapping or {lab: i for i, lab in enumerate(x_unique)})
        y_mapping = None if y_is_numeric else (y_mapping or {lab: i for i, lab in enumerate(y_unique)})

        # =========================
        #   COLORMAP NORMALIZATION
        # =========================
        cmap_obj = plt.get_cmap(cmap)

        if clim is not None:
            cmap_norm = Normalize(vmin=clim[0], vmax=clim[1])
        elif c_var is not None:
            c_vals_list = []
            for dic in csvdata.values():
                if c_var in dic:
                    raw = dic[c_var]
                    if isinstance(raw, str):
                        raw = [raw]
                    try:
                        arr = np.array(raw, dtype=float)
                        arr = arr[~np.isnan(arr) & ~np.isinf(arr)]
                        if filter_zeros[0] is True and "c" in str(filter_zeros[1]):
                            arr = arr[arr != 0]
                        if mean and len(arr) > 0:
                            c_vals_list.append(np.mean(arr) * cscale)
                        elif len(arr) > 0:
                            c_vals_list.extend(arr * cscale)
                    except Exception:
                        pass
            if len(c_vals_list) > 0:
                cmin, cmax = float(min(c_vals_list)), float(max(c_vals_list))
                if cmin == cmax:
                    cmax = cmin + 1.0
                cmap_norm = Normalize(vmin=cmin, vmax=cmax)
            else:
                cmap_norm = None
        elif legend2_config:
            try:
                cmap_vals = [cfg["val"] * cscale for cfg in legend2_config.values() if "val" in cfg]
                if len(cmap_vals) > 0:
                    cmin, cmax = float(min(cmap_vals)), float(max(cmap_vals))
                    if cmin == cmax:
                        cmax = cmin + 1.0
                    cmap_norm = Normalize(vmin=cmin, vmax=cmax)
                else:
                    cmap_norm = None
            except Exception:
                cmap_norm = None
        else:
            cmap_norm = None
        
        # =========================
        #      LOOP ON EACH SIM    
        # =========================
        legend1_config = legend1_config or {}
        legend2_config = legend2_config or {}
        
        legend1_handles = {}
        legend2_handles = {}
        legend1_groups = {}
        legend1_matched = {}
        legend2_info = {}
        i = -1
        shown_i = -1
        for key, dic in csvdata.items():
            i += 1
            plot_kw_sim = dict(plot_kw)

            # =========================
            #          LEGEND1
            # =========================
            legend1_print = ""
            legend1_label = None
            if legend1_config:
                for k1, v1 in legend1_config.items():
                    if k1 in key:
                        legend1_label = v1.get("label")
                        if change_marker:
                            marker = v1.get("marker", "o")
                            if mean:
                                plot_kw_sim["fmt"] = marker
                            else:
                                plot_kw_sim["marker"] = marker
                        else:
                            common_marker = user_handles1_kw.get("marker") or plot_kw.get("fmt" if mean else "marker", "o")
                            if mean:
                                plot_kw_sim["fmt"] = common_marker
                            else:
                                plot_kw_sim["marker"] = common_marker

                        g_keys = list(legend1_config.keys())
                        g_idx = g_keys.index(k1) if k1 in g_keys else len(legend1_groups)
                        g_ls = curve_kw.get("linestyle") or v1.get("linestyle", default_linestyles[g_idx % len(default_linestyles)])

                        if legend1_label not in legend1_matched:
                            legend1_matched[legend1_label] = (v1, g_ls)

                        legend1_print = f"\t{v1.get('val')}"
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
                # Skip only if legend2_config exists but no match found and c_var is not used
                if legend2_label is None and c_var is None:
                    continue

            # =========================
            #     DETERMINE COLOR
            # =========================
            sim_cval = None
            if c_var is not None and c_var in dic:
                c_raw = dic[c_var]
                if isinstance(c_raw, str):
                    c_raw = [c_raw]
                try:
                    c_arr = np.array(c_raw, dtype=float)
                    c_arr = c_arr[~np.isnan(c_arr) & ~np.isinf(c_arr)]
                    if filter_zeros[0] is True and "c" in str(filter_zeros[1]):
                        c_arr = c_arr[c_arr != 0]
                    # if len(c_arr) > 1 and verbose:
                    #     if mean:
                    #         print(f"\t[Warning] '{c_var}' has {len(c_arr)} values (dim time) for sim '{key}'. Averaging to {np.mean(c_arr):.3f}.")
                    #     else:
                    #         print(f"\t[Warning] '{c_var}' has {len(c_arr)} values (dim time) for sim '{key}'.")
                    if len(c_arr) > 0:
                        sim_cval = np.mean(c_arr) * cscale if mean else (c_arr * cscale)
                except Exception:
                    pass
            elif legend2_val is not None:
                sim_cval = legend2_val * cscale

            sim_color = None
            if cmap_norm is not None and sim_cval is not None:
                if mean or np.isscalar(sim_cval):
                    sim_color = cmap_obj(cmap_norm(sim_cval))
                    plot_kw_sim["color"] = sim_color

            if legend2_label is not None and legend2_label not in legend2_info:
                legend2_info[legend2_label] = (v2, sim_color)

            # =========================
            #      DATA EXTRACTION     
            # =========================
            if x_var not in dic:
                if verbose and not annotate_shown_only:
                    print(f"Simu {i:>2d}: {key:<60}\tSKIP ({x_var} not found)")
                continue
            if y_var not in dic:
                if verbose and not annotate_shown_only:
                    print(f"Simu {i:>2d}: {key:<60}\tSKIP ({y_var} not found)")
                continue
            if c_var is not None and c_var not in dic and legend2_config is None:
                if verbose and not annotate_shown_only:
                    print(f"Simu {i:>2d}: {key:<60}\tSKIP ({c_var} not found)")
                continue
            
            if verbose and not annotate_shown_only:
                c_info = f"\t{c_var} = {sim_cval:.2f}" if (c_var and sim_cval is not None and np.isscalar(sim_cval)) else ""
                print(f"Simu {i:>2d}: {key:<60} {legend1_print}{legend2_print}{c_info}")

            x_raw = dic[x_var]
            y_raw = dic[y_var]
            
            if np.ndim(x_raw) == 0 or isinstance(x_raw, str):
                x_raw = [x_raw]
            if np.ndim(y_raw) == 0 or isinstance(y_raw, str):
                y_raw = [y_raw]
            
            def is_nan_like(v):
                if v is None:
                    return True
                if isinstance(v, float) and np.isnan(v):
                    return True
                if isinstance(v, str) and v.lower() in ("nan", "none", ""):
                    return True
                return False
            
            def is_inf_like(v):
                if isinstance(v, float) and np.isinf(v):
                    return True
                if isinstance(v, str) and v.strip().lower() in ('inf', '-inf', '+inf'):
                    return True
                return False
            
            # Ignore NaN or inf
            if mean or (len(x_raw) != len(y_raw)):
                x_raw = [v for v in x_raw if not (is_nan_like(v) or is_inf_like(v))]
                y_raw = [v for v in y_raw if not (is_nan_like(v) or is_inf_like(v))]
            else:
                mask_valid = np.array([
                    not (is_nan_like(xv) or is_nan_like(yv)
                         or is_inf_like(xv) or is_inf_like(yv))
                    for xv, yv in zip(x_raw, y_raw)
                ])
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
                if mean or (len(x) != len(y)):
                    if "x" in str(filter_zeros[1]):
                        x = x[x != 0]
                    if "y" in str(filter_zeros[1]):
                        y = y[y != 0]
                else:
                    if filter_zeros[1] == "x":
                        mask0 = (x != 0)
                    elif filter_zeros[1] == "y":
                        mask0 = (y != 0)
                    else:
                        mask0 = ((x != 0) & (y != 0))
                    x = x[mask0]
                    y = y[mask0]
            
            if len(x) == 0 or len(y) == 0:
                if not annotate_shown_only:
                    print(f"Skip Simu {i} : All values = 0 or NaN")
                continue

            shown_i += 1
            if verbose and annotate_shown_only:
                c_info = f"\t{c_var} = {sim_cval:.2f}" if (c_var and sim_cval is not None and np.isscalar(sim_cval)) else ""
                print(f"Simu {shown_i:>2d}: {key:<60} {legend1_print}{legend2_print}{c_info}")

            # =========================
            #          AVERAGE         
            # =========================
            if mean:
                xmean = np.mean(x)
                ymean = np.mean(y)

                # --- X ERROR ---
                if isinstance(xerror, (int, float, np.number)):
                    xsem = float(xerror)
                elif xerror is not None and xerror in dic:
                    xerr_raw = dic[xerror]
                    if isinstance(xerr_raw, (list, tuple, np.ndarray)):
                        arr = np.array(xerr_raw, dtype=float)
                        arr = arr[~np.isnan(arr) & ~np.isinf(arr)]
                        if len(arr) == 0:
                            xsem = 0.0
                        elif len(arr) == 1:
                            xsem = float(arr[0])
                        else:
                            xsem = float(np.mean(arr))
                    else:
                        try:
                            xsem = float(xerr_raw)
                        except Exception:
                            xsem = 0.0
                else:
                    if len(x) > 1:
                        xstd = np.std(x, ddof=1)
                        xsem = 2.576 * xstd / np.sqrt(len(x))
                    else:
                        xstd = 0.0
                        xsem = 0.0

                # --- Y ERROR ---
                if isinstance(yerror, (int, float, np.number)):
                    ysem = float(yerror)
                elif yerror is not None and yerror in dic:
                    yerr_raw = dic[yerror]
                    if isinstance(yerr_raw, (list, tuple, np.ndarray)):
                        arr = np.array(yerr_raw, dtype=float)
                        arr = arr[~np.isnan(arr) & ~np.isinf(arr)]
                        if len(arr) == 0:
                            ysem = 0.0
                        elif len(arr) == 1:
                            ysem = float(arr[0])
                        else:
                            ysem = float(np.mean(arr))
                    else:
                        try:
                            ysem = float(yerr_raw)
                        except Exception:
                            ysem = 0.0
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
                ax.errorbar(X, Y, xerr=Xerr, yerr=Yerr, zorder=curve_kw.get("zorder", 1.5) + 1.5, **plot_kw_sim)
                if annotate:
                    sim_number = shown_i if annotate_shown_only else i
                    ax.annotate(str(sim_number), xy=(X, Y), **annotate_kw)

                if curve and (legend1_label is not None):
                    if legend1_label not in legend1_groups:
                        legend1_groups[legend1_label] = {
                            "x": [],
                            "y": [],
                            "colors": [],
                            "keys": [],
                            "sort_vals": [],
                            "linestyle": g_ls,
                            "v1": v1,
                        }
                    legend1_groups[legend1_label]["x"].append(float(X))
                    legend1_groups[legend1_label]["y"].append(float(Y))
                    legend1_groups[legend1_label]["colors"].append(plot_kw_sim.get("color"))
                    legend1_groups[legend1_label]["keys"].append(key)
                    if isinstance(curve_sort, str) and curve_sort in dic:
                        val = dic[curve_sort]
                        legend1_groups[legend1_label]["sort_vals"].append(
                            float(np.mean(val)) if hasattr(val, "__len__") else float(val)
                        )
            else:
                X = xscale*x
                Y = yscale*y
                if c_var is not None and c_var in dic and not np.isscalar(sim_cval) and mask_valid is not None:
                    c_arr = np.array(dic[c_var], dtype=float)
                    if len(c_arr) == len(mask_valid):
                        c_for_scatter = c_arr[mask_valid]
                        if filter_zeros[0] is True and mask0 is not None:
                            c_for_scatter = c_for_scatter[mask0]
                        c_for_scatter = c_for_scatter * cscale
                        scatter_kw = {k: v for k, v in plot_kw_sim.items() if k != "color"}
                        ax.scatter(x=X, y=Y, c=c_for_scatter, cmap=cmap_obj, norm=cmap_norm, zorder=curve_kw.get("zorder", 1.5) + 1.5, **scatter_kw)
                    else:
                        ax.scatter(x=X, y=Y, zorder=curve_kw.get("zorder", 1.5) + 1.5, **plot_kw_sim)
                else:
                    ax.scatter(x=X, y=Y, zorder=curve_kw.get("zorder", 1.5) + 1.5, **plot_kw_sim)

        def _get_curve_color(v1_cfg=None, colors=None):
            if "color" in curve_kw:
                return curve_kw["color"]
            if v1_cfg and "color" in v1_cfg:
                return v1_cfg["color"]
            if colors:
                c_set = set(colors)
                if len(c_set) == 1 and list(c_set)[0] is not None:
                    return list(c_set)[0]
            if user_handles1_kw.get("color") and user_handles1_kw.get("color") != "black":
                return user_handles1_kw.get("color")
            return "black"

        # =========================
        #        DRAW CURVES
        # =========================
        if curve and len(legend1_groups) > 0:
            for grp_label, grp_data in legend1_groups.items():
                xs = np.array(grp_data["x"], dtype=float)
                ys = np.array(grp_data["y"], dtype=float)
                valid_m = np.isfinite(xs) & np.isfinite(ys)
                xs, ys = xs[valid_m], ys[valid_m]
                if len(xs) >= 2:
                    # Determine point order along curve
                    if curve_sort is True or curve_sort == "x":
                        sort_idx = np.argsort(xs)
                        xs_s, ys_s = xs[sort_idx], ys[sort_idx]
                    elif curve_sort == "y":
                        sort_idx = np.argsort(ys)
                        xs_s, ys_s = xs[sort_idx], ys[sort_idx]
                    elif (isinstance(curve_sort, str)
                          and len(grp_data.get("sort_vals", [])) == len(grp_data["x"])):
                        sort_vals = np.array(grp_data["sort_vals"], dtype=float)[valid_m]
                        sort_idx = np.argsort(sort_vals)
                        xs_s, ys_s = xs[sort_idx], ys[sort_idx]
                    elif callable(curve_sort):
                        keys = np.array(grp_data["keys"])[valid_m]
                        sort_idx = np.argsort([curve_sort(k) for k in keys])
                        xs_s, ys_s = xs[sort_idx], ys[sort_idx]
                    else:
                        # Keep insertion/simulation order (e.g. 1 -> 2 -> 3)
                        xs_s, ys_s = xs, ys

                    v1 = grp_data["v1"]
                    g_ls = grp_data["linestyle"]
                    line_c = _get_curve_color(v1, grp_data["colors"])

                    c_kw = {
                        "color": line_c,
                        "linestyle": g_ls,
                        "linewidth": curve_kw.get("linewidth", 2),
                        "alpha": curve_kw.get("alpha", 0.8),
                        "zorder": curve_kw.get("zorder", 1.5),
                        **{k: v for k, v in curve_kw.items() if k not in ("color", "linewidth", "alpha", "zorder", "linestyle", "sort")}
                    }

                    if smooth:
                        try:
                            if curve_sort is True or curve_sort == "x":
                                from scipy.interpolate import PchipInterpolator
                                unique_x, inv_idx = np.unique(xs_s, return_inverse=True)
                                if len(unique_x) >= 3:
                                    avg_y = np.array([ys_s[inv_idx == u].mean() for u in range(len(unique_x))])
                                    interp = PchipInterpolator(unique_x, avg_y)
                                    x_dense = np.linspace(unique_x.min(), unique_x.max(), 200)
                                    y_dense = interp(x_dense)
                                    ax.plot(x_dense, y_dense, **c_kw)
                                else:
                                    ax.plot(xs_s, ys_s, **c_kw)
                            else:
                                from scipy.interpolate import splprep, splev
                                coords = np.column_stack((xs_s, ys_s))
                                diffs = np.diff(coords, axis=0)
                                non_zero = np.any(diffs != 0, axis=1)
                                keep_idx = np.concatenate(([True], non_zero))
                                xs_clean = xs_s[keep_idx]
                                ys_clean = ys_s[keep_idx]
                                if len(xs_clean) >= 3:
                                    k = min(3, len(xs_clean) - 1)
                                    tck, u = splprep([xs_clean, ys_clean], s=0, k=k)
                                    u_dense = np.linspace(0, 1, 200)
                                    x_dense, y_dense = splev(u_dense, tck)
                                    ax.plot(x_dense, y_dense, **c_kw)
                                else:
                                    ax.plot(xs_s, ys_s, **c_kw)
                        except Exception:
                            ax.plot(xs_s, ys_s, **c_kw)
                    else:
                        ax.plot(xs_s, ys_s, **c_kw)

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
        #         COLORBAR
        # =========================
        cbar_obj = None
        if use_colorbar and cmap_norm is not None:
            sm = ScalarMappable(norm=cmap_norm, cmap=cmap_obj)
            sm.set_array([])
            cbar_obj = fig.colorbar(sm, ax=ax, **cbar_kw)

            # Colorbar ticks
            if cbarticks_kw:
                cbar_obj.ax.tick_params(**cbarticks_kw)

            # Colorbar label
            lbl = cbar_label if cbar_label is not None else (c_var if c_var is not None else "")
            if lbl:
                if cscale != 1.0 and cbar_label is None:
                    lbl += f" × {1/cscale:.0e}"
                cbar_obj.set_label(lbl, **cbarlabel_kw)

        # =========================
        #   BUILD LEGEND HANDLES
        # =========================
        if legend1_config and legend1_matched:
            for label, (v1, g_ls) in legend1_matched.items():
                h_kw = dict(handles1_kw)

                # Determine marker
                if change_marker:
                    m = v1.get("marker", "o")
                else:
                    m = user_handles1_kw.get("marker") or plot_kw.get("fmt" if mean else "marker", "o")
                h_kw["marker"] = m
                h_kw.setdefault("markersize", 8)

                if curve:
                    colors_list = legend1_groups.get(label, {}).get("colors", [])
                    line_color = _get_curve_color(v1, colors_list)
                    h_kw.setdefault("linestyle", g_ls)
                    h_kw.setdefault("linewidth", curve_kw.get("linewidth", 2))
                    h_kw["color"] = line_color

                    marker_c = (
                        v1.get("markercolor")
                        or v1.get("marker_color")
                        or v1.get("markerfacecolor")
                        or user_handles1_kw.get("markercolor")
                        or user_handles1_kw.get("marker_color")
                        or user_handles1_kw.get("markerfacecolor")
                        or (user_handles1_kw.get("color") if ("color" in curve_kw or "color" in v1) else None)
                    )
                    if marker_c is not None:
                        h_kw.setdefault("markerfacecolor", marker_c)
                        h_kw.setdefault("markeredgecolor", v1.get("markeredgecolor") or user_handles1_kw.get("markeredgecolor") or marker_c)
                    elif "markerfacecolor" in v1 or "markeredgecolor" in v1:
                        if "markerfacecolor" in v1:
                            h_kw["markerfacecolor"] = v1["markerfacecolor"]
                        if "markeredgecolor" in v1:
                            h_kw["markeredgecolor"] = v1["markeredgecolor"]
                else:
                    h_kw.setdefault("linestyle", "None")
                    h_kw.setdefault("color", user_handles1_kw.get("color", "black"))

                h_kw.pop("markercolor", None)
                h_kw.pop("marker_color", None)
                legend1_handles[label] = Line2D([], [], label=f"{label}", **h_kw)

        if not use_colorbar and legend2_config and legend2_info:
            for label, (v2, c) in legend2_info.items():
                resolved_color = c or v2.get("color") or handles2_kw.get("color") or plot_kw.get("color", "r")
                h2_kw = {
                    "marker": "s",
                    "linestyle": "None",
                    "markersize": 8,
                    **handles2_kw,
                    "color": resolved_color,
                }
                legend2_handles[label] = Line2D([], [], label=f"{label}", **h2_kw)

        # =========================
        #         LEGEND kw
        # =========================
        if len(legend1_handles) > 0:
            if legend1_config:
                order1 = {
                    cfg["label"]: i for i, cfg in enumerate(legend1_config.values()) if "label" in cfg
                }
                sorted_handles1 = sorted(
                    legend1_handles.items(), key=lambda x: order1.get(x[0], 1e9)
                )
                handles_to_show = [h[1] for h in sorted_handles1]
            else:
                handles_to_show = list(legend1_handles.values())
            legend1 = ax.legend(
                handles=handles_to_show,
                **legend1_kw
            )
            ax.add_artist(legend1)

        if not use_colorbar and len(legend2_handles) > 0:
            order = {
                cfg["label"]: cfg.get("val", 1e9) for i, cfg in enumerate(legend2_config.values())
            }
            sorted_handles = sorted(
                legend2_handles.items(), key=lambda x: order.get(x[0], 1e9)
            )
            ax.legend(
                handles=[h[1] for h in sorted_handles],
                **legend2_kw
            )

        if use_colorbar:
            return fig, ax, cbar_obj
        return fig, ax, None
    except Exception:
        print(f"plot_stat failed\n{traceback.format_exc()}")
        return None, None, None


def stats_plot_dict(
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
    Plot relationship y = f(x) where x and y values are looked up from configuration dictionaries.
    
    Parameters
    ----------
    csvdata : dict
        Structured dictionary containing simulation datasets:
        {'sim1': {'var1': list, ...}, ...}
    title : str
        Figure title.
    cmap : str
        Colormap name.
    xconfig : dict
        Configuration dictionary for extracting numeric x values:
        {key_substring: {'val': float, 'label': str, ...}}
    xtitle : str
        X-axis label.
    yconfig : dict
        Configuration dictionary for extracting numeric y values:
        {key_substring: {'val': float, 'label': str, ...}}
    ytitle : str
        Y-axis label.
    legend_config : dict, optional
        Configuration dictionary for marker colors:
        {key_substring: {'val': float, 'label': str, ...}}
    legend_title : str, optional
        Title for the legend.
    legend_loc : str, optional, default "upper center"
        Location of the legend.
    alpha_legend : float, optional, default 0.3
        Transparency of the legend frame.
    alpha : float, optional, default 0.6
        Scatter marker transparency.
    xscale : float, optional, default 1.0
        Multiplicative scaling factor for x values.
    yscale : float, optional, default 1.0
        Multiplicative scaling factor for y values.
    xlim : tuple(float, float), optional
        Limits of the x-axis.
    ylim : tuple(float, float), optional
        Limits of the y-axis.
    annotate : bool, optional, default False
        If True, displays simulation index number beside each point.
    ticksrot : int, optional, default 0
        Rotation angle of x-axis tick labels.

    Returns
    -------
    Figure or None
        Matplotlib Figure object, or None if failed.
    """
    util.check_type(csvdata, dict, "csvdata")
    util.check_type(xconfig, dict, "xconfig")
    util.check_type(yconfig, dict, "yconfig")
    if legend_config is not None:
        util.check_type(legend_config, dict, "legend_config")
    try:
        legend_config = legend_config or {}
        legend_handles = {}

        cmap_obj = plt.get_cmap(cmap)

        if legend_config:
            try:
                cmap_vals = [cfg["val"] for cfg in legend_config.values()]
                cmap_norm = Normalize(vmin=min(cmap_vals), vmax=max(cmap_vals))
            except Exception:
                cmap_norm = None
        else:
            cmap_norm = None
        
        fig, ax = plt.subplots(1, 1, figsize=(7, 5))
        
        i = 0
        for key, dic in csvdata.items():
            xval = None
            for xkey, xdic in xconfig.items():
                if xkey in key:
                    xval = xdic.get("val")
                    break
            if xval is None:
                continue
            
            yval = None
            for ykey, ydic in yconfig.items():
                if ykey in key:
                    yval = ydic.get("val")
                    break
            if yval is None:
                continue
            
            legend_label = None
            legend_val = None
            if legend_config:
                for legend_key, legend_vals in legend_config.items():
                    if legend_key in key:
                        legend_label = legend_vals.get("label")
                        legend_val = legend_vals.get("val")
                        break
                if legend_label is None:
                    continue
            
            i += 1
            print(f"{i}: {key}\t{xval}\t{yval}")

            if cmap_norm is not None and legend_val is not None:
                color = cmap_obj(cmap_norm(legend_val))
            else:
                color = cmap_obj(0.5)
            
            x_plot = xscale * xval
            y_plot = yscale * yval
            ax.scatter(
                x_plot,
                y_plot,
                marker='o',
                color=color,
                alpha=alpha,
                linestyle='None'
            )
                
            if annotate:
                ax.annotate(str(i), xy=(x_plot, y_plot), fontsize=8,
                            textcoords="offset points", xytext=(1, 2))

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


def extract_category_data(
        csvdata: dict,
        var: str,
        legend_config: dict | None = None,
        categories: dict | None = None,
        mean: bool = True,
        filter_zeros: bool = True,
        verbose: bool = True,
        ldg_config: dict | None = None,
        squall_manual_config: dict | None = None,
        add_all: bool = False,
        ) -> tuple[dict[str, np.ndarray], dict]:
    """
    Extract and group data from csvdata dictionary by simulation category.

    Parameters
    ----------
    csvdata : dict
        Structured dictionary containing simulation datasets:
        {'sim1': {'var1': list, ...}, ...}
    var : str
        Variable name in csvdata to extract.
    legend_config / ldg_config / squall_manual_config : dict, optional
        Configuration dictionary mapping simulation keys to category labels.
    categories : dict, optional
        Dictionary specifying styling and labels for each category:
        {category_label: {'name': str, 'color': str, 'linestyle': str}}
        If None, categories are automatically inferred from legend_config.
    mean : bool, optional, default True
        If True, averages values per simulation before grouping.
    filter_zeros : bool, optional, default True
        If True, filters out zeros and NaNs.
    verbose : bool, optional, default True
        If True, prints simulation classification info.
    add_all : bool, optional, default False
        If True, adds an 'all' category containing pooled data across all simulations.

    Returns
    -------
    category_data : dict[str, np.ndarray]
        Concatenated 1D arrays for each category.
    categories : dict
        Category configuration dictionary.
    """
    util.check_type(csvdata, dict, "csvdata")
    util.check_type(var, str, "var")
    if categories is not None:
        util.check_type(categories, dict, "categories")
    config = squall_manual_config or ldg_config or legend_config or {}

    if categories is None:
        unique_labels = []
        for v in config.values():
            lbl = v.get("label") if isinstance(v, dict) else v
            if lbl is not None and lbl not in unique_labels:
                unique_labels.append(lbl)
        if not unique_labels:
            unique_labels = ["all"]
        cmap = plt.get_cmap("tab10" if len(unique_labels) <= 10 else "turbo")
        categories = {}
        for idx, lbl in enumerate(unique_labels):
            color = cmap(idx % 10) if len(unique_labels) <= 10 else cmap(idx / max(1, len(unique_labels) - 1))
            categories[lbl] = {
                "name": str(lbl),
                "color": color,
                "linestyle": "-",
            }

    if add_all and "all" not in categories:
        categories["all"] = {
            "name": "all",
            "color": "black",
            "linestyle": ":",
        }

    category_data = {label: [] for label in categories.keys()}

    for i, (key, dic) in enumerate(csvdata.items(), start=0):
        label = None
        if not config:
            if "all" in category_data:
                label = "all"
            elif len(category_data) == 1:
                label = next(iter(category_data.keys()))
        else:
            for k, v in config.items():
                if k in key:
                    label = v.get("label") if isinstance(v, dict) else v
                    break

        if var not in dic:
            continue
        x = np.array(dic[var], dtype=float)
        if filter_zeros:
            mask = ((x != 0) & ~np.isnan(x))
        else:
            mask = ~np.isnan(x)
        x = x[mask]

        if x.size == 0:
            if verbose:
                print(f"Simu {i:>2d}: {key:<50}\tfull NaN or zero values - skip")
            continue

        if mean:
            x = np.array([np.mean(x)])

        if label in category_data:
            category_data[label].append(x)
        else:
            label = "not in category : SKIP"

        if add_all and "all" in category_data and label != "all":
            category_data["all"].append(x)

        if verbose:
            print(f"Simu {i:>2d}: {key:<50}\t{label}")

    for label in category_data:
        if category_data[label]:
            category_data[label] = np.concatenate(category_data[label])
        else:
            category_data[label] = np.array([], dtype=float)

    return category_data, categories


def stats_pdf(
        csvdata: dict,
        var: str,
        legend_config: dict | None = None,
        categories: dict | None = None,
        mean: bool = True,
        filter_zeros: bool = True,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        xscale: str | None = None,
        yscale: str | None = None,
        log: bool | None = None,
        pdf_cdf_kw: dict | None = None,
        fig = None,
        ax = None,
        verbose: bool = True,
        ldg_config: dict | None = None,
        squall_manual_config: dict | None = None,
        alpha: float | None = None,
        title: str | None = None,
        xlabel: str | None = None,
        density: bool | None = None,
        cdf: bool | None = None,
        element: str | None = None,
        add_all: bool = False,
        **kwargs
        ):
    """
    Plots probability density functions (PDF) or CDF of a variable across simulations.

    Parameters
    ----------
    csvdata : dict
        Structured dictionary containing simulation datasets:
        {'sim1': {'var1': list, ...}, ...}
    var : str
        Variable name in csvdata to compute PDF/CDF for.
    legend_config / ldg_config / squall_manual_config : dict, optional
        Configuration dictionary mapping simulation keys to category labels.
    categories : dict, optional
        Dictionary specifying styling and labels for each category:
        {category_label: {'name': str, 'color': str, 'linestyle': str}}
        If None, automatically inferred from legend_config (or 'all' if no config).
    mean : bool, optional, default True
        If True, averages values per simulation before computing distribution.
    filter_zeros : bool, optional, default True
        If True, filters out zeros and NaNs.
    xlim : tuple(float, float), optional
        Limits of the x-axis.
    ylim : tuple(float, float), optional
        Limits of the y-axis.
    xscale : str, optional
        Scale for x-axis ('linear', 'log', 'symlog').
    yscale : str, optional
        Scale for y-axis ('linear', 'log', 'symlog').
    log : bool, optional
        If True, enables logarithmic scale on y-axis (equivalent to yscale='log').
    pdf_cdf_kw : dict, optional
        Keyword arguments for distribution styling:
        - hist_kw: dict forwarded to ax.hist (fill, bins, density, cumulative, linewidth, etc.)
        - title_kw: dict for ax.set_title (label, fontsize, etc.)
        - xlabel_kw: dict for ax.set_xlabel (xlabel, fontsize, labelpad, etc.)
        - ylabel_kw: dict for ax.set_ylabel (ylabel, fontsize, labelpad, etc.)
        - xticks_kw: dict for ax.tick_params('x', ...)
        - yticks_kw: dict for ax.tick_params('y', ...)
        - grid_kw: dict for ax.grid (...)
        - legend_kw: dict for ax.legend (...)
        - vline: float, optional vertical reference line
        - vline_kw: dict for ax.axvline (linestyle, linewidth, color, etc.)
    fig : Figure, optional
        Matplotlib Figure object.
    ax : Axes, optional
        Matplotlib Axes object.
    verbose : bool, optional, default True
        If True, prints simulation classification info.
    alpha : float, optional, default 0.6
        Histogram transparency override.
    title : str, optional, default ""
        Figure title override.
    xlabel : str, optional, default ""
        X-axis label override.
    density : bool, optional, default True
        If True, normalizes histogram to form a probability density.
    cdf : bool, optional, default False
        If True, computes cumulative distribution function.
    element : str, optional, default "step"
        Histogram type ('step', 'stepfilled', 'bar').
    add_all : bool, optional, default False
        If True, adds an 'all' category containing pooled data across all simulations.

    Returns
    -------
    tuple
        (fig, ax, cbar) Matplotlib Figure, Axes, and colorbar (None).
    """
    util.check_type(csvdata, dict, "csvdata")
    util.check_type(var, str, "var")
    if categories is not None:
        util.check_type(categories, dict, "categories")
    category_data, categories = extract_category_data(
        csvdata=csvdata,
        var=var,
        legend_config=legend_config,
        categories=categories,
        mean=mean,
        filter_zeros=filter_zeros,
        verbose=verbose,
        ldg_config=ldg_config,
        squall_manual_config=squall_manual_config,
        add_all=add_all,
    )

    kw = dict(pdf_cdf_kw or {})

    # Hist styling with defaults
    hist_kw = {
        "fill": False,
        "bins": "auto",
        "density": True if density is None else density,
        "cumulative": False if cdf is None else cdf,
        "histtype": "step" if element is None else element,
        "alpha": 0.6 if alpha is None else alpha,
        "linewidth": 2,
        **(kw.get("hist_kw") or {})
    }
    if alpha is not None:
        hist_kw["alpha"] = alpha
    if density is not None:
        hist_kw["density"] = density
    if cdf is not None:
        hist_kw["cumulative"] = cdf
    if element is not None:
        hist_kw["histtype"] = element

    # Title & label styling
    title_kw = {"label": title or "", "fontsize": 30, **(kw.get("title_kw") or {})}
    if title:
        title_kw["label"] = title

    xlabel_kw = {"xlabel": xlabel or var, "fontsize": 20, **(kw.get("xlabel_kw") or {})}
    if xlabel:
        xlabel_kw["xlabel"] = xlabel

    ylabel_default = "Cumulative Distribution" if hist_kw.get("cumulative") else (
        "Normalized Distribution" if hist_kw.get("density") else "Distribution"
    )
    ylabel_kw = {"ylabel": ylabel_default, "fontsize": 20, **(kw.get("ylabel_kw") or {})}

    # Axes styling
    xticks_kw = {"labelsize": 15, **(kw.get("xticks_kw") or {})}
    yticks_kw = {"labelsize": 15, **(kw.get("yticks_kw") or {})}
    grid_kw = {"visible": True, "alpha": 0.4, **(kw.get("grid_kw") or {})}
    legend_kw = {"fontsize": 20, **(kw.get("legend_kw") or {})}

    vline = kw.get("vline")
    vline_kw = {"linestyle": "--", "linewidth": 2, "color": "black", **(kw.get("vline_kw") or {})}

    xscale = xscale or kw.get("xscale")
    yscale = yscale or kw.get("yscale")
    if log or kw.get("log"):
        yscale = yscale or "log"
    if yscale == "log":
        hist_kw["log"] = True

    xlim = xlim or kw.get("xlim")
    if xlim is None and ("xmin" in kwargs or "xmax" in kwargs):
        xlim = (kwargs.get("xmin"), kwargs.get("xmax"))

    ylim = ylim or kw.get("ylim")
    if ylim is None and ("ymin" in kwargs or "ymax" in kwargs):
        ylim = (kwargs.get("ymin"), kwargs.get("ymax"))

    figsize = kw.get("figsize", (20, 15))
    dpi = kw.get("dpi", 100)

    if fig is None and ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)

    has_data = False
    for label, cat_cfg in categories.items():
        vals = category_data.get(label, np.array([]))
        if vals.size < 1:
            continue
        has_data = True

        cat_h_kw = dict(hist_kw)
        cat_color = cat_cfg.get("color")
        if cat_color is not None:
            cat_h_kw["color"] = cat_color
            cat_h_kw["edgecolor"] = cat_color
        cat_h_kw["linestyle"] = cat_cfg.get("linestyle", "-")
        if "linewidth" in cat_cfg:
            cat_h_kw["linewidth"] = cat_cfg["linewidth"]
        if "alpha" in cat_cfg:
            cat_h_kw["alpha"] = cat_cfg["alpha"]

        if xscale == "log" and isinstance(cat_h_kw.get("bins"), int):
            vals_pos = vals[vals > 0]
            if vals_pos.size > 0:
                cat_h_kw["bins"] = np.logspace(
                    np.log10(vals_pos.min()),
                    np.log10(vals_pos.max()),
                    cat_h_kw["bins"]
                )

        if vals.size > 2:
            ax.hist(vals, label=cat_cfg.get("name", label), **cat_h_kw)
        else:
            ax.axvline(
                vals[0],
                color=cat_color,
                label=cat_cfg.get("name", label),
                linewidth=cat_h_kw.get("linewidth", 3)
            )

    if has_data:
        if vline is not None:
            ax.axvline(vline, **vline_kw)
        if legend_kw is not False:
            ax.legend(**legend_kw)
        if title_kw.get("label"):
            ax.set_title(**title_kw)
        if xlabel_kw.get("xlabel"):
            ax.set_xlabel(**xlabel_kw)
        if ylabel_kw.get("ylabel"):
            ax.set_ylabel(**ylabel_kw)
        if xticks_kw:
            ax.tick_params("x", **xticks_kw)
        if yticks_kw:
            ax.tick_params("y", **yticks_kw)
        if grid_kw:
            ax.grid(**grid_kw)
        if xscale is not None:
            ax.set_xscale(xscale)
        if yscale is not None:
            ax.set_yscale(yscale)
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)

    return fig, ax, None

