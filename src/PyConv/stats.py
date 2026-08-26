import os
import re
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.axes import Axes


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
                    cmap_norm = None
            else:
                cmap_norm = None
                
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
            
            # Ignore NaN or inf
            mask_valid = np.array([
                not (_is_nan_like(xv) or _is_nan_like(yv)
                     or _is_inf_like(xv) or _is_inf_like(yv))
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
                if annotate:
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
        return fig, ax
    except Exception:
        print(f"_stats_plot_R failed\n{traceback.format_exc()}")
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
    """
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
            
            ax.scatter(
                xval,
                yval,
                marker='o',
                color=color,
                alpha=alpha,
                linestyle='None'
            )
                
            if annotate:
                ax.annotate(str(i), xy=(xval, yval), fontsize=8,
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


def _stats_pdf_ldg(
        csvdata: dict,
        var: str,
        legend_config: dict | None = None,
        categories: dict | None = None,
        mean: bool = True,
        filter_zeros: bool = True,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        pdf_cdf_kw: dict | None = None,
        fig = None,
        ax = None,
        verbose: bool = True,
        ldg_config: dict | None = None,
        squall_manual_config: dict | None = None,
        alpha: float = 0.6,
        title: str = "",
        xlabel: str = "",
        density: bool = True,
        cdf: bool = True,
        element: str = "step",
        **kwargs
        ):
    """
    Plots probability density functions (PDF) or CDF across simulations.
    Supports either dynamic `categories` dictionary or legacy `legend_config` / `squall_manual_config`.
    """
    from PyConv import plots

    config = squall_manual_config or ldg_config or legend_config or {}
    pdf_cdf_kw = pdf_cdf_kw or {}
    pdf_cdf_kw.setdefault("hist_kw", {})

    if categories is None:
        # Default standard categories if not provided
        categories = {
            "popcorn": {"name": "popcorn", "color": "violet", "linestyle": "-"},
            "ldg remonte": {"name": "ldg remonte", "color": "teal", "linestyle": "-"},
            "ldg descend": {"name": "ldg descend", "color": "green", "linestyle": "-"},
            "desag": {"name": "desag", "color": "red", "linestyle": "-"},
            "doute": {"name": "doute", "color": "yellow", "linestyle": "-"},
        }
    
    category_data = {label: [] for label in categories.keys()}
    
    for i, (key, dic) in enumerate(csvdata.items(), start=0):
        label = None
        for k, v in config.items():
            if k in key:
                label = v.get("label")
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
        
        if verbose:
            print(f"Simu {i:>2d}: {key:<50}\t{label}")
    
    for label, cat_cfg in categories.items():
        data = np.concatenate(category_data[label]) if category_data[label] else np.array([])
        cat_pdf_kw = dict(pdf_cdf_kw)
        cat_pdf_kw["hist_kw"] = dict(pdf_cdf_kw.get("hist_kw", {}))
        cat_pdf_kw["hist_kw"]["edgecolor"] = cat_cfg.get("color")
        cat_pdf_kw["hist_kw"]["linestyle"] = cat_cfg.get("linestyle", "-")
        if "color" in cat_cfg:
            cat_pdf_kw["hist_kw"]["color"] = cat_cfg["color"]
        if alpha is not None:
            cat_pdf_kw["hist_kw"]["alpha"] = alpha
        if density is not None:
            cat_pdf_kw["hist_kw"]["density"] = density
        if cdf is not None:
            cat_pdf_kw["hist_kw"]["cumulative"] = cdf
        if element is not None:
            cat_pdf_kw["hist_kw"]["histtype"] = element

        if data.flatten().size >= 1:
            if fig is None:
                fig, ax = plots._pdf_cdf(
                    data=data,
                    label=cat_cfg.get("name", label),
                    title_kw={"label": title} if title else None,
                    xlabel_kw={"xlabel": xlabel} if xlabel else None,
                    **cat_pdf_kw
                )
            else:
                fig, ax = plots._pdf_cdf(
                    data=data,
                    fig=fig,
                    ax=ax,
                    label=cat_cfg.get("name", label),
                    title_kw={"label": title} if title else None,
                    xlabel_kw={"xlabel": xlabel} if xlabel else None,
                    **cat_pdf_kw
                )
    
    if ax is not None:
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
    
    return fig, ax
