#%%
import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.colors as mcolors
import traceback
from collections import defaultdict
from PyConv import plots
pd.set_option('display.max_colwidth', None)


def _load_sim_csv(directory: str, csv_keywords: list):
    """
    Load all CSV in 'directory', return dict classified by 'variables'.
    
    Parameters
    ----------
    directory : str
        Path to the folder containing CSV datas
    
    csv_keyword : list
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
            print("No csv file in directory")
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

        # # Extract filename components
        # for word in csv_keywords:
        #     if word in fname:
        #         filepath = os.path.join(directory, fname)
        #         try:
        #             df = pd.read_csv(filepath, header=None) # Adds csv file
        #             key = f"{os.path.splitext(fname)[0]}" # Create correspongind key
        #             data_dict[key] = df # Adds dataframe and links it to the key
        #         except Exception as e:
        #             print(f"Erreur lors du chargement de {fname} : {e}")
        #         break   # To not match several variables at the same time

    return data_dict


def _group_sim_csv(csvdata: dict, csv_keywords: list):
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

    csv_keyword : list
        Keywords in csv filename (ex: "DENS", "Iorg", "UP"),
        Only read csv files containing at least one keyword.
    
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

    # # Each item = one csv output = one variable for one simulation
    # # Example full_key : 'Lorg_sim1'
    # for full_key, df in csvdata.items():
        
    #     # Example word : 'Lorg'
    #     for word in csv_keywords:
    #         match = re.match(word, full_key)
            
    #         if match: # If word in full_key
    #             sim_name = full_key[match.end():]
    #             # Load variables
    #             # Example variables : 'Lorg_updraft'
    #             first_col = df.columns[0]
    #             for _, row in df.iterrows():
    #                 var_name = row[first_col]
    #                 vals = row.iloc[1:].tolist()
    #                 grouped[sim_name][var_name] = vals
    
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
                    grouped[sim_name][var_name] = vals

    grouped_sorted = dict(sorted(grouped.items()))

    return grouped_sorted


def _stats_plot_R(
    csvdata: dict,
    x1_var: str,
    y_var: str,
    xlabel: str,
    ylabel: str,
    title: str,
    cmap: str,
    alpha: float | None=0.6,
    xscale: float | None=1,
    yscale: float | None=1,
    x2_var : str | None=None,
    legend1_title: str | None=None,
    legend1_config: dict | None=None,
    loc1: str="upper center",
    legend2_title: str | None=None,
    legend2_config: dict | None=None,
    loc2: str="lower right",
    xlim = None,
    ylim = None,
    annotate = False,
    ticksrot = 0,
    mean = False,
    filter_zeros = False,
    maskx = True,
    invertaxis = False,
    x1minusx2 = False,
    ):
    """
    - Plot y = f(x1) or y = f(x1/x2) if x2_var is not None.
    - Marker color = f(shear values from 'shear_config')
    - Marker type = f(subsidence from hPad_config)
    - Ignores zero values in x/y for statistics.
    - legend1 and legend2 are generic (user-defined meaning and titles).

    Parameters
    ----------
    csvdata : dict
        Structured dictionary with the following format:
        {
            'sim1': {
                'variable1': list,
                'variable2': list,
                ...
                },
            },
            'sim2': {
                'variable1': list,
                'variable2': list,
                ...
                },
            },
            ...
        }

    x1_var : str
        Name of the variable in the CSV file used for the first x-axis coordinate
        (e.g., "Lorg_updraft").

    x2_var : str
        Name of the variable in the CSV file used for the second x-axis coordinate
        (e.g., "Lorg_updraft").

    y_var : str
        Name of the variable in the CSV file used for the y-axis
        (e.g., "Lorg_updraft").

    xlabel : str
        Label of the x-axis.

    ylabel : str
        Label of the y-axis.

    title : str
        Figure title.

    cmap : str
        Colormap name.

    legend1_config : dict
        Configuration dictionary for the first legend with the following format:
        {
            <key1>: {   # str found in sim name (csvdata[sim name])
                "label": <str>,   # Name displayed in the legend
                "marker": <str>,  # Marker type
                "size": <float>   # Marker size
            },
            <key2>: {...},
            ...
        }

    legend2_config : dict
        Configuration dictionary for the second legend with the following format:
        {
            <key1>: {   # str related to shear found in sim name
                "label": <str>,       # Name displayed in the legend
                "val": <float>  # Numerical value used for the colormap
            },
            <key2>: {...},
            ...
        }

    legend1_title : str
        Title for the first legend (default: "Subsidence [hPa/d]").

    legend2_title : str
        Title for the second legend (default: "Shear [m/s/km]").

    alpha : float
        Plot transparency.

    xscale : float
        Multiplicative scaling factor applied to x values.
    
    yscale : float
        Multiplicative scaling factor applied to y values.

    xlim : tuple, optional
        Limits of the x-axis.

    ylim : tuple, optional
        Limits of the y-axis.

    annotate : bool
        If True, displays the full simulation name next to each corresponding point.

    ticksrot : int
        Rotation angle of the tick labels.

    mean : bool, default False
        If True, computes the average over all timesteps for each simulation
        (CSV file) and plots the 99% confidence interval as error bars.

    filter_zeros : bool, default False
        If maskx is True, plot x and y non zero values only.
    
    maskx : bool, default False
        If False plot y non zero values only.
    
    invertaxis : bool, default False
        If True plot x axis at y and y axis at x.
    
    x1minusx2 : bool, default False
        If True plot x1-x2 instead of x1/x2.
    """
    try:
        # Lists to hold handles and labels for each legend
        legend1_config = legend1_config or {}
        legend2_config = legend2_config or {}

        legend1_handles = {}
        legend2_handles = {}

        cmap_obj = plt.get_cmap(cmap)

        # Normalization based on legend2 numeric labels (if available)
        if legend2_config:
            try:
                cmap_vals = [cfg["val"] for cfg in legend2_config.values()]
                cmap_norm = mcolors.Normalize(vmin=min(cmap_vals), vmax=max(cmap_vals))
            except Exception:
                # si la structure n'est pas conforme, on n'utilise pas la normalisation
                cmap_norm = None
        else:
            cmap_norm = None

        fig, ax = plt.subplots(1, 1, figsize=(7, 5))

        # Loop on each simulation
        i = 0
        for key, dic in csvdata.items():
            # Default values when no legend config
            marker = "o"
            markersize = 6
            color = cmap_obj(0.5)  # Default color

            # ---- Find legend1 (marker) if config provided ----
            legend1_print = ""
            legend1_label = None
            if legend1_config:
                for k1, v1 in legend1_config.items():
                    if k1 in key:
                        legend1_label = v1.get("label")
                        marker = v1.get("marker", "o")
                        markersize = v1.get("size", 6)
                        legend1_print = f"\t{v1.get("val")}"
                        break
                # Skip only if legend1_config exists but no match found
                if legend1_label is None:
                    continue

            # ---- Find legend2 (color) if config provided ----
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
            
            i += 1
            print(f"Simu {i}\t{key}\t{legend1_print}{legend2_print}")
            
            if x2_var is None:
                if (x1_var not in csvdata[key] 
                    or y_var not in csvdata[key]):
                    print(f"\t{x1_var} or {y_var} not found, skip")
                    continue    # Skip if variable not in csvdata[key]

                x_vals = csvdata[key][x1_var]
                y_vals = csvdata[key][y_var]
                x = np.array(x_vals, dtype=float)
                y = np.array(y_vals, dtype=float)
                
                # --- Ignore zeros ---
                if filter_zeros is True:
                    if maskx:
                        mask = (
                            (x != 0) &
                            (y != 0) &
                            ~np.isnan(x) &
                            ~np.isnan(y)
                        )
                        x = x[mask]
                        y = y[mask]
                    else:
                        mask = (
                            (y != 0) &
                            ~np.isnan(x) &
                            ~np.isnan(y)
                        )
                        x = x[mask]
                        y = y[mask]

                if len(x) == 0 or len(y) == 0:
                    print(f"Skip Simu {i} : All values = 0 or NaN")
                    continue
            else:
                if (x1_var not in csvdata[key]
                    or x2_var not in csvdata[key]
                    or y_var not in csvdata[key]):
                    print(f"\t{x1_var}, {x2_var} or {y_var} not found, skip")
                    continue    # Skip if variable not in csvdata[key]

                x1_vals = csvdata[key][x1_var]
                x2_vals = csvdata[key][x2_var]
                y_vals = csvdata[key][y_var]
                x1 = np.array(x1_vals, dtype=float)
                x2 = np.array(x2_vals, dtype=float)
                y = np.array(y_vals, dtype=float)

                # --- Ignore zeros ---
                if filter_zeros is True:
                    mask = (
                        (x1 != 0) &
                        (x2 != 0) &
                        (y != 0) &
                        ~np.isnan(x1) &
                        ~np.isnan(x2) &
                        ~np.isnan(y)
                    )
                    if x1minusx2:
                        x = x1[mask] - x2[mask]
                    else:
                        x = x1[mask] / x2[mask]
                    y = y[mask]
                else:
                    if x1minusx2:
                        x = x1 - x2
                    else:
                        x = x1 / x2
                    
                if len(x1) == 0 or len(y) == 0 or len(x2) == 0:
                    print(f"Skip Simu {i} : All values = 0 or NaN")
                    continue
                
            # Average
            if mean:
                xmean = np.mean(x)
                ymean = np.mean(y)
                if len(x) > 1:
                    xstd = np.std(x, ddof=1) # Standard deviation
                    xsem = 2.576 * xstd / np.sqrt(len(x)) # Confidence interval 99% : Standard error mean (SEM)
                else:
                    xstd = 0.0
                    xsem = 0.0
                if len(y) > 1:
                    ystd = np.std(y, ddof=1) # Standard deviation
                    ysem = 2.576 * ystd / np.sqrt(len(y)) # Confidence interval 99% : Standard error mean (SEM)
                else:
                    ystd = 0.0
                    ysem = 0.0
                
            # Choix de la couleur : normalisée si legend2_norm existe, sinon couleur par défaut
            if cmap_norm is not None and legend2_val is not None:
                color = cmap_obj(cmap_norm(legend2_val))
            else:
                # fallback : couleur fixe (on prend milieu de la colormap)
                color = cmap_obj(0.5)

            # --- Plot ---
            if mean:
                if invertaxis:
                    X = yscale*ymean
                    Y = xscale*xmean
                    Xerr = ysem*yscale
                    Yerr = xscale*xsem
                else:
                    X = xscale*xmean
                    Y = yscale*ymean
                    Xerr = xscale*xsem
                    Yerr = ysem
                ax.errorbar(
                    X, 
                    Y,
                    xerr=Xerr, 
                    yerr=Yerr,
                    fmt=marker,
                    markersize=markersize,
                    color=color, 
                    alpha=alpha,
                    elinewidth=1, 
                    capsize=2
                    )
                if annotate: # Show simulation index
                    ax.annotate(str(i),
                                xy=(X, Y),
                                fontsize=6,
                                textcoords="offset points",
                                xytext=(1, 2))
            else:
                if invertaxis:
                    X = xscale*x
                    Y = yscale*y
                else:
                    X = yscale*y
                    Y = xscale*x
                ax.plot(
                    X,
                    Y,
                    marker,
                    markersize=markersize,
                    color=color, 
                    alpha=alpha
                    )

            # Legend handles
            if legend1_config and (legend1_label is not None) and (legend1_label not in legend1_handles):
                legend1_handles[legend1_label] = mlines.Line2D(
                    [], [], color='black', marker=marker,
                    linestyle='None', markersize=markersize,
                    label=f"{legend1_label}"
                )
            if legend2_config and (legend2_label is not None) and (legend2_label not in legend2_handles):
                legend2_handles[legend2_label] = mlines.Line2D(
                    [], [], color=color, marker="s", linestyle='None',
                    markersize=6, label=f"{legend2_label}"
                )
        
        ax.tick_params("x", rotation=ticksrot)
        if xscale != 1.0:
            xlabel += f" × {1/xscale:.0e}"
        if yscale != 1.0:
            ylabel += f" × {1/yscale:.0e}"
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.grid()

        # --- Legends only if title is not None ---
        if legend1_title and len(legend1_handles) > 0:
            legend1 = ax.legend(
                handles=list(legend1_handles.values()),
                title=legend1_title,
                loc=loc1,
                fontsize=8,
                title_fontsize=8
            )
            ax.add_artist(legend1)

        if legend2_title and len(legend2_handles) > 0:
            sorted_handles = sorted(legend2_handles.items(), 
                                    key=lambda item: item[0])
            ax.legend(
                handles=[h[1] for h in sorted_handles],
                title=legend2_title,
                loc=loc2,
                fontsize=8,
                title_fontsize=8
            )

        # plt.show()
        return fig, ax
    except Exception:
        print(f"_plot_R failed\n{traceback.format_exc()}")
        return
    

def _stats_plot_dict(
        csvdata: dict,
        title: str,
        cmap: str,
        xconfig: dict,
        xtitle: str,
        yconfig: dict,
        ytitle: str,
        legend_config: dict | None=None,
        legend_title: str | None=None,
        alpha: float | None=0.6,
        xscale = 1.0,
        yscale = 1.0,
        xlim = None,
        ylim = None,
        annotate = False,
        ticksrot = 0):
    """
    - Plot y = f(shear)
    - Marker color = f(subsidence values from 'legend1_config')

    Parameters
    ----------
    csvdata : dict
        Structured dictionary with the following format:
        {
            'sim1': {
                'variable1': list,
                'variable2': list,
                ...
                },
            },
            'sim2': {
                'variable1': list,
                'variable2': list,
                ...
                },
            },
            ...
        }

    xconfig : dict 
        Configuration dictionary for the second legend with 
        the following format:
        {
            <key1>: {   # str related to shear found in sim name
                "label": <str>,       # Name displayed in the legend
                "val": <float>  # Numerical value
                ...},   # Other values are not used
            <key2>: {...},
            ...
        }
    
    xtitle : str
        X axis title.

    yconfig : dict 
        Configuration dictionary for the second legend with 
        the following format:
        {
            <key1>: {   # str found in sim name
                "label": <str>,       # Name displayed in the legend
                "val": <float>  # Numerical value
                ...},   # Other values are not used
            <key2>: {...},
            ...
        }
        
    ytitle : str
        Y axis title.

    title : str
        figure title
    
    cmap : str
        colormap
    
    legend_config : dict
        Configuration dictionary for the legend 
        with the following format:
        {
            <key1>: {   # str related to shear found in sim name
                "label": <str>,     # Name displayed in the legend
                "val": <float>      # Numerical value (used for cmap)
                ...},   # Other values are not used
            <key2>: {...},
            ...
        }

    legend_title : str
        Title for the first legend.
    
    alpha : float 
        plot transparency
    
    yscale : float
        multiplicative factor for x values
    
    xlim : tuple, optional
        Limits of the x-axis.

    ylim : tuple, optional
        Limits of the y-axis.

    annotate : bool
        If True shows sim full name next to each corresponding point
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
                cmap_norm = mcolors.Normalize(vmin=min(cmap_vals), vmax=max(cmap_vals))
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
                legend_handles[legend_label] = mlines.Line2D(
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
                loc="upper right",
                fontsize=8, 
                title_fontsize=8
                )
            ax.add_artist(legend)

        ax.grid()
        plt.show()
        
        return fig
    except Exception:
        print(f"_plot_dict failed\n{traceback.format_exc()}")
        return


def _stats_pdf_ldg(
        csvdata: dict,
        var: str,
        ldg_config: dict | None = None,
        alpha: float = 0.6,
        title: str = "",
        xlabel: str = "",
        density: bool = True,
        cdf: bool = True,
        element: str = "step",
        categories: dict | None = None,
        mean: bool = False,
        filter_zeros: bool = True,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        pdf_cdf_kw: dict | None = None,
        fig = None,
        ax = None,
        verbose: bool = True,
        squall_manual_config: dict | None = None,
        legend_config: dict | None = None,
        xmin: float | None = None,
        xmax: float | None = None,
        **kwargs):
    """
    Plots probability density functions (PDF) or CDF across simulations.
    Supports either dynamic `categories` dictionary or traditional `legend_config`.
    """
    config = squall_manual_config or ldg_config or legend_config or {}

    if categories is not None:
        category_data = {label: [] for label in categories.keys()}
        pdf_cdf_kw = pdf_cdf_kw or {}
        pdf_cdf_kw.setdefault("hist_kw", {})

        for i, (key, dic) in enumerate(csvdata.items(), start=0):
            label = None
            for k, v in config.items():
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
            pdf_cdf_kw["hist_kw"]["edgecolor"] = cat_cfg.get("color")
            pdf_cdf_kw["hist_kw"]["linestyle"] = cat_cfg.get("linestyle", "-")
            if data.flatten().size >= 1:
                if fig is None:
                    fig, ax = plots._pdf_cdf(
                        data=data,
                        label=cat_cfg.get("name", label),
                        title=title,
                        xlabel=xlabel,
                        density=density,
                        cdf=cdf,
                        element=element,
                        alpha=alpha,
                        **pdf_cdf_kw
                    )
                else:
                    fig, ax = plots._pdf_cdf(
                        data=data,
                        fig=fig,
                        ax=ax,
                        label=cat_cfg.get("name", label),
                        title=title,
                        xlabel=xlabel,
                        density=density,
                        cdf=cdf,
                        element=element,
                        alpha=alpha,
                        **pdf_cdf_kw
                    )
        
        if ax is not None:
            if xlim is not None:
                ax.set_xlim(xlim)
            if ylim is not None:
                ax.set_ylim(ylim)
        return fig, ax

    # Traditional popcorn/ldg/desag/doute mode
    ldg_rem = np.array([])
    ldg_des = np.array([])
    popcorn = np.array([])
    desag = np.array([])
    doute = np.array([])
    label = ""
    i = 0
    for key, dic in csvdata.items():
        label = None
        for k, v in config.items():
            if k in key:
                label = v.get("label")
                break
        x_vals = csvdata[key][var]
        x = np.array(x_vals, dtype=float)
        mask = ((x != 0) & ~np.isnan(x)) if filter_zeros else ~np.isnan(x)
        x = x[mask]
        if label == "popcorn":
            popcorn = np.concatenate((popcorn, x))
        elif label == "ldg remonte":
            ldg_rem = np.concatenate((ldg_rem, x))
        elif label == "ldg descend":
            ldg_des = np.concatenate((ldg_des, x))
        elif label == "desaggrégé":
            desag = np.concatenate((desag, x))
        elif label == "doute":
            doute = np.concatenate((doute, x))
            
        i += 1
        if verbose:
            print(f"Simu {i}\t{key}\t{label}")

    fig, ax = plots._pdf_cdf(
        data=popcorn,
        color="violet",
        density=density,
        cdf=cdf,
        element=element,
        alpha=alpha,
        label="popcorn",
        fig=fig,
        ax=ax,
    )
    fig, ax = plots._pdf_cdf(
        data=ldg_rem,
        fig=fig,
        ax=ax,
        color="teal",
        density=density,
        cdf=cdf,
        element=element,
        alpha=alpha,
        label="ldg remonte"
    )
    fig, ax = plots._pdf_cdf(
        data=ldg_des,
        fig=fig,
        ax=ax,
        color="green",
        density=density,
        cdf=cdf,
        element=element,
        alpha=alpha,
        label="ldg descend"
    )
    fig, ax = plots._pdf_cdf(
        data=desag,
        fig=fig,
        ax=ax,
        color="red",
        density=density,
        cdf=cdf,
        element=element,
        alpha=alpha,
        label="desag"
    )
    fig, ax = plots._pdf_cdf(
        data=doute,
        fig=fig,
        ax=ax,
        title=title,
        xlabel=xlabel,
        color="yellow",
        density=density,
        cdf=cdf,
        element=element,
        alpha=alpha,
        label="doute"
    )
    if ax is not None:
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
    return fig, ax


