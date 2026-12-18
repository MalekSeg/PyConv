import time as timeit
import traceback
import numpy as np
import xarray as xr
import cloudmetrics
from scipy.ndimage import label
from PyConv import organization_indices, util


def iorg(
    mask: xr.DataArray | np.ndarray,
    periodic: bool = False,
    verbose: bool = True,
    dim_x: str | None = None,
    dim_y: str | None = None,
):
    """
    Compute the organization index I_org (Tompkins & Semie, 2017) using ``cloudmetrics``.

    Supports both single 2D fields ``(y, x)`` and N-D fields ``(time, y, x)`` with
    eager NumPy or lazy Dask backing.

    Parameters
    ----------
    mask : xr.DataArray or np.ndarray
        Binary mask of convective objects (2D or N-D with trailing spatial dims,
        or containing ``dim_x`` and ``dim_y`` when specified).
    periodic : bool, default False
        Set to True if the horizontal domain has periodic boundary conditions.
    verbose : bool, default True
        If True, print timing information.
    dim_x, dim_y : str, optional
        Names of the horizontal dimensions on ``mask``. If omitted, the last two
        dimensions of ``mask`` are used.

    Returns
    -------
    Iorg : xr.DataArray or float
        Organization index (float for 2D np.ndarray, xr.DataArray otherwise).
    """
    util.check_type(mask, (xr.DataArray, np.ndarray), "mask")
    util.check_type(periodic, (bool, np.bool_), "periodic")
    util.check_type(verbose, bool, "verbose")
    if (dim_x is None) != (dim_y is None):
        raise ValueError("Both 'dim_x' and 'dim_y' must be provided together.")
    if dim_x is not None and dim_y is not None:
        util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"))
        util.check_dataarray(mask, "mask", required_dims=[dim_y, dim_x])
    elif mask.ndim < 2:
        raise ValueError(f"Parameter 'mask' must have at least 2 dimensions, got {mask.ndim}.")

    try:
        if isinstance(mask, np.ndarray) and mask.ndim == 2:
            return float(cloudmetrics.mask.iorg_objects(mask=mask, periodic_domain=periodic))

        mask_da = xr.DataArray(mask) if isinstance(mask, np.ndarray) else mask

        show_timer = util.should_log_time(verbose, mask)
        if show_timer:
            start_time = timeit.time()
            print("Iorg...", end="\r")

        if dim_x is not None and dim_y is not None:
            # Preserve existing dimension order so apply_ufunc avoids unnecessary transposes
            core_dims = [dim_y, dim_x] if mask_da.dims.index(dim_y) < mask_da.dims.index(dim_x) else [dim_x, dim_y]
        else:
            core_dims = list(mask_da.dims[-2:])
        mask_ready = util.ensure_core_dim_unchunked(mask_da, core_dims)

        Iorg = xr.apply_ufunc(
            lambda m: float(cloudmetrics.mask.iorg_objects(mask=m, periodic_domain=periodic)),
            mask_ready,
            input_core_dims=[core_dims],
            output_core_dims=[[]],
            dask="parallelized",
            vectorize=True,
            output_dtypes=[float],
        )
        Iorg = Iorg.rename("Iorg").assign_attrs({"long_name": "Organization index", "units": ""})

        if show_timer:
            print(f"Iorg... Done\t({timeit.time() - start_time:.2f}s)")

        return Iorg
    except Exception:
        print("iorg failed")
        traceback.print_exc()
        return None


def _lorg_2d_kernel(
    m_2d: np.ndarray,
    dxy: float,
    rmax: float,
    bins: np.ndarray,
    periodic_BCs: bool,
    periodic_zonal: bool,
    clustering_algo: bool,
    binomial_continuous: bool,
    binomial_discrete: bool,
    edge_mode: str,
) -> tuple[float, float]:
    """2D kernel computing (L_org, I_org) for a single horizontal plane."""
    if not np.any(m_2d):
        return np.nan, np.nan
    _, nobj = label(m_2d)
    if nobj < 2:
        return np.nan, np.nan

    res = organization_indices.compute_organization(
        dxy=dxy,
        cnv_idx=m_2d,
        rmax=rmax,
        bins=bins,
        periodic_BCs=periodic_BCs,
        periodic_zonal=periodic_zonal,
        clustering_algo=clustering_algo,
        binomial_continuous=binomial_continuous,
        binomial_discrete=binomial_discrete,
        edge_mode=edge_mode,
    )
    return float(res["L_org"]), float(res["I_org"])


def Lorg(
    mask: xr.DataArray,
    dim_x: str,
    dim_y: str,
    periodic_BCs: bool = False,
    periodic_zonal: bool = False,
    clustering_algo: bool = False,
    binomial_continuous: bool = False,
    binomial_discrete: bool = True,
    edge_mode: str = "besag",
    verbose: bool = True,
):
    """
    Compute the organization indices L_org and I_org (Tompkins & Semie 2017;
    Biagioli & Tompkins 2023) for 2D ``(y, x)`` or N-D ``(time, y, x)`` masks.

    Executes lazily over Dask-backed DataArrays via ``xr.apply_ufunc``.

    Parameters
    ----------
    mask : xr.DataArray
        Binary mask of convective objects containing ``dim_x`` and ``dim_y``.
    dim_x, dim_y : str
        Names of the horizontal dimensions.
    periodic_BCs : bool, default False
        Set to True if doubly periodic boundary conditions apply.
    periodic_zonal : bool, default False
        Set to True if periodic only along the zonal direction.
    clustering_algo : bool, default False
        If True, treat connected components as single entities via their centroids.
    binomial_continuous : bool, default False
        Use continuous binomial theoretical Besag curve.
    binomial_discrete : bool, default True
        Use discrete square-grid binomial theoretical Besag curve.
    edge_mode : str, default "besag"
        Edge correction mode when ``periodic_BCs=False`` ("besag" or "none").
    verbose : bool, default True
        If True, print timing information.

    Returns
    -------
    Lorg : xr.DataArray
        Biagioli & Tompkins (2023) L_org index (NaN where fewer than 2 objects exist).
    Iorg : xr.DataArray
        Tompkins & Semie (2017) I_org index (NaN where fewer than 2 objects exist).
    """
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"))
    util.check_dataarray(mask, "mask", required_dims=[dim_x, dim_y])
    util.check_type(periodic_BCs, (bool, np.bool_), "periodic_BCs")
    util.check_type(periodic_zonal, (bool, np.bool_), "periodic_zonal")
    util.check_type(clustering_algo, (bool, np.bool_), "clustering_algo")
    util.check_type(binomial_continuous, (bool, np.bool_), "binomial_continuous")
    util.check_type(binomial_discrete, (bool, np.bool_), "binomial_discrete")
    util.check_type(edge_mode, str, "edge_mode")
    util.check_type(verbose, bool, "verbose")
    try:
        show_timer = util.should_log_time(verbose, mask)
        if show_timer:
            start_time = timeit.time()
            print("Lorg...", end="\r")

        x = mask[dim_x]
        y = mask[dim_y]
        dx = float(np.abs(x.diff(dim=dim_x).mean().values))
        dy = float(np.abs(y.diff(dim=dim_y).mean().values))
        dxy = 0.5 * (dx + dy)

        # Build distance bins along the longer axis so rectangular domains are covered
        coord_max = x if len(x) >= len(y) else y
        base_bins = np.sort(coord_max.values - float(coord_max.min().values))
        base_rmax = float(base_bins.max())
        rmax = base_rmax if periodic_BCs else base_rmax * 2.0
        bins = base_bins if periodic_BCs else base_bins * 2.0
        eff_edge_mode = "none" if periodic_BCs else edge_mode

        core_dims = [dim_y, dim_x] if mask.dims.index(dim_y) < mask.dims.index(dim_x) else [dim_x, dim_y]
        mask_ready = util.ensure_core_dim_unchunked(mask, core_dims)

        Lorg_da, Iorg_da = xr.apply_ufunc(
            lambda m: _lorg_2d_kernel(
                m,
                dxy=dxy,
                rmax=rmax,
                bins=bins,
                periodic_BCs=periodic_BCs,
                periodic_zonal=periodic_zonal,
                clustering_algo=clustering_algo,
                binomial_continuous=binomial_continuous,
                binomial_discrete=binomial_discrete,
                edge_mode=eff_edge_mode,
            ),
            mask_ready,
            input_core_dims=[core_dims],
            output_core_dims=[[], []],
            dask="parallelized",
            vectorize=True,
            output_dtypes=[float, float],
        )

        Iorg_da = Iorg_da.rename("Iorg").assign_attrs({
            "long_name": "Organization index (Tompkins & Semie 2017)",
            "units": "",
        })
        Lorg_da = Lorg_da.rename("Lorg").assign_attrs({
            "long_name": "Organization index (Biagioli & Tompkins 2023)",
            "units": "",
        })

        if show_timer:
            print(f"Lorg... Done\t({timeit.time() - start_time:.2f}s)")

        return Lorg_da, Iorg_da
    except Exception:
        print(f"Lorg failed:\n{traceback.format_exc()}")
        return None, None
