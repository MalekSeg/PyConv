import numpy as np
import numba as nb
import xarray as xr
from tqdm import tqdm
import timeit
import traceback
from PyConv import util


# =============================================================================
# High-Performance Composite Engines (Numba Parallel)
# no fastmath=True because NaN values can be contained in some arrays which
# doesn't work well with fastmath assuming non NaN values.
# =============================================================================

@nb.njit(parallel=True)
def _numba_composite_nb(field_3d, centers_2d, sw, periodic):
    """
    Fast Numba composite of a 3D field (nz, ny, nx) around 2D centers (ny, nx).
    Returns (count, comp_array).
    """
    nz, ny, nx = field_3d.shape
    n_lags = 2 * sw + 1
    comp = np.zeros((nz, n_lags), dtype=np.float64)
    count = 0

    for y in range(ny):
        for x in range(nx):
            if centers_2d[y, x]:
                if not periodic:
                    if x - sw < 0 or x + sw >= nx:
                        continue
                count += 1
                for iz in range(nz):
                    for k in range(n_lags):
                        offset = k - sw
                        ix = (x + offset) % nx
                        comp[iz, k] += field_3d[iz, y, ix]

    if count > 0:
        comp /= count
    return count, comp


@nb.njit(parallel=True)
def _numba_composite_times_nb(field_4d, centers_3d, sw, periodic):
    """
    Fast Numba composite of a 4D field (nt, nz, ny, nx) around 3D centers (nt, ny, nx).
    Returns (total_count, comp_array).
    """
    nt, nz, ny, nx = field_4d.shape
    n_lags = 2 * sw + 1
    comp = np.zeros((nz, n_lags), dtype=np.float64)
    total_count = 0

    for it in range(nt):
        for y in range(ny):
            for x in range(nx):
                if centers_3d[it, y, x]:
                    if not periodic:
                        if x - sw < 0 or x + sw >= nx:
                            continue
                    total_count += 1
                    for iz in range(nz):
                        for k in range(n_lags):
                            offset = k - sw
                            ix = (x + offset) % nx
                            comp[iz, k] += field_4d[it, iz, y, ix]

    if total_count > 0:
        comp /= total_count
    return total_count, comp


@nb.njit(parallel=True)
def _numba_composite_mask_nb(mask_2d, centers_2d, sw, periodic):
    """
    Fast Numba composite of a 2D mask/field (ny, nx) around 2D centers (ny, nx).
    Returns (comp_sum, n_centers, nvalid, ntrue).
    """
    ny, nx = mask_2d.shape
    n_lags = 2 * sw + 1
    comp = np.zeros(n_lags, dtype=np.float64)
    nvalid = np.zeros(n_lags, dtype=np.float64)
    ntrue = np.zeros(n_lags, dtype=np.float64)
    n_centers = 0

    for y in range(ny):
        for x in range(nx):
            if centers_2d[y, x]:
                if not periodic:
                    if x - sw < 0 or x + sw >= nx:
                        continue
                n_centers += 1
                for k in range(n_lags):
                    offset = k - sw
                    ix = (x + offset) % nx
                    val = mask_2d[y, ix]
                    if not np.isnan(val):
                        nvalid[k] += 1.0
                        if val != 0.0:
                            ntrue[k] += 1.0
                        comp[k] += val

    return comp, n_centers, nvalid, ntrue


@nb.njit(parallel=True)
def _numba_composite_mask_times_nb(mask_3d, centers_3d, sw, periodic):
    """
    Fast Numba composite of a 3D mask/field (nt, ny, nx) around 3D centers (nt, ny, nx).
    Returns (comp_sum, ntot, nvalid_tot, ntrue_tot).
    """
    nt, ny, nx = mask_3d.shape
    n_lags = 2 * sw + 1
    comp_sum = np.zeros(n_lags, dtype=np.float64)
    nvalid_tot = np.zeros(n_lags, dtype=np.float64)
    ntrue_tot = np.zeros(n_lags, dtype=np.float64)
    ntot = 0

    for it in range(nt):
        for y in range(ny):
            for x in range(nx):
                if centers_3d[it, y, x]:
                    if not periodic:
                        if x - sw < 0 or x + sw >= nx:
                            continue
                    ntot += 1
                    for k in range(n_lags):
                        offset = k - sw
                        ix = (x + offset) % nx
                        val = mask_3d[it, y, ix]
                        if not np.isnan(val):
                            nvalid_tot[k] += 1.0
                            if val != 0.0:
                                ntrue_tot[k] += 1.0
                            comp_sum[k] += val

    return comp_sum, ntot, nvalid_tot, ntrue_tot


@nb.njit(parallel=True)
def _numba_hovmoller_composite_nb(field_3d, centers_3d, tw, sw, periodic):
    """
    Fast Numba Hovmöller composite of a 3D field (nt, ny, nx) around 3D centers (nt, ny, nx).
    Returns (count, hov_2d).
    """
    nt, ny, nx = field_3d.shape
    n_time_lags = 2 * tw + 1
    n_space_lags = 2 * sw + 1
    hov = np.zeros((n_time_lags, n_space_lags), dtype=np.float64)
    count = 0

    for it in range(tw, nt - tw):
        for y in range(ny):
            for x in range(nx):
                if centers_3d[it, y, x]:
                    if not periodic:
                        if x - sw < 0 or x + sw >= nx:
                            continue
                    count += 1
                    for dt_idx in range(n_time_lags):
                        t_offset = dt_idx - tw
                        t_curr = it + t_offset
                        for dx_idx in range(n_space_lags):
                            x_offset = dx_idx - sw
                            ix = (x + x_offset) % nx
                            hov[dt_idx, dx_idx] += field_3d[t_curr, y, ix]

    if count > 0:
        hov /= count
    return count, hov


def _roll_and_slice(
    arr: xr.DataArray,
    dim1: str,
    ix: int,
    cx: int,
    sw: int,
    nx: int,
    periodic: bool,
    ) -> xr.DataArray | None:
    """
    Centre arr on column ix and return a window of half-width sw.

    Parameters
    ----------
    arr : xr.DataArray, shape(dim1, ...)
        Array to slice (dim1 must be one of its dims).
    
    dim1 : str
        Name of the dimension to composite along.

    ix : int
        Column index of the center point.

    cx : int
        Index of the domain center (nx // 2).

    sw : int
        Half-width of the extraction window (grid points).

    nx : int
        Total number of dim1 grid points.

    periodic : bool
        If True, roll to wrap the domain; if False, skip near-boundary centres.

    Returns
    -------
    xr.DataArray or None
        Extracted sample, or None if the center is too close to the boundary
        (only possible when periodic=False).
    """
    if periodic:
        shifted = arr.roll({dim1: cx - ix}, roll_coords=False)
        return shifted.isel({dim1: slice(cx - sw, cx + sw + 1)})
    else:
        i_start = ix - sw
        i_end   = ix + sw + 1
        if i_start < 0 or i_end > nx:
            return None
        return arr.isel({dim1: slice(i_start, i_end)})


def _composite(
    dim_transect1: str,
    dim_transect2: str,
    dim_fixed: str,
    field: xr.DataArray,
    centers: xr.DataArray,
    sw: int,
    periodic: bool = True,
    verbose: bool = True,
    ) -> tuple[int, np.ndarray | None]:
    """
    Compute a composited array around given center points of the given field.
    Accelerated with Numba parallel kernel.

    Parameters
    ----------
    dim_transect1 : str
        Dimension to composite along (rolled/sliced around each center).

    dim_transect2 : str
        Second dimension to composite along.

    dim_fixed : str
        Dimension to iterate over (centers are located along this dim,
        pinned to a single index per center rather than windowed).

    field : xr.DataArray, shape (dim_transect2, dim_fixed, dim_transect1)
        Field to composite. Should already be sliced along dim_transect2
        to the desired range.

    centers : xr.DataArray, shape (dim_fixed, dim_transect1)
        Boolean mask of center points.

    sw : int
        Half-width of the dim_transect1 window (grid points).

    periodic : bool, default True
        Whether dim_transect1 is periodic.

    verbose : bool, default True
        If True print details.

    Returns
    -------
    count : int
        Number of centres composited.

    comp : xr.DataArray, shape (dim_transect2, dim_transect1)
        Mean composite, or None if count == 0.
    """
    try:
        if verbose:
            start_time = timeit.default_timer()
            print("Composite...", end="\r")

        x  = field[dim_transect1]
        dx = x[1] - x[0]
        nx = len(x)

        if (sw is None) or (np.abs(sw) >= nx // 2):
            print(f"space window ({sw}) > nx//2 ({nx//2}), setting it to {nx//2-1}")
            sw = nx // 2 - 1

        x_lags = np.arange(-sw * dx, sw * dx + dx / 2, dx)
        z = field[dim_transect2]

        # Fast Numba path
        field_3d = field.transpose(dim_transect2, dim_fixed, dim_transect1).values.astype(np.float64)
        centers_2d = centers.transpose(dim_fixed, dim_transect1).values.astype(bool)

        count, comp_vals = _numba_composite_nb(field_3d, centers_2d, int(sw), bool(periodic))

        if count == 0:
            return 0, None

        comp = xr.DataArray(
            comp_vals,
            dims    = (dim_transect2, dim_transect1),
            coords  = {dim_transect2: z, dim_transect1: x_lags},
            name    = "comp",
            attrs   = {
                "long_name": f"{field.name.strip() if field.name else 'field'} composite",
                "units": field.attrs.get("units", "").strip()
            }
        )

        # =====================================================================
        # ANCIENT CODE (Kept for reference)
        # =====================================================================
        # cx = nx // 2
        # comp = xr.DataArray(
        #     np.zeros((len(z), len(x_lags))),
        #     dims    = (dim_transect2, dim_transect1),
        #     coords  = {dim_transect2: z, dim_transect1: x_lags},
        #     name    = "comp",
        #     attrs   = {
        #         "long_name": f"{field.name.strip()} composite",
        #         "units": field.attrs.get("units", "").strip()
        #     }
        # )
        # count = 0
        # idx_dims = centers.dims
        # idx_pos  = np.where(centers.values)
        #
        # for k in range(len(idx_pos[0])):
        #     point = {idx_dims[j]: int(idx_pos[j][k]) for j in range(len(idx_dims))}
        #     i_fixed     = point[dim_fixed]
        #     i_transect1 = point[dim_transect1]
        #
        #     window = field.isel({dim_fixed: i_fixed})
        #     sample = _roll_and_slice(
        #         arr=window, dim1=dim_transect1,
        #         ix=i_transect1, cx=cx, sw=sw,
        #         nx=nx, periodic=periodic,
        #     )
        #     if sample is None:
        #         continue
        #
        #     comp.values += sample.values
        #     count += 1
        #
        # if count == 0:
        #     return 0, None
        # comp /= count
        # =====================================================================

        if verbose:
            print(f"Composite... Done\t({timeit.default_timer() - start_time:.2f}s)")

        return count, comp
    except Exception:
        print(f"composite failed\n{traceback.format_exc()}")
        return None, None


def _composite_times(
    dim_transect1: str,
    dim_transect2: str,
    dim_fixed: str,
    dim_time: str,
    field: xr.DataArray,
    centers: xr.DataArray,
    sw: int,
    periodic: bool = True,
    verbose: bool = True,
    progress_bar: bool = True,
    ) -> tuple[int, xr.DataArray | None]:
    """
    Compute a composited array around given center points of the given field,
    over multiple time steps. Accelerated with Numba parallel kernel.

    Parameters
    ----------
    dim_transect1 : str
        Dimension to composite along (rolled/sliced around each center).

    dim_transect2 : str
        Second dimension to composite along.

    dim_fixed : str
        Dimension to iterate over (centers are located along this dim,
        pinned to a single index per center rather than windowed).

    dim_time : str
        Time dimension name.

    field : xr.DataArray, shape (time, dim_transect2, dim_fixed, dim_transect1)
        Field to composite. Should already be sliced along dim_transect2
        to the desired range.

    centers : xr.DataArray, shape (time, dim_fixed, dim_transect1)
        Boolean mask of center points.

    sw : int
        Half-width of the dim_transect1 window (grid points).

    periodic : bool, default True
        Whether dim_transect1 is periodic.

    verbose : bool, default True
        If True print details.

    progress_bar : bool, default True
        If True and verbose True, show a progress bar.

    Returns
    -------
    count : int
        Total number of center points composited.

    comp : xr.DataArray, shape (dim_transect2, dim_transect1)
        Composited array.
    """
    try:
        if verbose:
            start_time = timeit.default_timer()
            print("Composite...", end="\r")

        # --- Initialize ---
        x  = field[dim_transect1]
        nx = len(x)
        dx = x[1] - x[0]
        if (sw is None) or (np.abs(sw) >= nx // 2):
            print("space window > nx//2, setting it to nx//2-1")
            sw = nx // 2 - 1
        x_lags = np.arange(-sw * dx, sw * dx + dx / 2, dx)

        z = field[dim_transect2]

        # Fast Numba path
        field_4d = field.transpose(dim_time, dim_transect2, dim_fixed, dim_transect1).values.astype(np.float64)
        centers_3d = centers.transpose(dim_time, dim_fixed, dim_transect1).values.astype(bool)

        count_tot, comp_vals = _numba_composite_times_nb(field_4d, centers_3d, int(sw), bool(periodic))

        if count_tot == 0:
            return 0, None

        comp = xr.DataArray(
            comp_vals,
            dims    = (dim_transect2, dim_transect1),
            coords  = {dim_transect2: z, dim_transect1: x_lags},
            name    = "comp",
            attrs   = {
                "long_name": f"{field.name.strip() if field.name else 'field'} composite",
                "units": field.attrs.get("units", "").strip()
            }
        )

        # =====================================================================
        # ANCIENT CODE (Kept for reference)
        # =====================================================================
        # comp = xr.DataArray(
        #     np.zeros((len(z), len(x_lags))),
        #     dims    = (dim_transect2, dim_transect1),
        #     coords  = {dim_transect2: z, dim_transect1: x_lags},
        #     name    = "comp",
        #     attrs   = {
        #         "long_name": f"{field.name.strip()} composite",
        #         "units": field.attrs.get("units", "").strip()
        #     }
        # )
        # count_tot = 0
        # for it in range(len(field[dim_time])):
        #     count0, comp0 = _composite(
        #         dim_transect1 = dim_transect1,
        #         dim_transect2 = dim_transect2,
        #         dim_fixed     = dim_fixed,
        #         field         = field.isel({dim_time: it}),
        #         centers       = centers.isel({dim_time: it}),
        #         sw            = sw,
        #         periodic      = periodic,
        #         verbose       = False,
        #     )
        #     if not count0:
        #         continue
        #     count_tot   += count0
        #     comp.values += comp0 * count0
        # comp.values /= count_tot
        # =====================================================================

        if verbose:
            print(f"Composite... Done\t({timeit.default_timer() - start_time:.2f}s)")

        return count_tot, comp
    except Exception:
        print(f"composite_times failed\n{traceback.format_exc()}")
        return None, None


def _composite_mask(
    dim1: str,
    dim2: str,
    mask: xr.DataArray,
    centers: xr.DataArray,
    sw: int,
    periodic: bool = True,
    verbose: bool = True,
    average: bool = False,
    min_frac_valid: float | None = None, 
    mask_zeros: bool = False,
    ) -> tuple[np.ndarray | None, int, np.ndarray | None, np.ndarray | None]:
    """
    Compute a composited 1D array from a (dim1, dim2) mask/field (NaN-aware)
    around given center points. Averages over centers. Accelerated with Numba.

    Parameters
    ----------
    dim1: str
        First dimension to transect along, e.g. x or z dimension for a (z,x) transect.

    dim2: str
        Fixed dimension to transect, e.g. the y dimension for a (z,x) transect.

    mask: xr.DataArray, shape (dim1, dim2)
        2D mask array.
    
    centers: xr.DataArray, shape (dim1, dim2)
        Center positions.

    sw: int,
        Spacial windows in dim indexes, if greater
        than the array half length, falls back to sw//2-1.

    average: bool = False
        If True returns average composite : comp = comp/nvalid

    min_frac_valid: float | None = None
        If given then NaN out x pos with < min_frac_valid valid coverage.
        e.g. 0.5 -> NaN out x pos with < 50% (nvalid/n) coverage
    
    mask_zeros: bool = False
        True -> set comp==0 to NaN (for value composites).

    periodic: bool = True
        If True manage periodic boundaries by rolling array.

    verbose: bool = True
        If True print details.

    Returns
    -------
    comp : np.ndarray or None
        Composite, averaged over centers at each lag.
    
    n : int
        Number of transect (or centers).

    nvalid : np.ndarray, shape(dim1)
        Number of transects where mask is (non-NaN) at each position.

    ntrue : np.ndarray, shape(dim1)
        Number of transects where mask is (non-NaN and True) at each position.
    """
    try:
        if verbose:
            start_time = timeit.default_timer()
            print("composite mask...", end="\r")

        x  = mask[dim1]
        nx = len(x)
        if (sw is None) or (np.abs(sw) >= nx // 2):
            print(f"space window ({sw}) > nx//2 ({nx//2}), setting it to {nx//2-1}")
            sw = nx // 2 - 1

        mask_2d = mask.transpose(dim2, dim1).values.astype(np.float64)
        centers_2d = centers.transpose(dim2, dim1).values.astype(bool)

        comp, n, nvalid, ntrue = _numba_composite_mask_nb(mask_2d, centers_2d, int(sw), bool(periodic))

        # =====================================================================
        # ANCIENT CODE (Kept for reference)
        # =====================================================================
        # cx = nx // 2
        # comp    = np.zeros(2 * sw + 1, dtype=float)
        # n       = 0
        # nvalid  = np.zeros(2 * sw + 1)
        # ntrue   = np.zeros(2 * sw + 1)
        # yc, xc = np.where(centers.values)
        # for iy, ix in zip(yc, xc):
        #     row = mask.isel({dim2: iy})
        #     sample = _roll_and_slice(
        #         arr=row, dim1=dim1,
        #         ix=ix, cx=cx, sw=sw,
        #         nx=nx, periodic=periodic,
        #     )
        #     if sample is None:
        #         continue
        #     s = sample.values.astype(float)
        #     valid = ~np.isnan(s)
        #     n += 1
        #     nvalid[valid] += 1
        #     ntrue[valid & (s != 0)] += 1
        #     comp[valid] += s[valid]
        # =====================================================================

        if n == 0:
            return None, 0, None, None

        if average:
            with np.errstate(invalid="ignore"):
                comp = np.where(nvalid > 0, comp / nvalid, np.nan)

            if min_frac_valid is not None:
                with np.errstate(invalid="ignore"):
                    comp = np.where(nvalid / n >= min_frac_valid, comp, np.nan)

            if mask_zeros:
                comp = np.where(comp != 0, comp, np.nan)

        if verbose:
            print(f"composite mask... Done\t({timeit.default_timer() - start_time:.2f}s)")

        return comp, n, nvalid, ntrue
    except Exception:
        print(f"composite_mask failed\n{traceback.format_exc()}")
        return None, 0, None, None


def _composite_mask_times(
    dim1: str,
    dim2: str,
    dim_time: str,
    mask: xr.DataArray,
    centers: xr.DataArray,
    sw: int,
    periodic: bool = True,
    average: bool = True,
    min_frac_valid: float | None = None,
    mask_zeros: bool = False,
    verbose: bool = True,
    progress_bar: bool = True,
    ) -> tuple[int, xr.DataArray | None, xr.DataArray | None, xr.DataArray | None]:
    """
    Compute a composited 1D array from a (dim1, dim2, dim_time) mask/field (NaN-aware)
    around given center points. Averages over centers and timesteps. Accelerated with Numba.

    Parameters
    ----------
    dim1: str
        First dimension to transect along, e.g. x or z dimension for a (z,x) transect.

    dim2: str
        Fixed dimension to transect, e.g. the y dimension for a (z,x) transect.

    dim_time: str
        Time dimension.

    mask: xr.DataArray, shape (dim1, dim2, dim_time)
        2D mask array.
    
    centers: xr.DataArray, shape (dim1, dim2, dim_time)
        Center positions.

    sw: int,
        Spacial windows in dim indexes.

    average: bool = False
        If True returns average composite : comp = comp/nvalid

    min_frac_valid: float | None = None
        If given then NaN out x pos with < min_frac_valid valid coverage.
    
    mask_zeros: bool = False
        True -> set comp==0 to NaN (for value composites).

    periodic: bool = True
        If True manage periodic boundaries by rolling array.

    verbose: bool = True
        If True print details.

    Returns
    -------
    comp : xr.DataArray or None
        Composite, averaged over centers at each lag and each timestep.
    
    n : int
        Number of transect (or centers).

    nvalid : xr.DataArray, shape(dim1)
        Number of transects where mask is (non-NaN) at each position.

    ntrue : xr.DataArray, shape(dim1)
        Number of transects where mask is (non-NaN and True) at each position.
    """
    try:
        if verbose:
            start_time = timeit.default_timer()
            print("composite mask...", end="\r")

        x  = mask[dim1]
        nx = len(x)
        dx = x[1] - x[0]
        if (sw is None) or (np.abs(sw) >= nx // 2):
            print(f"space window ({sw}) > nx//2 ({nx//2}), setting it to {nx//2-1}")
            sw = nx // 2 - 1
        x_lags = np.arange(-sw * dx, sw * dx + dx / 2, dx)

        # Fast Numba path
        mask_3d = mask.transpose(dim_time, dim2, dim1).values.astype(np.float64)
        centers_3d = centers.transpose(dim_time, dim2, dim1).values.astype(bool)

        comp_sum, ntot, nvalid_tot, ntrue_tot = _numba_composite_mask_times_nb(
            mask_3d, centers_3d, int(sw), bool(periodic)
        )

        # =====================================================================
        # ANCIENT CODE (Kept for reference)
        # =====================================================================
        # comp_sum    = np.zeros(len(x_lags), dtype=float)
        # ntot        = 0
        # nvalid_tot  = np.zeros(len(x_lags), dtype=float)
        # ntrue_tot   = np.zeros(len(x_lags), dtype=float)
        # for it in range(len(mask[dim_time])):
        #     comp0, n0, nvalid0, ntrue0 = _composite_mask(
        #         dim1     = dim1,
        #         dim2     = dim2,
        #         mask     = mask.isel({dim_time: it}),
        #         centers  = centers.isel({dim_time: it}),
        #         sw       = sw,
        #         periodic = periodic,
        #         verbose  = False,
        #         average  = False,
        #         min_frac_valid = None,
        #         mask_zeros = False,
        #     )
        #     if not n0:
        #         continue
        #     comp_sum   += comp0
        #     nvalid_tot += nvalid0
        #     ntrue_tot  += ntrue0
        #     ntot       += n0
        # =====================================================================

        if ntot == 0:
            return None, 0, None, None

        comp_vals = comp_sum.copy()
        if average:
            with np.errstate(invalid="ignore"):
                comp_vals = np.where(nvalid_tot > 0, comp_sum / nvalid_tot, np.nan)

            if min_frac_valid is not None:
                with np.errstate(invalid="ignore"):
                    comp_vals = np.where(nvalid_tot / ntot >= min_frac_valid, comp_vals, np.nan)

            if mask_zeros:
                comp_vals = np.where(comp_vals != 0, comp_vals, np.nan)

        comp = xr.DataArray(
            comp_vals,
            dims    = (dim1,),
            coords  = {dim1: x_lags},
            name    = "comp_mask",
            attrs   = {
                "long_name": f"{mask.name.strip() if mask.name else 'mask'} composite", 
                "units": mask.attrs.get("units", "").strip(),
                "ntot": ntot,
            }
        )
        nvalid = xr.DataArray(
            nvalid_tot,
            dims    = (dim1,),
            coords  = {dim1: x_lags},
            name    = "nvalid",
            attrs   = {
                "long_name": "number of valid transects per x_lag (summed over time)",
                "ntot": ntot
            },
        )
        ntrue = xr.DataArray(
            ntrue_tot,
            dims    = (dim1,),
            coords  = {dim1: x_lags},
            name    = "ntrue",
            attrs   = {
                "long_name": "number of True transects per x_lag (summed over time)",
                "ntot": ntot
            },
        )

        if verbose:
            print(f"composite mask... Done\t({timeit.default_timer() - start_time:.2f}s)")

        return comp, ntot, nvalid, ntrue
    except Exception:
        print(f"composite_mask_times failed\n{traceback.format_exc()}")
        return None, 0, None, None


def _wlift(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        x: xr.DataArray,
        z: xr.DataArray,
        U_profile: xr.DataArray,
        comp_u: xr.DataArray,
        comp_v: xr.DataArray,
        comp_w: xr.DataArray,
        comp_hcp: xr.DataArray,
        zwlift: float | None = None,
        zshear: float = 1000,
        shear_threshold: float = 1,
        nx: int = 2,
        ):

    izshear = int(np.argmax((z >= zshear).values))
    profile = U_profile.isel({dim_z: slice(0, izshear)})
    shear   = profile.differentiate(dim_z).mean() * 1e3

    ix = np.where(~np.isnan(comp_hcp.values))[0]
    ix_wlift2 = None
    xleft2 = None
    if shear <= -shear_threshold:
        ix_wlift1 = ix[0] - 1
    elif shear >= shear_threshold:
        ix_wlift1 = ix[-nx]
    else:
        ix_wlift1 = ix[0] - 1
        ix_wlift2 = ix[-nx]
        xleft2    = x[ix_wlift2]
    xleft1 = x[ix_wlift1]
    
    if zwlift is None:
        zwlift = comp_hcp.max().item()
    i_zwlift = int(np.argmin(np.abs(z - zwlift).values)) + 1 
    if i_zwlift == 0:
        zbot = 0
    else:
        zbot = z[i_zwlift - 1]

    ulift1 = comp_u.isel({dim_z: i_zwlift, dim_x: slice(ix_wlift1, ix_wlift1 + nx)}).mean().item()
    vlift1 = comp_v.isel({dim_z: i_zwlift, dim_x: slice(ix_wlift1, ix_wlift1 + nx)}).mean().item()
    wlift1 = comp_w.isel({dim_z: i_zwlift, dim_x: slice(ix_wlift1, ix_wlift1 + nx)}).mean().item()
    Ulift1 = np.sqrt(ulift1**2 + vlift1**2 + wlift1**2)
    if xleft2 is not None:
        ulift2 = comp_u.isel({dim_z: i_zwlift, dim_x: slice(ix_wlift2, ix_wlift2 + nx)}).mean().item()
        vlift2 = comp_v.isel({dim_z: i_zwlift, dim_x: slice(ix_wlift2, ix_wlift2 + nx)}).mean().item()
        wlift2 = comp_w.isel({dim_z: i_zwlift, dim_x: slice(ix_wlift2, ix_wlift2 + nx)}).mean().item()
        Ulift2 = np.sqrt(ulift2**2 + vlift2**2 + wlift2**2)
        Ulift = (Ulift1 + Ulift2) / 2
    else:
        ulift2 = None
        vlift2 = None
        wlift2 = None
        Ulift2 = None
        Ulift = Ulift1

    dx = util._dz(x, add_0=False)[0]
    dz = util._dz(z)
    x_width = nx * dx
    z_height = dz[i_zwlift]

    return (dx, dz, ix_wlift1, ix_wlift2, i_zwlift,
        xleft1, xleft2, x_width, zbot, z_height,
        ulift1, vlift1, wlift1, Ulift1,
        ulift2, vlift2, wlift2, Ulift2,
        Ulift)


def _hovmoller_composite(
    field: xr.DataArray,
    centers: xr.DataArray,
    dim_time: str,
    dim_transect: str,
    dim_fixed: str,
    tw: int | None = None,
    sw: int | None = None,
    periodic: bool = True,
    verbose: bool = True,
    progress_bar: bool = True,
    ) -> tuple[xr.DataArray, int]:

    """
    Compute a Hovmöller composite of 'field' centered on
    extremes of 'field_extreme'. Accelerated with Numba.

    Parameters
    ----------
    field : xr.DataArray, shape (time, fixed, transect)
        Field to composite.

    centers : xr.DataArray, shape (time, fixed, transect)
        Boolean mask of center points.

    dim_time : str
        Name of the time dimension.

    dim_transect : str
        Name of the dimension along which the composite is windowed.

    dim_fixed : str
        Name of the dimension pinned to a single index at each center point.

    tw : int or None
        Half-width of the time window (±tw, gridpoints).

    sw : int or None
        Half-width of the transect window (±sw, gridpoints).

    periodic : bool, default True
        Whether dim_transect is periodic.

    verbose : bool, default True
        If True print details.

    progress_bar : bool, default True
        If True and verbose True print progress_bar.

    Returns
    -------
    hov : xr.DataArray, shape (2tw+1, 2sw+1)
        Composite Hovmöller, dims (dim_time, dim_transect).

    count : int
        Number of center points composited.
    """
    try:
        if verbose:
            start_time = timeit.default_timer()
            print("Hovmoller...", end="\r")

        # --- Grid properties ---
        x    = field[dim_transect].values
        nx   = len(x)
        dx   = float(x[1] - x[0])
        time = field[dim_time].values
        nt   = len(time)
        dt   = float(time[1] - time[0])

        if (tw is None) or (np.abs(tw) >= nt // 2):
            print(f"time window ({tw}) > nt//2 ({nt//2}), setting it to {nt//2-1}")
            tw = len(field[dim_time]) // 2 - 1
        
        if (sw is None) or (np.abs(sw) >= nx // 2):
            print(f"space window ({sw}) > nx//2 ({nx//2}), setting it to {nx//2-1}")
            sw = len(field[dim_transect]) // 2 - 1

        time_lags     = np.arange(-tw * dt, tw * dt + dt / 2, dt)
        transect_lags = np.arange(-sw * dx, sw * dx + dx / 2, dx)

        # Fast Numba path
        field_3d = field.transpose(dim_time, dim_fixed, dim_transect).values.astype(np.float64)
        centers_3d = centers.transpose(dim_time, dim_fixed, dim_transect).values.astype(bool)

        count, hov_vals = _numba_hovmoller_composite_nb(
            field_3d, centers_3d, int(tw), int(sw), bool(periodic)
        )

        hov = xr.DataArray(
            hov_vals,
            dims    = (dim_time, dim_transect),
            coords  = {dim_time: time_lags, dim_transect: transect_lags},
            name    = "Hovmoller",
            attrs   = {
                "long_name": f"{field.name.strip() if field.name else 'field'} Hovmöller",
                "units": field.attrs.get("units", "")
            }
        )

        # =====================================================================
        # ANCIENT CODE (Kept for reference)
        # =====================================================================
        # cx = nx // 2
        # hov = xr.DataArray(
        #     np.zeros((len(time_lags), len(transect_lags))),
        #     dims    = (dim_time, dim_transect),
        #     coords  = {dim_time: time_lags, dim_transect: transect_lags},
        #     name    = "Hovmoller",
        #     attrs   = {
        #         "long_name": f"{field.name.strip()} Hovmöller",
        #         "units": field.attrs.get("units", "")
        #     }
        # )
        # count = 0
        # for it in range(nt):
        #     if (it - tw < 0) or (it + tw >= nt):
        #         continue
        #     centers_t = centers.isel({dim_time: it})
        #     idx_dims  = centers_t.dims
        #     idx_pos   = np.where(centers_t.values)
        #     for k in range(len(idx_pos[0])):
        #         point = {idx_dims[j]: int(idx_pos[j][k]) for j in range(len(idx_dims))}
        #         i_fixed    = point[dim_fixed]
        #         i_transect = point[dim_transect]
        #         field_window = field.isel({
        #             dim_time : slice(it - tw, it + tw + 1),
        #             dim_fixed: i_fixed,
        #         })
        #         excerpt = _roll_and_slice(
        #             arr=field_window,
        #             dim1=dim_transect,
        #             ix=i_transect,
        #             cx=cx,
        #             sw=sw,
        #             nx=nx,
        #             periodic=periodic
        #         )
        #         if excerpt is None:
        #             continue
        #         hov.values += excerpt.values
        #         count += 1
        # hov /= count
        # =====================================================================

        if verbose:
            print(f"Hovmoller... Done\t({timeit.default_timer() - start_time:.2f}s)")

        return hov, count
    except Exception:
        print(f"hovmoller_composite failed\n{traceback.format_exc()}")
        return None, None
