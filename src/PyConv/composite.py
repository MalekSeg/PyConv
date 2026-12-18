import numpy as np
import numba as nb
import dask
import dask.array as da
import xarray as xr
import timeit
import traceback
from scipy.interpolate import RegularGridInterpolator
import scipy.fft as sfft
from scipy.signal import find_peaks, peak_widths
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PyConv import util


def _as_float_da(da: xr.DataArray) -> xr.DataArray:
    """Keep existing float32/float64 dtypes intact to avoid unnecessary copies; cast non-floats to float64."""
    return da if np.issubdtype(da.dtype, np.floating) else da.astype(np.float64)


def _as_float_np(arr: np.ndarray) -> np.ndarray:
    """Keep existing float32/float64 buffers intact for Numba kernels; cast non-floats to float64."""
    return arr if np.issubdtype(arr.dtype, np.floating) else arr.astype(np.float64)


# =============================================================================
# High-Performance Composite Engines (Numba)
# =============================================================================

@nb.njit
def numba_composite_nb(field_3d, centers_2d, sw, periodic):
    """
    Fast Numba composite of a 3D field (nz, ny, nx) around 2D centers (ny, nx).
    NaN-safe per cell. Returns (count, comp_array).
    """
    nz, ny, nx = field_3d.shape
    n_lags = 2 * sw + 1
    comp = np.zeros((nz, n_lags), dtype=np.float64)
    nvalid = np.zeros((nz, n_lags), dtype=np.float64)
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
                        val = field_3d[iz, y, ix]
                        if not np.isnan(val):
                            comp[iz, k] += val
                            nvalid[iz, k] += 1.0

    if count > 0:
        for iz in range(nz):
            for k in range(n_lags):
                if nvalid[iz, k] > 0.0:
                    comp[iz, k] /= nvalid[iz, k]
                else:
                    comp[iz, k] = np.nan
    return count, comp


@nb.njit
def numba_composite_times_nb(field_4d, centers_3d, sw, periodic):
    """
    Fast Numba composite of a 4D field (nt, nz, ny, nx) around 3D centers (nt, ny, nx).
    NaN-safe per cell. Returns (total_count, comp_array).
    """
    nt, nz, ny, nx = field_4d.shape
    n_lags = 2 * sw + 1
    comp = np.zeros((nz, n_lags), dtype=np.float64)
    nvalid = np.zeros((nz, n_lags), dtype=np.float64)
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
                            val = field_4d[it, iz, y, ix]
                            if not np.isnan(val):
                                comp[iz, k] += val
                                nvalid[iz, k] += 1.0

    if total_count > 0:
        for iz in range(nz):
            for k in range(n_lags):
                if nvalid[iz, k] > 0.0:
                    comp[iz, k] /= nvalid[iz, k]
                else:
                    comp[iz, k] = np.nan
    return total_count, comp


@nb.njit
def numba_composite_mask_nb(mask_2d, centers_2d, sw, periodic):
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


@nb.njit
def numba_composite_mask_times_nb(mask_3d, centers_3d, sw, periodic):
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


@nb.njit
def numba_composite_block_sum_nb(field_4d, centers_3d, sw, periodic):
    """
    Accumulate raw (count, comp_sum, nvalid) for a 4D (nt, ny, nz, nx) Dask block.
    Keeping dim_fixed (ny) chunked prevents shuffling the entire domain into one monolith.
    """
    nt, ny, nz, nx = field_4d.shape
    n_lags = 2 * sw + 1
    comp_sum = np.zeros((nz, n_lags), dtype=np.float64)
    nvalid = np.zeros((nz, n_lags), dtype=np.float64)
    count = np.zeros(1, dtype=np.int64)

    for it in range(nt):
        for y in range(ny):
            for x in range(nx):
                if centers_3d[it, y, x]:
                    if not periodic:
                        if x - sw < 0 or x + sw >= nx:
                            continue
                    count[0] += 1
                    for iz in range(nz):
                        for k in range(n_lags):
                            ix = (x + (k - sw)) % nx
                            val = field_4d[it, y, iz, ix]
                            if not np.isnan(val):
                                comp_sum[iz, k] += val
                                nvalid[iz, k] += 1.0

    return count, comp_sum, nvalid


@nb.njit
def numba_composite_mask_block_sum_nb(mask_3d, centers_3d, sw, periodic):
    """
    Accumulate raw (comp_sum, ntot, nvalid, ntrue) for a 3D (nt, ny, nx) Dask block
    while keeping dim2 (ny) and time chunked.
    """
    nt, ny, nx = mask_3d.shape
    n_lags = 2 * sw + 1
    comp_sum = np.zeros(n_lags, dtype=np.float64)
    nvalid = np.zeros(n_lags, dtype=np.float64)
    ntrue = np.zeros(n_lags, dtype=np.float64)
    ntot = np.zeros(1, dtype=np.int64)

    for it in range(nt):
        for y in range(ny):
            for x in range(nx):
                if centers_3d[it, y, x]:
                    if not periodic:
                        if x - sw < 0 or x + sw >= nx:
                            continue
                    ntot[0] += 1
                    for k in range(n_lags):
                        ix = (x + (k - sw)) % nx
                        val = mask_3d[it, y, ix]
                        if not np.isnan(val):
                            nvalid[k] += 1.0
                            if val != 0.0:
                                ntrue[k] += 1.0
                            comp_sum[k] += val

    return comp_sum, ntot, nvalid, ntrue


@nb.njit(nogil=True)
def _numba_hovmoller_sum_nb(field_3d, centers_3d, tw, sw, periodic):
    """
    Accumulate raw Hovmöller composite sum, valid count per lag, and center count over [tw, nt - tw).
    Shared by eager NumPy execution and time-windowed Dask chunk processing.
    """
    nt, ny, nx = field_3d.shape
    n_time_lags = 2 * tw + 1
    n_space_lags = 2 * sw + 1
    hov_sum = np.zeros((n_time_lags, n_space_lags), dtype=np.float64)
    hov_nvalid = np.zeros((n_time_lags, n_space_lags), dtype=np.float64)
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
                        t_curr = it + (dt_idx - tw)
                        for dx_idx in range(n_space_lags):
                            ix = (x + (dx_idx - sw)) % nx
                            val = field_3d[t_curr, y, ix]
                            if not np.isnan(val):
                                hov_sum[dt_idx, dx_idx] += val
                                hov_nvalid[dt_idx, dx_idx] += 1.0

    return count, hov_sum, hov_nvalid


@nb.njit(nogil=True, parallel=True)
def _accumulate_fft_spec_nb(F_fft, C_fft_active, active_t, active_y, n_time_lags):
    """Accumulate cross-spectra across active (t, y) center rows in parallel over time lags."""
    n_active, n_freq = C_fft_active.shape
    spec_sum = np.zeros((n_time_lags, n_freq), dtype=np.complex128)
    for dt_idx in nb.prange(n_time_lags):
        for p in range(n_active):
            tf = active_t[p] + dt_idx
            yf = active_y[p]
            for k in range(n_freq):
                spec_sum[dt_idx, k] += F_fft[tf, yf, k] * C_fft_active[p, k]
    return spec_sum


def _hovmoller_fft_sum(field_3d: np.ndarray, centers_3d: np.ndarray, tw: int, sw: int, periodic: bool):
    """Row-blocked 1D FFT Hovmöller sum along the trailing transect axis."""
    nt, ny, nx = field_3d.shape
    n_time_lags = 2 * tw + 1
    n_space_lags = 2 * sw + 1
    zeros = np.zeros((n_time_lags, n_space_lags), dtype=np.float64)

    if nt <= 2 * tw or (not periodic and 2 * sw >= nx):
        return 0, zeros, zeros.copy()

    c_inner = centers_3d[tw:nt - tw]
    if periodic:
        c_valid = c_inner
    else:
        c_valid = np.zeros_like(c_inner)
        c_valid[:, :, sw:nx - sw] = c_inner[:, :, sw:nx - sw]

    count = int(c_valid.sum())
    if count == 0:
        return 0, zeros, zeros.copy()

    has_nan = bool(np.isnan(field_3d).any())
    n_freq = nx // 2 + 1
    yb = max(1, min(ny, int(8_000_000 // max(1, nt * n_freq))))

    spec_sum = np.zeros((n_time_lags, n_freq), dtype=np.complex128)
    nvalid_spec_sum = np.zeros((n_time_lags, n_freq), dtype=np.complex128) if has_nan else None

    for y0 in range(0, ny, yb):
        y1 = min(y0 + yb, ny)
        c_blk = c_valid[:, y0:y1, :]
        row_has_center = c_blk.any(axis=2)
        if not row_has_center.any():
            continue

        active_t, active_y = np.nonzero(row_has_center)
        c_rows = c_blk[active_t, active_y, :].astype(np.float64)
        C_fft_active = np.conj(sfft.rfft(c_rows, axis=-1))

        f_blk = field_3d[:, y0:y1, :]
        if has_nan:
            nan_mask = np.isnan(f_blk)
            f_clean = np.where(nan_mask, 0.0, f_blk).astype(np.float64)
            v_blk = (~nan_mask).astype(np.float64)
            F_fft = sfft.rfft(f_clean, axis=-1)
            V_fft = sfft.rfft(v_blk, axis=-1)
            spec_sum += _accumulate_fft_spec_nb(F_fft, C_fft_active, active_t, active_y, n_time_lags)
            nvalid_spec_sum += _accumulate_fft_spec_nb(V_fft, C_fft_active, active_t, active_y, n_time_lags)
        else:
            F_fft = sfft.rfft(f_blk.astype(np.float64), axis=-1)
            spec_sum += _accumulate_fft_spec_nb(F_fft, C_fft_active, active_t, active_y, n_time_lags)

    corr_full = sfft.irfft(spec_sum, n=nx, axis=-1)
    hov_sum = np.concatenate([corr_full[:, -sw:], corr_full[:, :sw + 1]], axis=1) if sw > 0 else corr_full[:, :1].copy()

    if has_nan:
        nv_full = sfft.irfft(nvalid_spec_sum, n=nx, axis=-1)
        nv_sliced = np.concatenate([nv_full[:, -sw:], nv_full[:, :sw + 1]], axis=1) if sw > 0 else nv_full[:, :1].copy()
        hov_nvalid = np.rint(nv_sliced)
    else:
        hov_nvalid = np.full((n_time_lags, n_space_lags), float(count), dtype=np.float64)

    return count, hov_sum, hov_nvalid


def _hovmoller_sum(field_3d: np.ndarray, centers_3d: np.ndarray, tw: int, sw: int, periodic: bool):
    """Dispatch Hovmöller sum to FFT for large space windows (sw >= 16) or Numba for small windows."""
    if sw >= 16:
        return _hovmoller_fft_sum(field_3d, centers_3d, int(tw), int(sw), bool(periodic))
    return _numba_hovmoller_sum_nb(field_3d, centers_3d, int(tw), int(sw), bool(periodic))


@nb.njit(nogil=True)
def numba_hovmoller_composite_nb(field_3d, centers_3d, tw, sw, periodic):
    """
    Fast Numba Hovmöller composite of a 3D field (nt, ny, nx) around 3D centers (nt, ny, nx).
    Returns (count, hov_2d).
    """
    count, hov, nvalid = _numba_hovmoller_sum_nb(field_3d, centers_3d, tw, sw, periodic)
    if count > 0:
        n_time_lags, n_space_lags = hov.shape
        for dt_idx in range(n_time_lags):
            for dx_idx in range(n_space_lags):
                if nvalid[dt_idx, dx_idx] > 0.0:
                    hov[dt_idx, dx_idx] /= nvalid[dt_idx, dx_idx]
                else:
                    hov[dt_idx, dx_idx] = np.nan
    return count, hov


def _hovmoller_chunk_worker(field_win: xr.DataArray, centers_win: xr.DataArray, tw: int, sw: int, periodic: bool):
    """Dask delayed worker for a single bounded time window [t0 - tw, t1 + tw)."""
    f_np = _as_float_np(np.asarray(field_win.values))
    c_np = np.asarray(centers_win.values, dtype=bool)
    return _hovmoller_sum(f_np, c_np, int(tw), int(sw), bool(periodic))


def roll_and_slice(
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
    # --- Parameter validation ---
    if not isinstance(arr, xr.DataArray):
        raise TypeError(f"Parameter 'arr' must be an xr.DataArray, got {type(arr).__name__}")
    if not isinstance(dim1, str):
        raise TypeError(f"Parameter 'dim1' must be a str, got {type(dim1).__name__}")
    if dim1 not in arr.dims:
        raise ValueError(f"Dimension '{dim1}' not found in arr.dims: {list(arr.dims)}")
    if not isinstance(ix, (int, np.integer)):
        raise TypeError(f"Parameter 'ix' must be an int, got {type(ix).__name__}")
    if not isinstance(cx, (int, np.integer)):
        raise TypeError(f"Parameter 'cx' must be an int, got {type(cx).__name__}")
    if not isinstance(sw, (int, np.integer)):
        raise TypeError(f"Parameter 'sw' must be an int, got {type(sw).__name__}")
    if sw < 0:
        raise ValueError(f"Parameter 'sw' must be >= 0, got {sw}")
    if not isinstance(nx, (int, np.integer)):
        raise TypeError(f"Parameter 'nx' must be an int, got {type(nx).__name__}")
    if nx <= 0:
        raise ValueError(f"Parameter 'nx' must be > 0, got {nx}")
    if not (0 <= ix < nx):
        raise ValueError(f"Parameter 'ix' ({ix}) must be within [0, nx-1] (nx={nx})")

    if periodic:
        shifted = arr.roll({dim1: cx - ix}, roll_coords=False)
        return shifted.isel({dim1: slice(cx - sw, cx + sw + 1)})
    else:
        i_start = ix - sw
        i_end   = ix + sw + 1
        if i_start < 0 or i_end > nx:
            return None
        return arr.isel({dim1: slice(i_start, i_end)})


def composite(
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
    # --- Parameter validation ---
    if not isinstance(field, xr.DataArray):
        raise TypeError(f"Parameter 'field' must be an xr.DataArray, got {type(field).__name__}")
    if not isinstance(centers, xr.DataArray):
        raise TypeError(f"Parameter 'centers' must be an xr.DataArray, got {type(centers).__name__}")

    for dim_name, arg_name in [
        (dim_transect1, "dim_transect1"),
        (dim_transect2, "dim_transect2"),
        (dim_fixed, "dim_fixed"),
    ]:
        if not isinstance(dim_name, str):
            raise TypeError(f"Parameter '{arg_name}' must be a str, got {type(dim_name).__name__}")
        if dim_name not in field.dims:
            raise ValueError(f"Dimension '{dim_name}' ({arg_name}) not found in field.dims: {list(field.dims)}")

    for dim_name, arg_name in [
        (dim_fixed, "dim_fixed"),
        (dim_transect1, "dim_transect1"),
    ]:
        if dim_name not in centers.dims:
            raise ValueError(f"Dimension '{dim_name}' ({arg_name}) not found in centers.dims: {list(centers.dims)}")

    if field.sizes[dim_transect1] != centers.sizes[dim_transect1]:
        raise ValueError(
            f"Size mismatch along '{dim_transect1}': field has {field.sizes[dim_transect1]}, "
            f"centers has {centers.sizes[dim_transect1]}"
        )
    if field.sizes[dim_fixed] != centers.sizes[dim_fixed]:
        raise ValueError(
            f"Size mismatch along '{dim_fixed}': field has {field.sizes[dim_fixed]}, "
            f"centers has {centers.sizes[dim_fixed]}"
        )

    if dim_transect1 not in field.coords or len(field[dim_transect1]) < 2:
        raise ValueError(
            f"Coordinate '{dim_transect1}' must exist in field and have at least 2 points to compute dx."
        )

    if not isinstance(sw, (int, np.integer)) or sw <= 0:
        raise ValueError(f"Parameter 'sw' must be a positive integer, got {sw}")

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
        field_3d = _as_float_np(field.transpose(dim_transect2, dim_fixed, dim_transect1).values)
        centers_2d = centers.transpose(dim_fixed, dim_transect1).values.astype(bool)

        count, comp_vals = numba_composite_nb(field_3d, centers_2d, int(sw), bool(periodic))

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
        #     sample = roll_and_slice(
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


def composite_times(
    dim_transect1: str,
    dim_transect2: str,
    dim_fixed: str,
    dim_time: str,
    field: xr.DataArray,
    centers: xr.DataArray,
    sw: int,
    periodic: bool = True,
    verbose: bool = True,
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

    Returns
    -------
    count : int
        Total number of center points composited.

    comp : xr.DataArray, shape (dim_transect2, dim_transect1)
        Composited array.
    """
    # --- Parameter validation ---
    if not isinstance(field, xr.DataArray):
        raise TypeError(f"Parameter 'field' must be an xr.DataArray, got {type(field).__name__}")
    if not isinstance(centers, xr.DataArray):
        raise TypeError(f"Parameter 'centers' must be an xr.DataArray, got {type(centers).__name__}")

    for dim_name, arg_name in [
        (dim_transect1, "dim_transect1"),
        (dim_transect2, "dim_transect2"),
        (dim_fixed, "dim_fixed"),
        (dim_time, "dim_time"),
    ]:
        if not isinstance(dim_name, str):
            raise TypeError(f"Parameter '{arg_name}' must be a str, got {type(dim_name).__name__}")
        if dim_name not in field.dims:
            raise ValueError(f"Dimension '{dim_name}' ({arg_name}) not found in field.dims: {list(field.dims)}")

    for dim_name, arg_name in [
        (dim_time, "dim_time"),
        (dim_fixed, "dim_fixed"),
        (dim_transect1, "dim_transect1"),
    ]:
        if dim_name not in centers.dims:
            raise ValueError(f"Dimension '{dim_name}' ({arg_name}) not found in centers.dims: {list(centers.dims)}")

    for d in [dim_time, dim_fixed, dim_transect1]:
        if field.sizes[d] != centers.sizes[d]:
            raise ValueError(
                f"Size mismatch along dimension '{d}': field has {field.sizes[d]}, "
                f"centers has {centers.sizes[d]}"
            )

    if dim_transect1 not in field.coords or len(field[dim_transect1]) < 2:
        raise ValueError(
            f"Coordinate '{dim_transect1}' must exist in field and have at least 2 points to compute dx."
        )

    if not isinstance(sw, (int, np.integer)) or sw <= 0:
        raise ValueError(f"Parameter 'sw' must be a positive integer, got {sw}")

    try:
        show_timer = util.should_log_time(verbose, field, centers)
        if show_timer:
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

        if util.is_dask(field) or util.is_dask(centers):
            # Lazy Dask path: keep dim_time and dim_fixed chunked so large 3D domains are not shuffled into a single block
            f_c = util.ensure_core_dim_unchunked(
                _as_float_da(field).transpose(dim_time, dim_fixed, dim_transect2, dim_transect1),
                [dim_transect2, dim_transect1],
                max_chunk_bytes=512 * 1024 * 1024,
            )
            c_c = centers.transpose(dim_time, dim_fixed, dim_transect1).astype(bool).chunk({
                dim_time: f_c.chunksizes[dim_time],
                dim_fixed: f_c.chunksizes[dim_fixed],
                dim_transect1: -1,
            })
            nz = f_c.sizes[dim_transect2]
            n_lags = len(x_lags)
            f_del = f_c.data.to_delayed()
            c_del = c_c.data.to_delayed()
            blk_fn = dask.delayed(numba_composite_block_sum_nb, nout=3)
            cnt_parts, sum_parts, nv_parts = [], [], []
            for it_b in range(f_del.shape[0]):
                for iy_b in range(f_del.shape[1]):
                    cnt_d, sum_d, nv_d = blk_fn(
                        f_del[it_b, iy_b, 0, 0], c_del[it_b, iy_b, 0], int(sw), bool(periodic)
                    )
                    cnt_parts.append(da.from_delayed(cnt_d, shape=(1,), dtype=np.int64))
                    sum_parts.append(da.from_delayed(sum_d, shape=(nz, n_lags), dtype=np.float64))
                    nv_parts.append(da.from_delayed(nv_d, shape=(nz, n_lags), dtype=np.float64))

            tot_cnt_da = da.concatenate(cnt_parts).sum()
            tot_sum_da = da.stack(sum_parts).sum(axis=0)
            tot_nv_da = da.stack(nv_parts).sum(axis=0)
            comp_da = da.where(tot_nv_da > 0, tot_sum_da / da.where(tot_nv_da > 0, tot_nv_da, 1.0), np.nan)

            count_tot = xr.DataArray(tot_cnt_da, dims=(), name="count")
            comp = xr.DataArray(
                comp_da,
                dims=(dim_transect2, dim_transect1),
                coords={dim_transect2: z, dim_transect1: x_lags},
                name="comp",
                attrs={
                    "long_name": f"{field.name.strip() if field.name else 'field'} composite",
                    "units": field.attrs.get("units", "").strip(),
                },
            )
        else:
            # Fast Numba path for in-memory NumPy arrays
            field_4d = _as_float_np(field.transpose(dim_time, dim_transect2, dim_fixed, dim_transect1).values)
            centers_3d = centers.transpose(dim_time, dim_fixed, dim_transect1).values.astype(bool)

            count_tot, comp_vals = numba_composite_times_nb(field_4d, centers_3d, int(sw), bool(periodic))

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
        #     count0, comp0 = composite(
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

        if show_timer:
            print(f"Composite... Done\t({timeit.default_timer() - start_time:.2f}s)")

        return count_tot, comp
    except Exception:
        print(f"composite_times failed\n{traceback.format_exc()}")
        return None, None


def composite_mask(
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
    # --- Parameter validation ---
    if not isinstance(mask, xr.DataArray):
        raise TypeError(f"Parameter 'mask' must be an xr.DataArray, got {type(mask).__name__}")
    if not isinstance(centers, xr.DataArray):
        raise TypeError(f"Parameter 'centers' must be an xr.DataArray, got {type(centers).__name__}")

    for dim_name, arg_name in [(dim1, "dim1"), (dim2, "dim2")]:
        if not isinstance(dim_name, str):
            raise TypeError(f"Parameter '{arg_name}' must be a str, got {type(dim_name).__name__}")
        if dim_name not in mask.dims:
            raise ValueError(f"Dimension '{dim_name}' ({arg_name}) not found in mask.dims: {list(mask.dims)}")
        if dim_name not in centers.dims:
            raise ValueError(f"Dimension '{dim_name}' ({arg_name}) not found in centers.dims: {list(centers.dims)}")

    for d in [dim1, dim2]:
        if mask.sizes[d] != centers.sizes[d]:
            raise ValueError(
                f"Size mismatch along dimension '{d}': mask has {mask.sizes[d]}, "
                f"centers has {centers.sizes[d]}"
            )

    if dim1 not in mask.coords or len(mask[dim1]) < 2:
        raise ValueError(
            f"Coordinate '{dim1}' must exist in mask and have at least 2 points to compute dx."
        )

    if not isinstance(sw, (int, np.integer)) or sw <= 0:
        raise ValueError(f"Parameter 'sw' must be a positive integer, got {sw}")

    if min_frac_valid is not None:
        if not isinstance(min_frac_valid, (int, float, np.floating, np.integer)) or not (0.0 <= min_frac_valid <= 1.0):
            raise ValueError(f"Parameter 'min_frac_valid' must be between 0.0 and 1.0, got {min_frac_valid}")

    try:
        if verbose:
            start_time = timeit.default_timer()
            print("composite mask...", end="\r")

        x  = mask[dim1]
        nx = len(x)
        if (sw is None) or (np.abs(sw) >= nx // 2):
            print(f"space window ({sw}) > nx//2 ({nx//2}), setting it to {nx//2-1}")
            sw = nx // 2 - 1

        mask_2d = _as_float_np(mask.transpose(dim2, dim1).values)
        centers_2d = centers.transpose(dim2, dim1).values.astype(bool)

        comp, n, nvalid, ntrue = numba_composite_mask_nb(mask_2d, centers_2d, int(sw), bool(periodic))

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
        #     sample = roll_and_slice(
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


def composite_mask_times(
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
    ) -> tuple[xr.DataArray | None, int, xr.DataArray | None, xr.DataArray | None]:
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
    # --- Parameter validation ---
    if not isinstance(mask, xr.DataArray):
        raise TypeError(f"Parameter 'mask' must be an xr.DataArray, got {type(mask).__name__}")
    if not isinstance(centers, xr.DataArray):
        raise TypeError(f"Parameter 'centers' must be an xr.DataArray, got {type(centers).__name__}")

    for dim_name, arg_name in [(dim1, "dim1"), (dim2, "dim2"), (dim_time, "dim_time")]:
        if not isinstance(dim_name, str):
            raise TypeError(f"Parameter '{arg_name}' must be a str, got {type(dim_name).__name__}")
        if dim_name not in mask.dims:
            raise ValueError(f"Dimension '{dim_name}' ({arg_name}) not found in mask.dims: {list(mask.dims)}")
        if dim_name not in centers.dims:
            raise ValueError(f"Dimension '{dim_name}' ({arg_name}) not found in centers.dims: {list(centers.dims)}")

    for d in [dim1, dim2, dim_time]:
        if mask.sizes[d] != centers.sizes[d]:
            raise ValueError(
                f"Size mismatch along dimension '{d}': mask has {mask.sizes[d]}, "
                f"centers has {centers.sizes[d]}"
            )

    if dim1 not in mask.coords or len(mask[dim1]) < 2:
        raise ValueError(
            f"Coordinate '{dim1}' must exist in mask and have at least 2 points to compute dx."
        )

    if not isinstance(sw, (int, np.integer)) or sw <= 0:
        raise ValueError(f"Parameter 'sw' must be a positive integer, got {sw}")

    if min_frac_valid is not None:
        if not isinstance(min_frac_valid, (int, float, np.floating, np.integer)) or not (0.0 <= min_frac_valid <= 1.0):
            raise ValueError(f"Parameter 'min_frac_valid' must be between 0.0 and 1.0, got {min_frac_valid}")

    try:
        show_timer = util.should_log_time(verbose, mask, centers)
        if show_timer:
            start_time = timeit.default_timer()
            print("composite mask...", end="\r")

        x  = mask[dim1]
        nx = len(x)
        dx = x[1] - x[0]
        if (sw is None) or (np.abs(sw) >= nx // 2):
            print(f"space window ({sw}) > nx//2 ({nx//2}), setting it to {nx//2-1}")
            sw = nx // 2 - 1
        x_lags = np.arange(-sw * dx, sw * dx + dx / 2, dx)

        if util.is_dask(mask) or util.is_dask(centers):
            # Lazy Dask path: keep dim_time and dim2 chunked while compositing along dim1
            m_c = util.ensure_core_dim_unchunked(
                _as_float_da(mask).transpose(dim_time, dim2, dim1), [dim1],
                max_chunk_bytes=512 * 1024 * 1024,
            )
            c_c = centers.transpose(dim_time, dim2, dim1).astype(bool).chunk({
                dim_time: m_c.chunksizes[dim_time],
                dim2: m_c.chunksizes[dim2],
                dim1: -1,
            })
            n_lags = len(x_lags)
            m_del = m_c.data.to_delayed()
            c_del = c_c.data.to_delayed()
            blk_fn = dask.delayed(numba_composite_mask_block_sum_nb, nout=4)
            sum_parts, cnt_parts, nv_parts, nt_parts = [], [], [], []
            for it_b in range(m_del.shape[0]):
                for iy_b in range(m_del.shape[1]):
                    s_d, n_d, nv_d, nt_d = blk_fn(
                        m_del[it_b, iy_b, 0], c_del[it_b, iy_b, 0], int(sw), bool(periodic)
                    )
                    sum_parts.append(da.from_delayed(s_d, shape=(n_lags,), dtype=np.float64))
                    cnt_parts.append(da.from_delayed(n_d, shape=(1,), dtype=np.int64))
                    nv_parts.append(da.from_delayed(nv_d, shape=(n_lags,), dtype=np.float64))
                    nt_parts.append(da.from_delayed(nt_d, shape=(n_lags,), dtype=np.float64))

            comp_sum = xr.DataArray(da.stack(sum_parts).sum(axis=0), dims=(dim1,), coords={dim1: x_lags})
            ntot = xr.DataArray(da.concatenate(cnt_parts).sum(), dims=())
            nvalid_tot = xr.DataArray(da.stack(nv_parts).sum(axis=0), dims=(dim1,), coords={dim1: x_lags})
            ntrue_tot = xr.DataArray(da.stack(nt_parts).sum(axis=0), dims=(dim1,), coords={dim1: x_lags})

            if average:
                comp_out = xr.where(nvalid_tot > 0, comp_sum / nvalid_tot.where(nvalid_tot > 0), np.nan)
            else:
                comp_out = comp_sum

            if min_frac_valid is not None:
                frac_valid = nvalid_tot / ntot.where(ntot > 0)
                comp_out = comp_out.where(frac_valid >= min_frac_valid)
            if mask_zeros:
                comp_out = comp_out.where(comp_out != 0)

            comp_out = comp_out.drop_vars([c for c in comp_out.coords if c != dim1], errors="ignore").rename("comp_mask").assign_attrs({
                "long_name": f"{mask.name.strip() if mask.name else 'mask'} composite",
                "units": mask.attrs.get("units", "").strip(),
            })
            nvalid_tot = nvalid_tot.drop_vars([c for c in nvalid_tot.coords if c != dim1], errors="ignore").rename("nvalid").assign_attrs({
                "long_name": "number of valid transects per x_lag (summed over time)",
            })
            ntrue_tot = ntrue_tot.drop_vars([c for c in ntrue_tot.coords if c != dim1], errors="ignore").rename("ntrue").assign_attrs({
                "long_name": "number of True transects per x_lag (summed over time)",
            })
            if show_timer:
                print(f"composite mask... Done	({timeit.default_timer() - start_time:.2f}s)")
            return comp_out, ntot, nvalid_tot, ntrue_tot

        # Fast Numba path for in-memory NumPy arrays
        mask_3d = _as_float_np(mask.transpose(dim_time, dim2, dim1).values)
        centers_3d = centers.transpose(dim_time, dim2, dim1).values.astype(bool)

        comp_sum, ntot, nvalid_tot, ntrue_tot = numba_composite_mask_times_nb(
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
        #     comp0, n0, nvalid0, ntrue0 = composite_mask(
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

        if show_timer:
            print(f"composite mask... Done\t({timeit.default_timer() - start_time:.2f}s)")

        return comp, ntot, nvalid, ntrue
    except Exception:
        print(f"composite_mask_times failed\n{traceback.format_exc()}")
        return None, 0, None, None


def wlift(
        dim_x: str,
        dim_z: str,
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
        xgrid_position: str = "edge",
        zgrid_position: str = "midpoint",
        grid_staggered: bool = True,
        verbose: bool = True,
        ):
    """
    Compute cold pool lifting velocity and characteristics from composites.

    Parameters
    ----------
    dim_x : str
        Dimension name for x.

    dim_z : str
        Dimension name for z.

    x : xr.DataArray
        Coordinate array for x.

    z : xr.DataArray
        Coordinate array for z.

    U_profile : xr.DataArray
        Vertical profile of horizontal wind speed.

    comp_u : xr.DataArray
        Composite zonal velocity.

    comp_v : xr.DataArray
        Composite meridional velocity.

    comp_w : xr.DataArray
        Composite vertical velocity.

    comp_hcp : xr.DataArray
        Composite cold pool height.

    zwlift : float, optional
        Height at which lifting is evaluated. If None, uses max of comp_hcp.

    zshear : float, default: 1000
        Height up to which vertical wind shear is computed (m).

    shear_threshold : float, default: 1
        Shear threshold to distinguish shear vs density current regime (m/s / km).

    nx : int, default: 2
        Number of grid points in x over which to average lifting properties.

    xgrid_position : str, default: "edge"
        Coordinate position for x ("edge" or "midpoint").

    zgrid_position : str, default: "midpoint"
        Coordinate position for z ("edge" or "midpoint").

    grid_staggered : bool, default: True
        Set to True if winds are staggered on cell interfaces (C-grid).
        If True, comp_w is evaluated at the interface closest to zwlift.

    verbose : bool, default: True
        Whether to print informational messages.
    """

    util.check_option(xgrid_position, ("edge", "midpoint"), "xgrid_position")
    util.check_option(zgrid_position, ("edge", "midpoint"), "zgrid_position")
    util.check_type(grid_staggered, bool, "grid_staggered")

    # --- Parameter validation ---
    for da, da_name in [
        (x, "x"), (z, "z"), (U_profile, "U_profile"),
        (comp_u, "comp_u"), (comp_v, "comp_v"), (comp_w, "comp_w")
    ]:
        if not isinstance(da, xr.DataArray):
            raise TypeError(f"Parameter '{da_name}' must be an xr.DataArray, got {type(da).__name__}")

    if comp_hcp is not None and not isinstance(comp_hcp, xr.DataArray):
        raise TypeError(f"Parameter 'comp_hcp' must be an xr.DataArray or None, got {type(comp_hcp).__name__}")

    for dim_name, arg_name in [(dim_x, "dim_x"), (dim_z, "dim_z")]:
        if not isinstance(dim_name, str):
            raise TypeError(f"Parameter '{arg_name}' must be a str, got {type(dim_name).__name__}")

    if dim_z not in U_profile.dims:
        raise ValueError(f"Dimension '{dim_z}' (dim_z) not found in U_profile.dims: {list(U_profile.dims)}")

    for da, da_name in [(comp_u, "comp_u"), (comp_v, "comp_v"), (comp_w, "comp_w")]:
        for dim_name, arg_name in [(dim_z, "dim_z"), (dim_x, "dim_x")]:
            if dim_name not in da.dims:
                raise ValueError(f"Dimension '{dim_name}' ({arg_name}) not found in {da_name}.dims: {list(da.dims)}")

    if len(x) < 2:
        raise ValueError(f"Coordinate 'x' must have at least 2 points, got length {len(x)}")
    if len(z) < 2:
        raise ValueError(f"Coordinate 'z' must have at least 2 points, got length {len(z)}")

    if not isinstance(nx, (int, np.integer)) or nx < 1:
        raise ValueError(f"Parameter 'nx' must be an integer >= 1, got {nx}")
    if not isinstance(zshear, (int, float, np.floating, np.integer)) or zshear <= 0:
        raise ValueError(f"Parameter 'zshear' must be a positive number, got {zshear}")
    if not isinstance(shear_threshold, (int, float, np.floating, np.integer)) or shear_threshold < 0:
        raise ValueError(f"Parameter 'shear_threshold' must be >= 0, got {shear_threshold}")

    # ----------------------------------------------------------------------------------
    # Step 1: Low-level vertical wind shear calculation
    # ----------------------------------------------------------------------------------
    # Compute low-level vertical shear of the ambient horizontal wind up to zshear (m).
    # This distinguishes between:
    #   - Negative shear regime (shear <= -shear_threshold): lifting on upshear (left) front
    #   - Positive shear regime (shear >= shear_threshold): lifting on downshear (right) front
    #   - Weak shear regime (|shear| < shear_threshold): symmetric cold pool, evaluate both flanks
    if bool((z >= zshear).any()):
        izshear = int(np.argmax((z >= zshear).values)) + 1
    else:
        if verbose:
            print(f"Warning (wlift): No z >= zshear ({zshear}m) found in z coordinate, setting izshear to len(z)")
        izshear = len(z)

    profile = U_profile.isel({dim_z: slice(0, izshear)})
    if any(util.is_dask(a) for a in (profile, comp_u, comp_v, comp_w, comp_hcp) if a is not None):
        if comp_hcp is not None:
            profile, comp_u, comp_v, comp_w, comp_hcp = dask.compute(
                profile, comp_u, comp_v, comp_w, comp_hcp
            )
        else:
            profile, comp_u, comp_v, comp_w = dask.compute(
                profile, comp_u, comp_v, comp_w
            )

    if len(profile[dim_z]) >= 2:
        shear = float(util.safe_differentiate(profile, dim_z).mean()) * 1e3  # m/s per km
    else:
        # Single vertical cell >= zshear: evaluate shear from surface (U=0 at z=0) across the first cell
        z0 = float(profile[dim_z].values[0])
        u0 = float(profile.values[0])
        shear = float((u0 / z0) * 1e3) if z0 > 0 else 0.0

    # ----------------------------------------------------------------------------------
    # Step 2: Grid resolution and physical cell interface boundaries
    # ----------------------------------------------------------------------------------
    dx = float(util.dz(x, zgrid_position=xgrid_position)[0])
    dz = util.dz(z, zgrid_position=zgrid_position)
    x_width = float(nx * dx)

    # Reconstruct vertical cell interfaces (z_edges)
    # - "edge": coordinate z already represents cell interfaces
    # - "midpoint": reconstruct cell boundaries between midpoints (with surface boundary at 0)
    z_vals = z.values if isinstance(z, xr.DataArray) else np.asarray(z)
    if zgrid_position == "edge":
        z_edges = z_vals
    elif zgrid_position == "midpoint":
        z_bot_surface = 0.0 if z_vals[0] >= 0.0 else z_vals[0] - (z_vals[1] - z_vals[0]) / 2.0
        z_edges = np.concatenate([
            [z_bot_surface],
            (z_vals[1:] + z_vals[:-1]) / 2.0,
            [z_vals[-1] + (z_vals[-1] - z_vals[-2]) / 2.0]
        ])

    # ----------------------------------------------------------------------------------
    # Step 3: Determine lifting altitude and vertical levels (i_zwlift, i_w, zbot, z_height)
    # ----------------------------------------------------------------------------------
    # If zwlift is None, default to the maximum height of the cold pool (hcp)
    hcp_vals = comp_hcp.values if comp_hcp is not None else None
    if zwlift is None:
        if hcp_vals is not None and not bool(np.all(np.isnan(hcp_vals))):
            zwlift = float(np.nanmax(hcp_vals))
        elif verbose:
            print("Warning (wlift): zwlift is None and comp_hcp is all NaN, cannot determine zwlift.")

    if zwlift is not None and not np.isnan(zwlift):
        # Closest grid level to zwlift for cell index i_zwlift
        raw_i_zwlift = int(util.find_nearest_index(z, zwlift, dim=dim_z))
        i_zwlift = min(raw_i_zwlift, len(dz) - 1)

        if grid_staggered:
            # Vertical wind w is stored on bottom cell interfaces; w at the top of cell i_zwlift is at i_zwlift + 1
            n_w = len(comp_w[dim_z])
            i_w = min(i_zwlift + 1, n_w - 1)
            zw_taken = float(z_edges[min(i_w, len(z_edges) - 1)])

            if i_w == 0:
                zbot = 0.0
                z_height = float(z_vals[0])
            elif i_w < len(z_vals):
                zbot = float(z_vals[i_w - 1])
                z_height = float(z_vals[i_w] - z_vals[i_w - 1])
            else:
                zbot = float(z_vals[-1])
                z_height = float(dz[-1])
        else:
            # Vertical wind w is collocated with scalars on the midpoint grid
            i_w = i_zwlift
            zw_taken = float(z_vals[i_w])
            zbot = float(z_edges[i_zwlift])
            z_height = float(dz[i_zwlift])
    else:
        # Fallback if zwlift could not be determined
        i_zwlift = 0
        i_w = 0
        zbot = 0.0
        z_height = float(dz[0])
        zw_taken = float(z_edges[0]) if grid_staggered else float(z_vals[0])

    # ----------------------------------------------------------------------------------
    # Step 4: Horizontal lifting positions along the cold pool front
    # ----------------------------------------------------------------------------------
    ix = np.where(~np.isnan(hcp_vals))[0] if hcp_vals is not None else np.array([], dtype=int)

    if len(ix) == 0:
        if verbose:
            print("Warning (wlift): comp_hcp has no valid values (all NaN), cannot determine lifting position; returning NaNs.")
        return (
            dx, dz, None, None, i_zwlift,
            None, None, x_width, zbot, z_height,
            np.nan, np.nan, np.nan, np.nan,
            None, None, None, None,
            np.nan
        )

    # Left flank (upshear front): 1 grid point ahead of the cold pool boundary
    ix_left = max(0, ix[0] - 1)
    # Right flank (downshear front): nx grid points at the trailing boundary
    ix_right = ix[0] if len(ix) < nx else ix[-nx]

    # Select lifting front(s) depending on the environmental shear regime
    if shear <= -shear_threshold:
        ix_wlift1 = ix_left
        ix_wlift2 = None
    elif shear >= shear_threshold:
        ix_wlift1 = ix_right
        ix_wlift2 = None
    else:
        ix_wlift1 = ix_left
        ix_wlift2 = ix_right

    # Horizontal origin for the box:
    # - If xgrid_position == "edge", x[ix] is already the cell's left boundary.
    # - If xgrid_position == "midpoint", x[ix] is the cell center, so shift by -dx/2 to center the box.
    x_shift = 0.0 if xgrid_position == "edge" else (float(dx) / 2.0)
    xleft1 = float(x[ix_wlift1]) - x_shift
    xleft2 = float(x[ix_wlift2]) - x_shift if ix_wlift2 is not None else None

    # ----------------------------------------------------------------------------------
    # Step 5: Velocity extraction across nx grid points
    # ----------------------------------------------------------------------------------
    def _extract_velocity(ix_start):
        """Extract spatial mean horizontal and vertical velocities over nx points."""
        x_slice = slice(ix_start, ix_start + nx)
        u_val = float(comp_u.isel({dim_z: i_zwlift, dim_x: x_slice}).mean())
        v_val = float(comp_v.isel({dim_z: i_zwlift, dim_x: x_slice}).mean())
        w_val = float(comp_w.isel({dim_z: i_w, dim_x: x_slice}).mean())
        mag   = float(np.sqrt(u_val**2 + v_val**2 + w_val**2))
        return u_val, v_val, w_val, mag

    ulift1, vlift1, wlift1, Ulift1 = _extract_velocity(ix_wlift1)

    if ix_wlift2 is not None:
        ulift2, vlift2, wlift2, Ulift2 = _extract_velocity(ix_wlift2)
        Ulift = (Ulift1 + Ulift2) / 2.0
    else:
        ulift2, vlift2, wlift2, Ulift2 = None, None, None, None
        Ulift = Ulift1

    return (
        dx, dz, ix_wlift1, ix_wlift2, i_zwlift,
        xleft1, xleft2, x_width, zbot, z_height,
        ulift1, vlift1, wlift1, Ulift1,
        ulift2, vlift2, wlift2, Ulift2,
        Ulift
    )


def hovmoller_composite(
    field: xr.DataArray,
    centers: xr.DataArray,
    dim_time: str,
    dim_transect: str,
    dim_fixed: str,
    tw: int | None = None,
    sw: int | None = None,
    periodic: bool = True,
    verbose: bool = True,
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

    Returns
    -------
    hov : xr.DataArray, shape (2tw+1, 2sw+1)
        Composite Hovmöller, dims (dim_time, dim_transect).

    count : int
        Number of center points composited.
    """
    # --- Parameter validation ---
    if not isinstance(field, xr.DataArray):
        raise TypeError(f"Parameter 'field' must be an xr.DataArray, got {type(field).__name__}")
    if not isinstance(centers, xr.DataArray):
        raise TypeError(f"Parameter 'centers' must be an xr.DataArray, got {type(centers).__name__}")

    for dim_name, arg_name in [
        (dim_time, "dim_time"),
        (dim_transect, "dim_transect"),
        (dim_fixed, "dim_fixed"),
    ]:
        if not isinstance(dim_name, str):
            raise TypeError(f"Parameter '{arg_name}' must be a str, got {type(dim_name).__name__}")
        if dim_name not in field.dims:
            raise ValueError(f"Dimension '{dim_name}' ({arg_name}) not found in field.dims: {list(field.dims)}")
        if dim_name not in centers.dims:
            raise ValueError(f"Dimension '{dim_name}' ({arg_name}) not found in centers.dims: {list(centers.dims)}")

    for d in [dim_time, dim_fixed, dim_transect]:
        if field.sizes[d] != centers.sizes[d]:
            raise ValueError(
                f"Size mismatch along dimension '{d}': field has {field.sizes[d]}, "
                f"centers has {centers.sizes[d]}"
            )

    if dim_time not in field.coords or len(field[dim_time]) < 2:
        raise ValueError(
            f"Coordinate '{dim_time}' must exist in field and have at least 2 points to compute dt."
        )
    if dim_transect not in field.coords or len(field[dim_transect]) < 2:
        raise ValueError(
            f"Coordinate '{dim_transect}' must exist in field and have at least 2 points to compute dx."
        )

    if tw is not None and (not isinstance(tw, (int, np.integer)) or tw <= 0):
        raise ValueError(f"Parameter 'tw' must be a positive integer or None, got {tw}")
    if sw is not None and (not isinstance(sw, (int, np.integer)) or sw <= 0):
        raise ValueError(f"Parameter 'sw' must be a positive integer or None, got {sw}")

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
        dt_raw = time[1] - time[0]
        if isinstance(dt_raw, np.timedelta64):
            dt = float(dt_raw / np.timedelta64(1, "s"))
        else:
            dt = float(dt_raw)

        if (tw is None) or (np.abs(tw) >= nt // 2):
            print(f"time window ({tw}) > nt//2 ({nt//2}), setting it to {nt//2-1}")
            tw = len(field[dim_time]) // 2 - 1
        
        if (sw is None) or (np.abs(sw) >= nx // 2):
            print(f"space window ({sw}) > nx//2 ({nx//2}), setting it to {nx//2-1}")
            sw = len(field[dim_transect]) // 2 - 1

        time_lags     = np.arange(-tw * dt, tw * dt + dt / 2, dt)
        transect_lags = np.arange(-sw * dx, sw * dx + dx / 2, dx)

        if util.is_dask(field) or util.is_dask(centers):
            # Stream bounded time windows through Dask so huge 3D fields are never materialized in RAM at once
            f_t = field.transpose(dim_time, dim_fixed, dim_transect)
            c_t = centers.transpose(dim_time, dim_fixed, dim_transect)
            time_chunks = f_t.chunks[0] if util.is_dask(f_t) else (nt,)
            t_starts = []
            pos = 0
            for blk in time_chunks:
                t_starts.append((pos, pos + blk))
                pos += blk

            win_ranges = []
            for t0, t1 in t_starts:
                w0 = max(t0, tw)
                w1 = min(t1, nt - tw)
                if w0 >= w1:
                    continue
                win_ranges.append((w0 - tw, w1 + tw))

            if not win_ranges:
                count = 0
                hov_vals = np.zeros((len(time_lags), len(transect_lags)), dtype=np.float64)
            else:
                min_lo = min(lo for lo, _ in win_ranges)
                max_hi = max(hi for _, hi in win_ranges)
                total_steps = sum(hi - lo for lo, hi in win_ranges)
                # Avoid fetching overlapping halo slices multiple times when chunks are coarse
                if len(win_ranges) == 1 or (total_steps > (max_hi - min_lo) and (max_hi - min_lo) <= 128):
                    single_slice = slice(min_lo, max_hi)
                    f_sub_np, c_sub_np = dask.compute(
                        _as_float_da(f_t.isel({dim_time: single_slice})).data,
                        c_t.isel({dim_time: single_slice}).astype(bool).data,
                    )
                    count, hov_sum, hov_nvalid = _hovmoller_sum(
                        f_sub_np, c_sub_np, int(tw), int(sw), bool(periodic)
                    )
                    if count > 0:
                        with np.errstate(invalid="ignore", divide="ignore"):
                            hov_vals = np.where(hov_nvalid > 0.0, hov_sum / hov_nvalid, np.nan)
                    else:
                        hov_vals = hov_sum
                else:
                    tasks = [
                        dask.delayed(_hovmoller_chunk_worker)(
                            f_t.isel({dim_time: slice(lo, hi)}),
                            c_t.isel({dim_time: slice(lo, hi)}),
                            int(tw),
                            int(sw),
                            bool(periodic),
                        )
                        for lo, hi in win_ranges
                    ]
                    results = dask.compute(*tasks)
                    count = int(sum(c for c, _, _ in results))
                    hov_sum = np.sum([h for _, h, _ in results], axis=0)
                    hov_nvalid = np.sum([nv for _, _, nv in results], axis=0)
                    if count > 0:
                        with np.errstate(invalid="ignore", divide="ignore"):
                            hov_vals = np.where(hov_nvalid > 0.0, hov_sum / hov_nvalid, np.nan)
                    else:
                        hov_vals = hov_sum
        else:
            # Fast Numba path (preserving existing float32/float64 precision without copy)
            field_3d = _as_float_np(field.transpose(dim_time, dim_fixed, dim_transect).values)
            centers_3d = centers.transpose(dim_time, dim_fixed, dim_transect).values.astype(bool)

            count, hov_sum, hov_nvalid = _hovmoller_sum(
                field_3d, centers_3d, int(tw), int(sw), bool(periodic)
            )
            if count > 0:
                with np.errstate(invalid="ignore", divide="ignore"):
                    hov_vals = np.where(hov_nvalid > 0.0, hov_sum / hov_nvalid, np.nan)
            else:
                hov_vals = hov_sum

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
        #         excerpt = roll_and_slice(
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


def find_angle_by_ray_integration(
    field: np.ndarray | xr.DataArray,
    coord_y: np.ndarray = None,
    coord_x: np.ndarray = None,
    dim_y: str = None,
    dim_x: str = None,
    s_min: float = -100.0,
    s_max: float = 100.0,
    ns: int = 241,
    y_core_mask: float = 0.0,
    x_core_mask: float = 0.0,
    snr_threshold: float = 2.5,
    cpr_threshold: float = 0.65,
    plot_kw: dict = None,
) -> tuple[float, float, bool, dict]:
    """
    Extracts the dominant linear orientation/slope dx/dy from any 2D field using Ray Integration.

    Integrates a 2D field F(y, x) along linear trial rays x(y) = s * y passing through the origin (0, 0)
    over a trial slope sweep s in [s_min, s_max]. Evaluates the 1D velocity/slope spectrum S(s),
    sub-grid peak position, Signal-to-Noise Ratio (SNR), analytical measurement uncertainty (sigma_s),
    and Competing Peak Ratio (CPR).

    Parameters
    ----------
    field : np.ndarray or xr.DataArray, shape (Ny, Nx)
        2D input array or xarray DataArray.
    coord_y : np.ndarray, optional
        1D coordinate array along vertical axis y (length Ny). 
        Required if field is a NumPy array.
    coord_x : np.ndarray, optional
        1D coordinate array along horizontal axis x (length Nx). 
        Required if field is a NumPy array.
    dim_y : str, optional
        Name of y dimension if field is an xr.DataArray.
    dim_x : str, optional
        Name of x dimension if field is an xr.DataArray.
    s_min : float, default -100.0
        Minimum trial slope dx/dy to evaluate.
    s_max : float, default 100.0
        Maximum trial slope dx/dy to evaluate.
    ns : int, default 241
        Number of trial slope samples in [s_min, s_max].
    y_core_mask : float, default 0.0
        Half-height around y=0 of the 2D central exclusion box.
    x_core_mask : float, default 0.0
        Half-width around x=0 of the 2D central exclusion box.
        Only points simultaneously inside |y| <= y_core 
        and |x| <= x_core are excluded.
    snr_threshold : float, default 2.5
        Minimum peak Signal-to-Noise Ratio (peak above baseline / std) 
        to consider the feature significant.
    cpr_threshold : float, default 0.65
        Maximum Competing Peak Ratio (A2 / A1) allowed before flagging as conflicting propagations.
    plot_kw : dict, optional
        Dictionary of diagnostic plotting options:
        - "plot" : bool, default False
            If True, renders diagnostic 2-panel figure 
            (Spectrum S(s) + 2D Trajectory Map).
        - "xlabel" : str, default "x"
            Label for horizontal axis.
        - "ylabel" : str, default "y"
            Label for vertical axis.
        - "slopelabel" : str, default "Slope dx/dy"
            Label for slope/velocity axis in spectrum plot.
        - "unit" : str, default ""
            Unit suffix string for slope values (e.g. "m/s", "km/h").

    Returns
    -------
    best_slope : float
        Optimal slope dx/dy.
    slope_err : float
        1-sigma analytical measurement uncertainty on the slope.
    is_coherent : bool
        True if the field contains a coherent unidirectional linear streak.
    diagnostic : dict
        Dictionary containing all auxiliary physical & spectral metrics:
        - "signal_to_noise_ratio" : float, Signal-to-Noise Ratio (SNR).
        - "cpr" : float, Competing Peak Ratio (CPR = A2 / A1).
        - "full_width_half_max" : float, Full Width at Half Maximum (FWHM).
        - "persistence" : float, Ray anomaly persistence (0 to 1).
        - "is_conflicting" : bool, True if CPR >= cpr_threshold.
        - "trial_slopes" : np.ndarray, Array of evaluated trial slopes (dx/dy).
        - "slopes_spectrum" : np.ndarray, 1D slant-stack anomaly signal spectrum S(s).
        - "persistence_spectrum" : np.ndarray, 1D persistence spectrum P(s).
        - "background_noise" : float, Baseline background noise level.
        - "peak_amplitude" : float, Discrete maximum spectral amplitude.
        - "sigma_peak" : float, Peak width uncertainty component.
        - "sigma_geom" : float, Geometric resolution floor limit dx / Dy.
        - "sigma_sampling" : float, Discrete slope sweep sampling limit ds / (2*SNR).
    """
    # --- Parameter validation ---
    if not isinstance(field, (xr.DataArray, np.ndarray)):
        raise TypeError(f"Parameter 'field' must be an xr.DataArray or np.ndarray, got {type(field).__name__}")
    if field.ndim != 2:
        raise ValueError(f"Parameter 'field' must be 2-dimensional, got {field.ndim}D shape {field.shape}")

    if not isinstance(s_min, (int, float, np.floating, np.integer)) or not isinstance(s_max, (int, float, np.floating, np.integer)):
        raise TypeError(f"s_min and s_max must be numeric, got types {type(s_min).__name__} and {type(s_max).__name__}")
    if s_min >= s_max:
        raise ValueError(f"s_min ({s_min}) must be less than s_max ({s_max})")

    if not isinstance(ns, (int, np.integer)) or ns < 3:
        raise ValueError(f"Parameter 'ns' must be an integer >= 3, got {ns}")

    if not isinstance(snr_threshold, (int, float, np.floating, np.integer)) or snr_threshold <= 0:
        raise ValueError(f"Parameter 'snr_threshold' must be a positive number, got {snr_threshold}")
    if not isinstance(cpr_threshold, (int, float, np.floating, np.integer)) or not (0 <= cpr_threshold <= 1.0):
        raise ValueError(f"Parameter 'cpr_threshold' must be in [0, 1], got {cpr_threshold}")

    plot_cfg = {
        "plot": False,
        "xlabel": "x",
        "ylabel": "y",
        "slopelabel": "Slope dx/dy",
        "unit": "",
    }
    if plot_kw is not None:
        plot_cfg.update(plot_kw)

    # -------------------------------------------------------------------------
    # 1. Coordinate Validation & Anomaly Extraction
    # -------------------------------------------------------------------------
    # Ensure dimension names exist and extract 1D coordinates
    if isinstance(field, xr.DataArray):
        if dim_y is None or dim_x is None:
            raise ValueError(
                "dim_y and dim_x must be explicitly provided when "
                "field is an xarray DataArray."
                f"Available dimensions: {list(field.dims)}"
            )
        if dim_y not in field.dims:
            raise KeyError(
                f"dim_y='{dim_y}' not found in DataArray dimensions: "
                f"{list(field.dims)}"
            )
        if dim_x not in field.dims:
            raise KeyError(
                f"dim_x='{dim_x}' not found in DataArray dimensions: "
                f"{list(field.dims)}"
            )
        field_transposed = field.transpose(dim_y, dim_x)
        y_vals = field_transposed[dim_y].values.astype(float)
        x_vals = field_transposed[dim_x].values.astype(float)
        # Center around zero-mean anomaly: H' = H - mean(H)
        field_vals = np.asarray(field_transposed.values, dtype=float)
        data_anomaly = field_vals - float(np.nanmean(field_vals))
    else:
        if coord_y is None or coord_x is None:
            raise ValueError("coord_y and coord_x must be provided when field is a NumPy array.")
        if len(coord_y) != field.shape[0] or len(coord_x) != field.shape[1]:
            raise ValueError(
                f"Shape mismatch: field shape is {field.shape}, "
                f"but len(coord_y)={len(coord_y)} and len(coord_x)={len(coord_x)}"
            )
        y_vals = np.asarray(coord_y, dtype=float)
        x_vals = np.asarray(coord_x, dtype=float)
        data_anomaly = np.asarray(field, dtype=float).copy() - np.nanmean(field)

    s_sweep = np.linspace(s_min, s_max, ns)
    ds = float(s_sweep[1] - s_sweep[0])

    # 2D continuous regular grid interpolator for sub-grid ray sampling (replace NaNs with 0.0 zero-anomaly)
    interp_2d = RegularGridInterpolator(
        (y_vals, x_vals), np.nan_to_num(data_anomaly, nan=0.0), bounds_error=False, fill_value=0.0
    )

    # -------------------------------------------------------------------------
    # 2. Linear Ray Integration along straight trial rays x(y) = s * y
    # -------------------------------------------------------------------------
    # For each trial slope s, integrate the anomaly along x(y) = s * y passing
    # through origin (0,0), while excluding points inside the 2D central core box.
    ray_spectrum = np.zeros(len(s_sweep))
    persistence_spectrum = np.zeros(len(s_sweep))
    for i_s, s_val in enumerate(s_sweep):
        x_ray = s_val * y_vals
        # Exclude points inside the 2D core box (|y| <= y_core and |x| <= x_core)
        is_outside_core = ~((np.abs(y_vals) <= y_core_mask) & (np.abs(x_ray) <= x_core_mask))
        
        y_active = y_vals[is_outside_core]
        x_active = x_ray[is_outside_core]
        
        if len(y_active) > 0:
            pts = np.column_stack([y_active, x_active])
            samples = interp_2d(pts)
            # S(s): mean ray anomaly along the trial trajectory
            ray_spectrum[i_s] = float(np.nanmean(samples))
            # P(s): proportion of ray samples maintaining positive anomaly
            persistence_spectrum[i_s] = float(np.sum(samples > 0) / len(samples))
        else:
            ray_spectrum[i_s] = 0.0
            persistence_spectrum[i_s] = 0.0

    # -------------------------------------------------------------------------
    # 3. Peak Detection & Signal-to-Noise Ratio (SNR)
    # -------------------------------------------------------------------------
    # Find all distinct local maxima on S(s)
    spectrum_clean = np.nan_to_num(ray_spectrum - np.nanmin(ray_spectrum), nan=0.0)
    peaks_idx, props = find_peaks(spectrum_clean, prominence=0.10 * np.nanmax(spectrum_clean))

    best_idx = int(np.nanargmax(ray_spectrum))
    peak_val = float(np.nanmax(ray_spectrum))
    bg_val = np.nanmedian(ray_spectrum)
    # SNR measures how many standard deviations the peak rises above spectral noise floor
    # (+1e-12 prevents division-by-zero on flat/zero fields)
    snr = float((peak_val - bg_val) / (np.nanstd(ray_spectrum) + 1e-12))

    # -------------------------------------------------------------------------
    # 4. Sub-Grid Quadratic Peak Refinement (Parabolic Interpolation)
    # -------------------------------------------------------------------------
    # The true physical peak apex lies between discrete grid bins. We fit a 3-point
    # parabola through the discrete maximum (y_0) and its left/right neighbors (y_-1, y_+1)
    # to locate the exact continuous apex vertex with sub-bin precision:
    # Δs = (δs / 2) * (y_-1 - y_+1) / (y_-1 - 2*y_0 + y_+1)
    if 0 < best_idx < len(ray_spectrum) - 1:
        y_m1 = ray_spectrum[best_idx - 1]  # Left neighbor at s0 - ds
        y_0  = ray_spectrum[best_idx]      # Discrete maximum at s0
        y_p1 = ray_spectrum[best_idx + 1]  # Right neighbor at s0 + ds
        denom = y_m1 - 2.0 * y_0 + y_p1     # Second difference (curvature)
        if abs(denom) > 1e-12:
            delta_s = 0.5 * ds * (y_m1 - y_p1) / denom
            best_slope_raw = float(s_sweep[best_idx] + np.clip(delta_s, -ds, ds))
        else:
            best_slope_raw = float(s_sweep[best_idx])
    else:
        best_slope_raw = float(s_sweep[best_idx])

    # -------------------------------------------------------------------------
    # 5. Measurement Uncertainty Estimation (sigma_s)
    # -------------------------------------------------------------------------
    # Total 1-sigma uncertainty combines 3 independent physical & numerical sources:
    # a) Spectral peak width: sigma_peak = FWHM / (2.355 * SNR)
    try:
        widths_res = peak_widths(spectrum_clean, [best_idx], rel_height=0.5)
        fwhm_s = float(widths_res[0][0] * ds)
    except Exception:
        fwhm_s = 2.0 * ds
    sigma_peak = fwhm_s / (2.355 * max(snr, 1.0))

    # b) Geometric resolution limit: dx / total_y (hard resolution floor of the domain)
    total_y_span = float(np.abs(y_vals[-1] - y_vals[0]))
    dx_res = float(np.abs(x_vals[1] - x_vals[0]))
    sigma_geom = dx_res / (total_y_span + 1e-12)

    # c) Sub-grid discrete sampling limit: ds / (2 * SNR)
    sigma_sampling = ds / (2.0 * max(snr, 1.0))

    # Quadrature combination: sigma_total = sqrt(sigma_peak^2 + sigma_geom^2 + sigma_sampling^2)
    sigma_s = float(np.sqrt(sigma_peak**2 + sigma_geom**2 + sigma_sampling**2))

    # -------------------------------------------------------------------------
    # 6. Peak Dominance & Competing Peak Ratio (CPR) Check
    # -------------------------------------------------------------------------
    # Check if a competing second peak exists anywhere in the spectrum.
    # CPR = (S_max2 - median(S)) / (S_max - median(S))
    # If CPR >= threshold (e.g. 0.65), system has conflicting multi-peak propagations.
    is_conflicting = False
    cpr = 0.0
    if len(peaks_idx) >= 2:
        # Net peak amplitudes above background
        peak_amps = ray_spectrum[peaks_idx] - bg_val
        amps_sorted = np.sort(peak_amps)[::-1]
        top1_amp = amps_sorted[0]
        top2_amp = amps_sorted[1]
        if top1_amp > 1e-12 and top2_amp > 0:
            cpr = float(top2_amp / top1_amp)
            if cpr >= cpr_threshold:
                is_conflicting = True

    # -------------------------------------------------------------------------
    # 7. Spatial / Temporal Persistence along Candidate Ray (Informational)
    # -------------------------------------------------------------------------
    # Calculate fraction of active time points along the optimal candidate ray
    # maintaining positive convective anomaly
    best_x_ray = best_slope_raw * y_vals
    is_outside_core_best = ~((np.abs(y_vals) <= y_core_mask) & (np.abs(best_x_ray) <= x_core_mask))
    y_active_best = y_vals[is_outside_core_best]
    x_active_best = best_x_ray[is_outside_core_best]

    if len(y_active_best) > 0:
        ray_samples = interp_2d(np.column_stack([y_active_best, x_active_best]))
        persistence = float(np.sum(ray_samples > 0) / len(y_active_best))
    else:
        persistence = 0.0

    # -------------------------------------------------------------------------
    # 8. Classification Decision (SNR >= snr_thresh and CPR < cpr_thresh)
    # -------------------------------------------------------------------------
    # Coherent propagation requires significant SNR and no competing second peak (CPR < 0.65)
    is_coherent = (
        (snr >= snr_threshold) and 
        (not is_conflicting)
    )
    # Always return the measured peak slope and uncertainty; is_coherent serves as the validity flag
    best_slope = float(best_slope_raw)
    slope_err = float(sigma_s)

    # -------------------------------------------------------------------------
    # 9. Diagnostic Testing Plot
    # -------------------------------------------------------------------------
    if plot_cfg["plot"]:
        unit_str = plot_cfg["unit"]
        u_str = f" {unit_str}".rstrip() if unit_str else ""
        print("=== 2D RAY INTEGRATION PROPAGATION EXTRACTION ===")
        print(f"Optimal Slope s*      : {best_slope:+.2f} ± {slope_err:.2f}{u_str}")
        print(f"Peak SNR              : {snr:.2f} (Threshold: {snr_threshold})")
        print(f"Spectral FWHM         : {fwhm_s:.2f}{u_str}")
        print(f"Competing Peak Ratio  : {cpr:.2f} (Threshold: {cpr_threshold:.2f}, Conflicting: {is_conflicting})")
        print(f"Classification        : {'COHERENT PROPAGATION' if is_coherent else 'CONFLICTING / ISOTROPIC (is_coherent=False)'}")

        fig, (ax_spec, ax_map) = plt.subplots(1, 2, figsize=(14, 7), layout="compressed")
        vmax_val = np.nanpercentile(np.abs(data_anomaly), 98)

        # Panel 1: 1D Spectrum S(s)
        ax_spec.plot(s_sweep, ray_spectrum, color="blue", linestyle="-", linewidth=2, label=f"$S({plot_cfg['slopelabel']})$")
        ax_spec.axvline(0, color="black", linestyle="--", alpha=0.5)
        ax_spec.axvline(
            best_slope, color="red", linestyle=":", linewidth=2, 
            label=f"Max: {best_slope:+.2f}{u_str}"
        )
        if slope_err > 0:
            ax_spec.axvspan(
                best_slope - slope_err, best_slope + slope_err, 
                color="red", alpha=0.15, label=f"1$\\sigma$ (±{slope_err:.2f}{u_str})"
            )
        ax_spec.set_xlabel(
            f"{plot_cfg['slopelabel']} [{plot_cfg['unit']}]" if plot_cfg['unit'] else plot_cfg['slopelabel'],
            fontsize=14
        )
        ax_spec.set_ylabel(
            f"Ray Mean $S({plot_cfg['slopelabel']})$", color="blue", fontsize=14
        )
        ax_spec.tick_params(axis="y", labelcolor="blue")
        ax_spec.set_title(f"Ray Integration Spectrum (SNR : {snr:.2f}, CPR : {cpr:.2f})", fontsize=15)
        ax_spec.grid(True, alpha=0.3)
        ax_spec.legend(loc="upper right", fontsize=11, framealpha=0.9)

        # Panel 2: 2D Field with Overlaid Trajectory
        sc = ax_map.pcolormesh(x_vals, y_vals, interp_2d.values, cmap="RdBu_r", vmin=-vmax_val, vmax=vmax_val)
        if (y_core_mask > 0) and (x_core_mask > 0):
            core_box = patches.Rectangle(
                (-x_core_mask, -y_core_mask), 2 * x_core_mask, 2 * y_core_mask,
                linewidth=1.5, edgecolor="black", facecolor="gray", alpha=0.35, hatch="//", zorder=4,
                label=f"Masked out (±{x_core_mask:.1f}, ±{y_core_mask:.1f})"
            )
            ax_map.add_patch(core_box)

        if is_coherent:
            ax_map.plot(best_slope * y_vals, y_vals, color="green", linestyle="-", linewidth=3, zorder=5, label=f"Trajectory: {best_slope:+.2f} ± {slope_err:.2f}{u_str}")
        else:
            ax_map.plot(best_slope * y_vals, y_vals, color="green", linestyle="--", linewidth=2, zorder=5, label=f"Candidate: {best_slope:+.2f} ± {slope_err:.2f}{u_str}")
            fail_reasons = []
            if snr < snr_threshold:
                fail_reasons.append(f"SNR : {snr:.2f} < {snr_threshold:.1f}")
            if is_conflicting:
                fail_reasons.append(f"CPR : {cpr:.2f} \u2265 {cpr_threshold:.2f}")
            reason_str = " & ".join(fail_reasons) if fail_reasons else "Weak feature"
            ax_map.text(0.5, 0.1, f"ISOTROPIC / CONFLICTING\n({reason_str})", transform=ax_map.transAxes,
                        horizontalalignment="center", verticalalignment="center", fontsize=15, color="black", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.5", facecolor="yellow", alpha=0.85))

        ax_map.axvline(0, color="black", linestyle="--", alpha=0.4)
        ax_map.axhline(0, color="black", linestyle="--", alpha=0.4)
        ax_map.set_xlim(x_vals.min(), x_vals.max())
        ax_map.set_ylim(y_vals.min(), y_vals.max())
        ax_map.set_xlabel(plot_cfg["xlabel"], fontsize=14)
        ax_map.set_ylabel(plot_cfg["ylabel"], fontsize=14)
        ax_map.set_title(f"Detected Trajectory (Slope = {best_slope:+.2f} ± {slope_err:.2f}{u_str})", fontsize=16)
        ax_map.legend(fontsize=12, loc="upper right")
    diagnostic = {
        # Peak & Signal Quality Metrics
        "signal_to_noise_ratio": snr,             # Peak prominence above baseline divided by spectral std
        "cpr": cpr,                               # Prominence ratio of second peak to primary peak (A2 / A1)
        "full_width_half_max": fwhm_s,            # Full Width at Half Maximum of the spectral peak
        "persistence": persistence,               # Proportion of ray maintaining positive anomaly
        "is_conflicting": is_conflicting,         # True if competing peaks exceed threshold (CPR >= cpr_threshold)

        # 1D Spectral Signal Arrays
        "trial_slopes": s_sweep,                  # Array of evaluated trial slopes (dx/dy)
        "slopes_spectrum": ray_spectrum,          # 1D ray integration mean anomaly signal S(s)
        "persistence_spectrum": persistence_spectrum, # 1D persistence spectrum P(s) across all trial slopes

        # Baseline & Peak Levels
        "background_noise": bg_val,               # Median baseline noise floor of the signal spectrum
        "peak_amplitude": peak_val,               # Discrete maximum amplitude of the signal spectrum

        # Uncertainty Components (sigma_s)
        "sigma_peak": sigma_peak,                 # Uncertainty component from peak width: FWHM / (2.355 * SNR)
        "sigma_geom": sigma_geom,                 # Geometric resolution limit floor: dx / Dy
        "sigma_sampling": sigma_sampling,         # Discrete sampling resolution limit: ds / (2 * SNR)
    }

    return best_slope, slope_err, is_coherent, diagnostic


def find_angle_by_convo_ray_integration(
    hov: np.ndarray | xr.DataArray,
    theta_range_rad: np.ndarray,
    multi_conv: np.ndarray,
    coord_y: np.ndarray = None,
    coord_x: np.ndarray = None,
    dim_y: str = None,
    dim_x: str = None,
    y_core_mask: float = 0.0,
    x_core_mask: float = 0.0,
    snr_threshold: float = 2.5,
    cpr_threshold: float = 0.40,
    plot_kw: dict = None,
) -> tuple[float, float, float, float, bool, dict]:
    """
    Extracts the dominant orientation angle and propagation speed from a 2D Hovmöller field
    using the multi-angle Gaussian convolution spectrum treated with Ray Integration signal processing.

    Evaluates peak angle via sub-grid 3-point parabolic refinement, analytical angular uncertainty (sigma_theta),
    Signal-to-Noise Ratio (SNR), Competing Peak Ratio (CPR), coherence classification,
    propagation velocity v = Dx / (Dt * tan(theta*)), analytical velocity uncertainty (dv),
    and trajectory persistence along x(t) = v * t outside the 2D central exclusion box.

    Parameters
    ----------
    hov : np.ndarray or xr.DataArray, shape (Ny, Nx)
        2D Hovmöller field (time along y, space along x).
    theta_range_rad : np.ndarray
        1D array of angles in radians over [0, pi].
    multi_conv : np.ndarray
        1D multi-angle convolution signal matching theta_range_rad.
    coord_y : np.ndarray, optional
        1D coordinate array along vertical/time axis y (length Ny).
        Required if hov is a NumPy array.
    coord_x : np.ndarray, optional
        1D coordinate array along horizontal/space axis x (length Nx).
        Required if hov is a NumPy array.
    dim_y : str, optional
        Name of y dimension if hov is an xr.DataArray.
    dim_x : str, optional
        Name of x dimension if hov is an xr.DataArray.
    y_core_mask : float, default 0.0
        Half-height around y=0 of the 2D central exclusion box.
    x_core_mask : float, default 0.0
        Half-width around x=0 of the 2D central exclusion box.
    snr_threshold : float, default 2.5
        Minimum peak Signal-to-Noise Ratio (peak above baseline / std)
        to consider the feature significant.
    cpr_threshold : float, default 0.40
        Maximum Competing Peak Ratio (A2 / A1) allowed before flagging conflicting propagations.
    plot_kw : dict, optional
        Dictionary of diagnostic plotting options:
        - "plot" : bool, default False
        - "xlabel" : str, default "x"
        - "ylabel" : str, default "y"
        - "unit" : str, default ""

    Returns
    -------
    best_angle : float
        Optimal continuous angle in degrees [0, 180).
    angle_err : float
        1-sigma analytical measurement uncertainty on the angle in degrees.
    best_speed : float
        Propagation speed v = Dx / (Dt * tan(theta*)).
    speed_err : float
        1-sigma uncertainty on the propagation speed.
    is_coherent : bool
        True if the field contains a coherent unidirectional propagation (SNR >= snr_threshold and not is_conflicting).
    diagnostic : dict
        Auxiliary physical & spectral metrics:
        - "signal_to_noise_ratio" : float, Signal-to-Noise Ratio (SNR).
        - "cpr" : float, Competing Peak Ratio (CPR = A2 / A1).
        - "full_width_half_max" : float, Full Width at Half Maximum (FWHM) of peak in degrees.
        - "persistence" : float, Ray anomaly persistence outside core mask (0 to 1).
        - "is_conflicting" : bool, True if CPR >= cpr_threshold.
        - "theta_range_degree" : np.ndarray, Array of evaluated angles in degrees.
        - "convolution_spectrum" : np.ndarray, 1D convolution signal.
        - "background_noise" : float, Baseline background noise level.
        - "peak_amplitude" : float, Discrete maximum convolution amplitude.
        - "sigma_peak" : float, Peak width uncertainty component in degrees.
        - "sigma_sampling" : float, Discrete angular sampling uncertainty component in degrees.
    """
    if not isinstance(hov, (xr.DataArray, np.ndarray)):
        raise TypeError(f"Parameter 'hov' must be an xr.DataArray or np.ndarray, got {type(hov).__name__}")
    if hov.ndim != 2:
        raise ValueError(f"Parameter 'hov' must be 2-dimensional, got {hov.ndim}D shape {hov.shape}")

    util.check_type(theta_range_rad, (np.ndarray, list, tuple, xr.DataArray), "theta_range_rad")
    util.check_type(multi_conv, (np.ndarray, list, tuple, xr.DataArray), "multi_conv")

    if not isinstance(snr_threshold, (int, float, np.floating, np.integer)) or snr_threshold <= 0:
        raise ValueError(f"Parameter 'snr_threshold' must be a positive number, got {snr_threshold}")
    if not isinstance(cpr_threshold, (int, float, np.floating, np.integer)) or not (0 <= cpr_threshold <= 1.0):
        raise ValueError(f"Parameter 'cpr_threshold' must be in [0, 1], got {cpr_threshold}")

    plot_cfg = {
        "plot": False,
        "xlabel": "x",
        "ylabel": "y",
        "unit": "",
    }
    if plot_kw is not None:
        plot_cfg.update(plot_kw)

    # 1. Coordinate Extraction & Zero-Mean Anomaly
    if isinstance(hov, xr.DataArray):
        if dim_y is None or dim_x is None:
            raise ValueError(
                "dim_y and dim_x must be explicitly provided when "
                "hov is an xarray DataArray. "
                f"Available dimensions: {list(hov.dims)}"
            )
        if dim_y not in hov.dims:
            raise KeyError(f"dim_y='{dim_y}' not found in DataArray dimensions: {list(hov.dims)}")
        if dim_x not in hov.dims:
            raise KeyError(f"dim_x='{dim_x}' not found in DataArray dimensions: {list(hov.dims)}")
        hov_transposed = hov.transpose(dim_y, dim_x)
        y_vals = hov_transposed[dim_y].values.astype(float)
        x_vals = hov_transposed[dim_x].values.astype(float)
        hov_vals = np.asarray(hov_transposed.values, dtype=float)
        data_anomaly = hov_vals - float(np.nanmean(hov_vals))
    else:
        if coord_y is None or coord_x is None:
            raise ValueError("coord_y and coord_x must be provided when hov is a NumPy array.")
        if len(coord_y) != hov.shape[0] or len(coord_x) != hov.shape[1]:
            raise ValueError(
                f"Shape mismatch: hov shape is {hov.shape}, "
                f"but len(coord_y)={len(coord_y)} and len(coord_x)={len(coord_x)}"
            )
        y_vals = np.asarray(coord_y, dtype=float)
        x_vals = np.asarray(coord_x, dtype=float)
        data_anomaly = np.asarray(hov, dtype=float) - float(np.nanmean(hov))

    # 2. Angle Grids
    conv_vals = np.asarray(multi_conv, dtype=float)
    theta_rad = np.asarray(theta_range_rad, dtype=float)
    if len(conv_vals) != len(theta_rad):
        raise ValueError(
            f"Length mismatch: len(multi_conv)={len(conv_vals)} != len(theta_range_rad)={len(theta_rad)}"
        )
    theta_range_degree = theta_rad * 180.0 / np.pi
    n_angles = len(theta_range_degree)
    dtheta_deg = float(theta_range_degree[1] - theta_range_degree[0])

    # 3. Peak Detection & Signal-to-Noise Ratio (SNR)
    conv_clean = np.nan_to_num(conv_vals - np.nanmin(conv_vals), nan=0.0)
    peaks_idx, _ = find_peaks(conv_clean, prominence=0.10 * np.nanmax(conv_clean))
    best_idx = int(np.nanargmax(conv_vals))
    peak_val = float(np.nanmax(conv_vals))
    bg_val = float(np.nanmedian(conv_vals))
    snr = float((peak_val - bg_val) / (np.nanstd(conv_vals) + 1e-12))

    # 4. Sub-Grid Quadratic Peak Refinement (Parabolic Interpolation with Periodic Wrap)
    if 0 < best_idx < n_angles - 1:
        y_m1 = conv_vals[best_idx - 1]
        y_0  = conv_vals[best_idx]
        y_p1 = conv_vals[best_idx + 1]
        denom = y_m1 - 2.0 * y_0 + y_p1
        if abs(denom) > 1e-12:
            delta_theta = 0.5 * dtheta_deg * (y_m1 - y_p1) / denom
            best_angle = float(theta_range_degree[best_idx] + np.clip(delta_theta, -dtheta_deg, dtheta_deg))
        else:
            best_angle = float(theta_range_degree[best_idx])
    elif best_idx == 0:
        y_m1 = conv_vals[-1]
        y_0  = conv_vals[0]
        y_p1 = conv_vals[1]
        denom = y_m1 - 2.0 * y_0 + y_p1
        if abs(denom) > 1e-12:
            delta_theta = 0.5 * dtheta_deg * (y_m1 - y_p1) / denom
            best_angle = float((theta_range_degree[0] + np.clip(delta_theta, -dtheta_deg, dtheta_deg)) % 180.0)
        else:
            best_angle = float(theta_range_degree[0])
    elif best_idx == n_angles - 1:
        y_m1 = conv_vals[-2]
        y_0  = conv_vals[-1]
        y_p1 = conv_vals[0]
        denom = y_m1 - 2.0 * y_0 + y_p1
        if abs(denom) > 1e-12:
            delta_theta = 0.5 * dtheta_deg * (y_m1 - y_p1) / denom
            best_angle = float((theta_range_degree[-1] + np.clip(delta_theta, -dtheta_deg, dtheta_deg)) % 180.0)
        else:
            best_angle = float(theta_range_degree[-1])
    else:
        best_angle = float(theta_range_degree[best_idx])

    # 5. Angular Uncertainty Estimation (sigma_theta)
    try:
        widths_res = peak_widths(conv_clean, [best_idx], rel_height=0.5)
        fwhm_deg = float(widths_res[0][0] * dtheta_deg)
    except Exception:
        fwhm_deg = 2.0 * dtheta_deg
    sigma_peak = fwhm_deg / (2.355 * max(snr, 1.0))
    sigma_sampling = dtheta_deg / (2.0 * max(snr, 1.0))
    angle_err = float(np.sqrt(sigma_peak**2 + sigma_sampling**2))

    # 6. Competing Peak Ratio (CPR) Check
    is_conflicting = False
    cpr = 0.0
    if len(peaks_idx) >= 2:
        peak_amps = conv_vals[peaks_idx] - bg_val
        amps_sorted = np.sort(peak_amps)[::-1]
        top1_amp = amps_sorted[0]
        top2_amp = amps_sorted[1]
        if top1_amp > 1e-12 and top2_amp > 0:
            cpr = float(top2_amp / top1_amp)
            if cpr >= cpr_threshold:
                is_conflicting = True

    # 7. Classification Decision
    is_coherent = (snr >= snr_threshold) and (not is_conflicting)

    # 8. Velocity & Analytical Uncertainty Propagation
    angle_rad  = np.radians(best_angle)
    dangle_rad = np.radians(angle_err)
    dx_val     = float(np.abs(x_vals[1] - x_vals[0]))
    Dx_val     = float(np.abs(x_vals[-1] - x_vals[0]))
    dt_val     = float(np.abs(y_vals[1] - y_vals[0]))
    Dt_val     = float(np.abs(y_vals[-1] - y_vals[0]))
    tan_a      = np.tan(angle_rad)
    sin_a      = np.sin(angle_rad)
    if abs(tan_a) > 1e-6 and abs(sin_a) > 1e-6 and Dt_val > 0:
        best_speed = Dx_val / (Dt_val * tan_a)
        speed_err  = (Dx_val / Dt_val) * np.sqrt(
            (dangle_rad / (sin_a**2))**2 + (dx_val / (Dx_val * tan_a))**2 + (dt_val / (Dt_val * tan_a))**2
        )
    else:
        best_speed = np.nan
        speed_err  = np.nan

    # 9. Spatial / Temporal Persistence along Candidate Ray outside Central Core Mask
    interp_2d = RegularGridInterpolator((y_vals, x_vals), np.nan_to_num(data_anomaly, nan=0.0), bounds_error=False, fill_value=0.0)
    if not np.isnan(best_speed):
        best_x_ray = best_speed * y_vals
        is_outside_core = ~((np.abs(y_vals) <= y_core_mask) & (np.abs(best_x_ray) <= x_core_mask))
        y_active = y_vals[is_outside_core]
        x_active = best_x_ray[is_outside_core]
        if len(y_active) > 0:
            samples = interp_2d(np.column_stack([y_active, x_active]))
            persistence = float(np.sum(samples > 0) / len(y_active))
        else:
            persistence = 0.0
    else:
        persistence = 0.0

    # 10. Diagnostic Testing Plot
    if plot_cfg["plot"]:
        unit_str = plot_cfg["unit"]
        u_str = f" {unit_str}".rstrip() if unit_str else ""
        print("=== CONVOLUTION RAY INTEGRATION PROPAGATION EXTRACTION ===")
        print(f"Optimal Angle theta*  : {best_angle:.2f}° ± {angle_err:.2f}°")
        print(f"Derived Speed v*      : {best_speed:+.2f} ± {speed_err:.2f}{u_str}")
        print(f"Peak SNR              : {snr:.2f} (Threshold: {snr_threshold})")
        print(f"Spectral FWHM         : {fwhm_deg:.2f}°")
        print(f"Competing Peak Ratio  : {cpr:.2f} (Threshold: {cpr_threshold:.2f}, Conflicting: {is_conflicting})")
        print(f"Classification        : {'COHERENT PROPAGATION' if is_coherent else 'CONFLICTING / ISOTROPIC (is_coherent=False)'}")

        fig, (ax_spec, ax_map) = plt.subplots(1, 2, figsize=(14, 7), layout="compressed")
        vmax_val = np.nanpercentile(np.abs(data_anomaly), 98)

        # Panel 1: 1D Convolution Spectrum C(theta)
        ax_spec.plot(theta_range_degree, conv_vals, color="blue", linestyle="-", linewidth=2, label="Convolution")
        ax_spec.axvline(best_angle, color="red", linestyle=":", linewidth=2, label=f"Peak: {best_angle:.1f}°")
        ax_spec.axvspan(best_angle - angle_err, best_angle + angle_err, color="red", alpha=0.2, label=f"±σ ({angle_err:.1f}°)")
        ax_spec.set_xlabel("Angle [deg]", fontsize=14)
        ax_spec.set_ylabel("Convolution product", fontsize=14)
        ax_spec.set_title(f"Convolution Spectrum (SNR: {snr:.2f}, CPR: {cpr:.2f})", fontsize=16)
        ax_spec.grid(True, alpha=0.3)
        ax_spec.legend(fontsize=12)

        # Panel 2: Hovmoller Trajectory Overlay
        ax_map.pcolormesh(x_vals, y_vals, data_anomaly, cmap="RdBu_r", vmin=-vmax_val, vmax=vmax_val, shading="auto")
        if (y_core_mask > 0) and (x_core_mask > 0):
            core_box = patches.Rectangle(
                (-x_core_mask, -y_core_mask), 2 * x_core_mask, 2 * y_core_mask,
                edgecolor="black", facecolor="none", hatch="/", linewidth=2, zorder=4,
                label=f"Masked out (±{x_core_mask:.1f}, ±{y_core_mask:.1f})",
            )
            ax_map.add_patch(core_box)

        if not np.isnan(best_speed):
            if is_coherent:
                ax_map.plot(best_speed * y_vals, y_vals, color="green", linestyle="-", linewidth=3, zorder=5, label=f"Trajectory: {best_speed:+.2f} ± {speed_err:.2f}{u_str}")
            else:
                ax_map.plot(best_speed * y_vals, y_vals, color="green", linestyle="--", linewidth=2, zorder=5, label=f"Candidate: {best_speed:+.2f} ± {speed_err:.2f}{u_str}")
                fail_reasons = []
                if snr < snr_threshold:
                    fail_reasons.append(f"SNR : {snr:.2f} < {snr_threshold:.1f}")
                if is_conflicting:
                    fail_reasons.append(f"CPR : {cpr:.2f} \u2265 {cpr_threshold:.2f}")
                reason_str = " & ".join(fail_reasons) if fail_reasons else "Weak feature"
                ax_map.text(0.5, 0.1, f"ISOTROPIC / CONFLICTING\n({reason_str})", transform=ax_map.transAxes,
                            horizontalalignment="center", verticalalignment="center", fontsize=15, color="black", zorder=6,
                            bbox=dict(boxstyle="round,pad=0.5", facecolor="yellow", alpha=0.85))

        ax_map.axvline(0, color="black", linestyle="--", alpha=0.4)
        ax_map.axhline(0, color="black", linestyle="--", alpha=0.4)
        ax_map.set_xlim(x_vals.min(), x_vals.max())
        ax_map.set_ylim(y_vals.min(), y_vals.max())
        ax_map.set_xlabel(plot_cfg["xlabel"], fontsize=14)
        ax_map.set_ylabel(plot_cfg["ylabel"], fontsize=14)
        ax_map.set_title(f"Detected Trajectory (Speed = {best_speed:+.2f} ± {speed_err:.2f}{u_str})", fontsize=16)
        ax_map.legend(fontsize=12, loc="upper right")

    diagnostic = {
        "signal_to_noise_ratio": snr,
        "cpr": cpr,
        "full_width_half_max": fwhm_deg,
        "persistence": persistence,
        "is_conflicting": is_conflicting,
        "theta_range_degree": theta_range_degree,
        "convolution_spectrum": conv_vals,
        "background_noise": bg_val,
        "peak_amplitude": peak_val,
        "sigma_peak": sigma_peak,
        "sigma_sampling": sigma_sampling,
    }

    return best_angle, angle_err, best_speed, speed_err, is_coherent, diagnostic

