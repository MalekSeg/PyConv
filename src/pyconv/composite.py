#%%
import numpy as np
import xarray as xr
from tqdm import tqdm
import timeit
import traceback
from . import util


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
        cx = nx // 2

        if (sw is None) or (np.abs(sw) >= nx // 2):
            print(f"space window ({sw}) > nx//2 ({nx//2}), setting it to {nx//2-1}")
            sw = nx // 2 - 1

        x_lags = np.arange(-sw * dx, sw * dx + dx / 2, dx)

        z = field[dim_transect2]

        comp = xr.DataArray(
            np.zeros((len(z), len(x_lags))),
            dims    = (dim_transect2, dim_transect1),
            coords  = {dim_transect2: z, dim_transect1: x_lags},
            name    = "comp",
            attrs   = {
                "long_name": f"{field.name.strip()} composite",
                "units": field.attrs.get("units", "").strip()
            }
        )

        # --- Loop on centers (dim-order-safe) ---
        count = 0
        idx_dims = centers.dims
        idx_pos  = np.where(centers.values)
        
        for k in range(len(idx_pos[0])):
            point = {idx_dims[j]: int(idx_pos[j][k]) for j in range(len(idx_dims))}
            i_fixed     = point[dim_fixed]
            i_transect1 = point[dim_transect1]

            window = field.isel({dim_fixed: i_fixed})
            sample = _roll_and_slice(
                arr=window, dim1=dim_transect1,
                ix=i_transect1, cx=cx, sw=sw,
                nx=nx, periodic=periodic,
            )
            if sample is None:
                continue

            comp.values += sample.values
            count += 1

        if count == 0:
            return 0, None

        comp /= count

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
    over multiple time steps.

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
            if progress_bar:
                pbar = tqdm(total=len(field[dim_time]), position=0,
                            leave=True, desc="Composite")
            else:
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

        comp = xr.DataArray(
            np.zeros((len(z), len(x_lags))),
            dims    = (dim_transect2, dim_transect1),
            coords  = {dim_transect2: z, dim_transect1: x_lags},
            name    = "comp",
            attrs   = {
                "long_name": f"{field.name.strip()} composite",
                "units": field.attrs.get("units", "").strip()
            }
        )

        # --- Time loop ---
        count_tot = 0
        for it in range(len(field[dim_time])):
            count0, comp0 = _composite(
                dim_transect1 = dim_transect1,
                dim_transect2 = dim_transect2,
                dim_fixed     = dim_fixed,
                field         = field.isel({dim_time: it}),
                centers       = centers.isel({dim_time: it}),
                sw            = sw,
                periodic      = periodic,
                verbose       = False,
            )
            if not count0:
                if verbose and progress_bar:
                    pbar.update(1)
                continue
            count_tot   += count0
            comp.values += comp0 * count0

            if verbose and progress_bar:
                pbar.update(1)

        comp.values /= count_tot

        if verbose:
            if progress_bar:
                pbar.close()
            else:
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
    around given center points. Averages over centers.

    Two typical uses:
    - Boolean/probability mask (0/1 field): 
      average=True, min_frac_valid=None, mask_zeros=False.
      comp[i] = fraction of transects where the mask was True at lag i.
      Low values (e.g. 0.08) are meaningful, keep them.
    - Continuous value field: 
      average=True, min_frac_valid (e.g. 0.5) to NaN out lags with
      poor data coverage, and mask_zeros=True if 0 means "nothing there".
    - average=False: 
      get raw sums back and do your own aggregation later
      (e.g. combining several timesteps before dividing).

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
        Number of transects where mask is (non-NaN) at each position
        (coverage denominator).

    ntrue : np.ndarray, shape(dim1)
        Number of transects where mask is (non-NaN and True) at each position.
    """
    try:
        if verbose:
            start_time = timeit.default_timer()
            print("composite mask...", end="\r")

        x  = mask[dim1]
        nx = len(x)
        cx = nx // 2
        if (sw is None) or (np.abs(sw) >= nx // 2):
            print(f"space window ({sw}) > nx//2 ({nx//2}), setting it to {nx//2-1}")
            sw = nx // 2 - 1

        comp    = np.zeros(2 * sw + 1, dtype=float)
        n       = 0
        nvalid  = np.zeros(2 * sw + 1)
        ntrue   = np.zeros(2 * sw + 1)

        yc, xc = np.where(centers.values)
        for iy, ix in zip(yc, xc):  # Loop on each center
            row = mask.isel({dim2: iy})
            sample = _roll_and_slice(   # Transect for the current center
                arr=row, dim1=dim1,
                ix=ix, cx=cx, sw=sw,
                nx=nx, periodic=periodic,
            )
            if sample is None:
                continue
            
            s = sample.values.astype(float) # T/F to 1/0, or raw values
            valid = ~np.isnan(s)            # check for missing data in the field
            
            n += 1
            nvalid[valid] += 1
            ntrue[valid & (s != 0)] += 1
            comp[valid] += s[valid]         # sum values (or +1 for True, +0 for False)
            
        if n == 0:
            return None, 0, None, None

        if average:
            with np.errstate(invalid="ignore"):
                comp = np.where(nvalid > 0, comp / nvalid, np.nan)  # avg over centers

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
    around given center points. Averages over centers and timesteps.

    Two typical uses:
    - Boolean/probability mask (0/1 field): 
      average=True, min_frac_valid=None, mask_zeros=False.
      comp[i] = fraction of transects where the mask was True at lag i.
      Low values (e.g. 0.08) are meaningful, keep them.
    - Continuous value field: 
      average=True, min_frac_valid (e.g. 0.5) to NaN out lags with
      poor data coverage, and mask_zeros=True if 0 means "nothing there".
    - average=False: 
      get raw sums back and do your own aggregation later
      (e.g. combining several timesteps before dividing).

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
    comp : xr.DataArray or None
        Composite, averaged over centers at each lag and each timestep.
    
    n : int
        Number of transect (or centers).

    nvalid : xr.DataArray, shape(dim1)
        Number of transects where mask is (non-NaN) at each position
        (coverage denominator).

    ntrue : xr.DataArray, shape(dim1)
        Number of transects where mask is (non-NaN and True) at each position.
    """
    try:
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(mask[dim_time]), position=0,
                            leave=True, desc="composite mask")
            else:
                start_time = timeit.default_timer()
                print("composite mask...", end="\r")

        x  = mask[dim1]
        nx = len(x)
        dx = x[1] - x[0]
        if (sw is None) or (np.abs(sw) >= nx // 2):
            print(f"space window ({sw}) > nx//2 ({nx//2}), setting it to {nx//2-1}")
            sw = nx // 2 - 1
        x_lags = np.arange(-sw * dx, sw * dx + dx / 2, dx)

        comp_sum    = np.zeros(len(x_lags), dtype=float)
        ntot        = 0
        nvalid_tot  = np.zeros(len(x_lags), dtype=float)
        ntrue_tot   = np.zeros(len(x_lags), dtype=float)
        
        for it in range(len(mask[dim_time])):
            comp0, n0, nvalid0, ntrue0 = _composite_mask(
                dim1     = dim1,
                dim2     = dim2,
                mask     = mask.isel({dim_time: it}),
                centers  = centers.isel({dim_time: it}),
                sw       = sw,
                periodic = periodic,
                verbose  = False,
                average  = False,   # get raw sums
                min_frac_valid = None,
                mask_zeros = False,
            )
            if not n0:
                if verbose and progress_bar:
                    pbar.update(1)
                continue

            comp_sum   += comp0
            nvalid_tot += nvalid0
            ntrue_tot  += ntrue0
            ntot       += n0

            if verbose and progress_bar:
                pbar.update(1)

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
                "long_name": f"{mask.name.strip()} composite", 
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
            if progress_bar:
                pbar.close()
            else:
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
        zshear: float = 1000,
        shear_threshold: float = 1,
        nx: int = 2,
        ):

    izshear = (z >= zshear).argmax().item()
    profile = U_profile.isel({dim_z: slice(0, izshear)})
    shear   = profile.differentiate(dim_z).mean() * 1e3

    ix         = np.where(~np.isnan(comp_hcp.values))[0]
    ix_wlift2  = None
    xleft2     = None
    if shear <= -shear_threshold:
        ix_wlift1 = ix[0] - 1
    elif shear >= shear_threshold:
        ix_wlift1 = ix[-nx]
    else:
        ix_wlift1 = ix[0] - 1
        ix_wlift2 = ix[-nx]
        xleft2    = x[ix_wlift2]
    xleft1 = x[ix_wlift1]
    
    zwlift   = comp_hcp.max().item()
    i_zwlift = np.abs(z - zwlift).argmin().item() + 1 
    if i_zwlift == 0:
        zbot = 0
    else:
        zbot = z[i_zwlift - 1]

    ulift1 = comp_u.isel(z=i_zwlift, x=slice(ix_wlift1, ix_wlift1 + nx)).mean().item()
    vlift1 = comp_v.isel(z=i_zwlift, x=slice(ix_wlift1, ix_wlift1 + nx)).mean().item()
    wlift1 = comp_w.isel(z=i_zwlift, x=slice(ix_wlift1, ix_wlift1 + nx)).mean().item()
    Ulift1 = np.sqrt(ulift1**2 + vlift1**2 + wlift1**2)
    if xleft2 is not None:
        ulift2 = comp_u.isel(z=i_zwlift, x=slice(ix_wlift2, ix_wlift2 + nx)).mean().item()
        vlift2 = comp_v.isel(z=i_zwlift, x=slice(ix_wlift2, ix_wlift2 + nx)).mean().item()
        wlift2 = comp_w.isel(z=i_zwlift, x=slice(ix_wlift2, ix_wlift2 + nx)).mean().item()
        Ulift2 = np.sqrt(ulift2**2 + vlift2**2 + wlift2**2)
        Ulift = (Ulift1 + Ulift2) / 2
    else:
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


def OLD_hovmoller(
    dim_x, 
    dim_y,
    dim_time,
    field,
    field_extreme,
    ):
    """
    Compute a Hovmöller composite of 'field' centered on 
    extremes of 'field_extreme'.

    Parameters
    ----------
    field : xr.DataArray, shape (time, y, x)
        Field to composite.
        
    field_extreme : xr.DataArray, shape(time, y ,x)
        Field used to detect extremes.

    dim_time, dim_x, dim_y : str
        Dimension names.

    Returns
    -------
    field_centered : xr.DataArray, shape(time, x)
        Hovmöller.

    max_x_per_t : xr.DataArray, shape(time, x)
        Extremes position compared to the half time
        extreme.
    """
    # --- Grid properties ---
    x  = field[dim_x]
    nx = len(x)
    cx = nx // 2
    dx = float(x[1] - x[0])

    time = field[dim_time]
    nt   = len(time)
    dt   = float(time[1] - time[0])

    # ── Reduce y, slice time ──────────────────────────────────────────────────────
    t_mid = nt // 2
    half = nt // 2 - 1 
    t_start = t_mid - half
    t_end = t_mid + half
    field_x = field.isel({dim_time: slice(t_start, t_end)}).mean(dim=dim_y)  # (nt, x)
    field_extreme_x = field_extreme.isel({dim_time: slice(t_start, t_end)}).mean(dim=dim_y)  # (nt, x)

    # ── Re-center x on the max-PREC position at t_mid ──────────────────────────────
    x0_idx = int(field_extreme.values[half].argmax())
    shift = nx // 2 - x0_idx
    x_centered = (np.arange(nx) - nx // 2) * dx
    t_centered = time.values[t_start:t_end] - t0
    t_centered = t_centered - t_centered[half]

    # ── Intrinsically centered DataArray ─────────────────────────────────────────
    field_centered = field_x.roll(
        {dim_x: shift}, roll_coords=False
    ).assign_coords({dim_x: x_centered, dim_time: t_centered})
    field_extreme_centered = field_extreme_x.roll(
        {dim_x: shift}, roll_coords=False
    ).assign_coords({dim_x: x_centered, dim_time: t_centered})

    # max_x_per_t = x_centered[field_centered.values.argmax(axis=1)]
    max_x_per_t = x_centered[field_extreme_centered.values.argmax(axis=1)]

    return field_centered, max_x_per_t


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
    extremes of 'field_extreme'.

    Parameters
    ----------
    field : xr.DataArray, shape (time, fixed, transect)
        Field to composite.

    centers : xr.DataArray, shape (time, fixed, transect)
        Boolean mask of center points.

    dim_time : str
        Name of the time dimension.

    dim_transect : str
        Name of the dimension along which the composite is windowed,
        rolled, and sliced (the "moving" axis of the Hovmöller).

    dim_fixed : str
        Name of the dimension pinned to a single index at each center
        point (not windowed — the Hovmöller collapses this axis).

    tw : int or None
        Half-width of the time window (±tw, gridpoints).
        If > half the time extent of domain, set to len(time)//2-1.

    sw : int or None
        Half-width of the transect window (±sw, gridpoints).
        If > half the extent of dim_transect, set to len(transect)//2-1.

    periodic : bool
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
            if progress_bar:
                pbar = tqdm(total=len(field[dim_time]), position=0,
                            leave=True, desc="Hovmoller")
            else:
                start_time = timeit.default_timer()
                print("Hovmoller...", end="\r")

        # --- Grid properties ---
        x    = field[dim_transect].values
        nx   = len(x)
        cx   = nx // 2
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

        # --- Initialize & Center ---
        # ---      Composite      ---
        time_lags     = np.arange(-tw * dt, tw * dt + dt / 2, dt)
        transect_lags = np.arange(-sw * dx, sw * dx + dx / 2, dx)
        hov = xr.DataArray(
            np.zeros((len(time_lags), len(transect_lags))),
            dims    = (dim_time, dim_transect),
            coords  = {dim_time: time_lags, dim_transect: transect_lags},
            name    = "Hovmoller",
            attrs   = {
                "long_name": f"{field.name.strip()} Hovmöller",
                "units": field.attrs.get("units", "")
            }
        )

        # --- Loop on time ---
        count = 0
        for it in range(nt):
            if verbose and progress_bar:
                pbar.update(1)
            if (it - tw < 0) or (it + tw >= nt):
                continue

            # --- Loop on centers (dim-order-safe) ---
            centers_t = centers.isel({dim_time: it})
            idx_dims  = centers_t.dims
            idx_pos   = np.where(centers_t.values)

            for k in range(len(idx_pos[0])):
                point = {idx_dims[j]: int(idx_pos[j][k]) for j in range(len(idx_dims))}
                i_fixed    = point[dim_fixed]
                i_transect = point[dim_transect]

                field_window = field.isel({
                    dim_time : slice(it - tw, it + tw + 1),
                    dim_fixed: i_fixed,
                })
                excerpt = _roll_and_slice(
                    arr=field_window,
                    dim1=dim_transect,
                    ix=i_transect,
                    cx=cx,
                    sw=sw,
                    nx=nx,
                    periodic=periodic
                )
                if excerpt is None:
                    continue

                hov.values += excerpt.values
                count += 1

        hov /= count

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                print(f"Hovmoller... Done\t({timeit.default_timer() - start_time:.2f}s)")

        return hov, count
    except Exception:
        print(f"hovmoller_composite failed\n{traceback.format_exc()}")
        return None, None


#%% Test
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import matplotlib.gridspec as gridspec
    from scipy.interpolate import RegularGridInterpolator
    from pathlib import Path
    from . import netcdf
    from . import physics
    from . import coldpool
    from . import updraft
    from . import plots
    from . import autocorrelation
    rule ="(.*).nc"
    path = "/data/msegueni/SAMRCE"

    dim_x = "x"
    dim_y = "y"
    dim_z = "z"
    dim_time = "time"

    ds, filename = netcdf._open(path=path, rule=rule)
    ds = ds.isel(time=slice(None, 60))
    ds = netcdf._standardize_units(
        ds = ds,
        units = {
            'p': {'factor': 100, 'to': 'Pa'},
            'QV': {'factor': 1/1000, 'to': 'kg/kg'},
            'QR': {'factor': 1/1000, 'to': 'kg/kg'},
        }
    )
    profile = ds.U.mean(dim=[dim_x,dim_y], skipna=True)
    U_anomaly = ds.U - profile
    U_anomaly = U_anomaly.rename("U_anomaly")
    #%% INITIALIZE : Algo cold pool
    algo = coldpool._launch_algorithm_alltimes(
        dim_x                   = dim_x,
        dim_y                   = dim_y,
        dim_z                   = dim_z,
        dim_time                = dim_time,
        T                       = ds.TABS,
        P                       = ds.p+ds.PP,
        U                       = ds.U,
        V                       = ds.V,
        QV                      = ds.QV,
        U_anomaly               = U_anomaly,
        P0                      = 1e5,
        Rd                      = 287,
        Cp                      = 1006,
        zmax_hmix               = 3e3,
        threshold_hmix          = 0.2,
        zmax_hcp               = 0,
        gust_by_convergence     = False,
        hadv_thtv_mix_threshold = -1e-3,
        divUV_mix_threshold     = -2e-3,
        gust_percentile         = 0.25,
        cp_hmix_threshold       = 400,
        method_advanced         = True,
        merge                   = True,
        periodic                = True,
        edge                    = False,
        interpolate             = True,
        filter_hcp             = True,
        verbose                 = True,
        progress_bar            = True,
    )
    # fields = coldpool._fields_alltimes(
    #         dim_x           = dim_x,
    #         dim_y           = dim_y,
    #         dim_z           = dim_z,
    #         dim_time        = dim_time,
    #         P               = (ds.p+ds.PP),
    #         U               = ds.U,
    #         V               = ds.V,
    #         W               = ds.W,
    #         rho             = algo.rho,
    #         theta_v         = algo.theta_v,
    #         hmix            = algo.hmix,
    #         hcp            = algo.hcp,
    #         GUST            = algo.GUST,
    #         DENS            = algo.DENS,
    #         g               = 9.81,
    #         Pmin_steer      = 60000,
    #         Pmax_steer      = 90000,
    #         interpolate     = True,
    #         verbose         = True,
    #         progress_bar    = True,
    #     )
    #%% INITIALIZE : PW, PREC
    rho = physics._density(
        T=ds.TABS, P=ds.p+ds.PP,
        verbose=True,
    ) 
    PW = physics._precipitable_water(
        dim_z=dim_z, QV=ds.QV, rho=rho,
        verbose=True
    )
    PREC = physics._precipitation(
        QR=ds.QR, rho=rho, verbose=True
    )
    #%% INITIALIZE : Vorty
    vortx, vorty, vortz = coldpool._vorticity_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time,
        U = ds.U,
        V = ds.V,
        W = ds.W,
        verbose = True,
        progress_bar = True,
    )
    #%% INITIALIZE : Updrafts
    UP, nUP, dUP, sUPtot, sUPavg, sUPstd = updraft._updraft_alltimes(
         method='W',
         dim_x = dim_x,
         dim_y = dim_y,
         dim_z = dim_z,
         dim_time = dim_time,
         P = ds.p+ds.PP,
         W = ds.W,
         merge = True,
         periodic = True,
         edge = False,
         verbose=True,
         progress_bar=True
    )
    #%% Plot masque divUV + extremes
    it = 0
    iz = 0
    dim_x = "x"
    dim_y = "y"
    pw = PW.isel(time=it)
    div = algo.divUV.isel(time=it, z=iz)
    div_q = div.quantile(0.999)
    y_idx, x_idx = np.where((div >= div_q).values)
    divx = div[dim_x].values[x_idx] / 1e3
    divy = div[dim_y].values[y_idx] / 1e3
    xpts, ypts = ds.x/1e3, ds.y/1e3
    
    fig, ax = plt.subplots(
            1, 1, figsize=(20,16), dpi=100, layout="compressed"
        )
    fig, ax, cbar = plots._map(
        x    = div[dim_x]/1e3,
        y    = div[dim_y]/1e3,
        data = div,
        fig  = fig,
        ax   = ax,
        cbar = None,
        cmap = "RdBu_r",
        discrete_cmap = False,
        num_colors = 10,
        vmin = None,
        vmax = None,
        xlim = None,
        ylim = None,
        aspect = "auto",
        pcolor_kw = {
            "vmin" : -4e-3,
            "vmax" : 4e-3,
            },
        cbar_kw   = {
            # "ax": ax.tolist(), "location" : "bottom",
            # "pad": 0.08, "aspect": 70, "shrink": 1,
            "fraction": 0.046, "pad": 0.04
            },
        cbarlabel_kw = {
            "fontsize" : 40,
            "labelpad" : 20, 
            "label" : r"$\vec{\nabla}_H \cdot \vec{U}_H$  [${kg.s^{-1}}$]"
            },
        cbarticks_kw = {"labelsize": 40},
        title_kw  = {
            "label": "\nWind horizontal divergence\n",
            "fontsize": 50
            }, 
        xlabel_kw = {"xlabel": f"x [km]", "fontsize": 40, "labelpad":30}, 
        ylabel_kw = {"ylabel": f"y [km]", "fontsize": 40, "labelpad":30},
        xticks_kw = {"labelsize": 40, "size": 15}, 
        yticks_kw = {"labelsize": 40, "size": 15},
    )
    ax.scatter(
        divx, divy, c="black", marker="+", s=80, linewidths=30, 
        label=r"$(\vec{\nabla}_H \cdot \vec{U}_H)^{99.9^{th}}$"
        )
    ax.legend(fontsize=40, loc="upper left")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.1, hspace=0.02)
    fig.show()
    #%% Plot masque PREC + extremes
    it = 0
    iz = 0
    dim_x = "x"
    dim_y = "y"
    pw = PW.isel(time=it)
    prec = PREC.isel(time=it, z=iz)
    prec_q = prec.quantile(0.999, dim=["x", "y"])
    y_idx, x_idx = np.where((prec >= prec_q).values)
    xpts, ypts = prec["x"] / 1e3, prec["y"] / 1e3
    precx = xpts.values[x_idx]
    precy = ypts.values[y_idx]
    
    fig, ax = plt.subplots(
            1, 1, figsize=(20,16), dpi=100, layout="compressed"
        )
    fig, ax, cbar = plots._map(
        x    = pw[dim_x]/1e3,
        y    = pw[dim_y]/1e3,
        data = pw,
        fig  = fig,
        ax   = ax,
        cbar = None,
        cmap = "Blues",
        discrete_cmap = False,
        num_colors = 10,
        vmin = None,
        vmax = None,
        xlim = None,
        ylim = None,
        aspect = "auto",
        pcolor_kw = {
            "vmin" : pw.quantile(0.01),
            "vmax" : pw.quantile(0.999),
            },
        cbar_kw   = {
            "fraction": 0.046, "pad": 0.04
            },
        cbarlabel_kw = {
            "fontsize" : 40,
            "labelpad" : 30, 
            "label" : r"Precipitable Water [${kg.m^{-2}}$]"
            },
        cbarticks_kw = {"labelsize": 40},
        title_kw  = {
            "label": "\nPrecipitable Water\n",
            "fontsize": 50
            }, 
        xlabel_kw = {"xlabel": f"x [km]", "fontsize": 40, "labelpad":30}, 
        ylabel_kw = {"ylabel": f"y [km]", "fontsize": 40, "labelpad":30},
        xticks_kw = {"labelsize": 40, "size": 15}, 
        yticks_kw = {"labelsize": 40, "size": 15},
    )
    ax.scatter(
        precx, precy, c="red", marker="+", s=30, linewidths=30, 
        label=r"$PREC^{99.9^{th}}$"
        )
    ax.plot(
        [xpts[65], xpts[80]], [ypts[111], ypts[111]], 
        c="black", linewidth=4, linestyle="--",
        label="transect example"
    )
    ax.legend(fontsize=40, loc="upper left")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.1, hspace=0.02)
    fig.show()
    #%% COMPOSITE : composite
    # --- Parameters ---
    quant = 0.999
    zmax = 3000
    dim1, dim2, dim3 = "x", "y", "z"

    # field = (algo.rho - algo.rho.mean(dim=["x", "y"]))
    field = (ds.TABS - ds.TABS.mean(dim=["x", "y"]))
    # field = ds.W
    
    centers_field = PREC.isel({dim3:1})
    centers = (centers_field >= centers_field.quantile(quant))
    
    sw = len(field[dim1]) // 2

    count0, comp0 = _composite(
        dim_transect1    = dim1, 
        dim_transect2    = dim3, 
        dim_fixed    = dim2,
        field    = field.isel({dim_time:0}).sel({dim3: slice(None, zmax)}), 
        centers  = centers.isel({dim_time:0}),
        sw       = sw, 
        periodic = True,
    )
    fig, ax = plt.subplots(1,1)
    sc = ax.pcolormesh(
        comp0[dim1], comp0[dim3], comp0, cmap="coolwarm", 
        vmin=-1, vmax=1)
    cbar = fig.colorbar(sc, ax=ax)
    ax.set_title(f"{field.name.strip()} - count : {count0}")
    fig.show()
    #%% COMPOSITE : composite_mask
    # --- Parameters ---
    quant = 0.999
    zmax  = 3000
    dim1, dim2, dim3 = "x", "y", "z"

    field = (algo.rho - algo.rho.mean(dim=["x", "y"]))
    # field.attrs["long_name"] = "rho anomaly (x,y)"
    # field = (ds.TABS - ds.TABS.mean(dim=["x", "y"]))
    # field = ds.W
    
    centers_field = PREC.isel({dim3:1})
    centers = (centers_field >= centers_field.quantile(quant))
    
    sw = len(field[dim1]) // 2
    
    count0, comp0 = _composite(
        dim_transect1   = dim1, 
        dim_transect2   = dim3, 
        dim_fixed       = dim2,
        field           = field.isel({dim_time:0}).sel({dim3: slice(None, zmax)}), 
        centers         = centers.isel({dim_time:0}),
        sw              = sw, 
        periodic        = True,
    )
    compg, ng, ngvalid, ngtrue = _composite_mask(
        dim1            = dim1,
        dim2            = dim2,
        mask            = algo.GUST.isel(time=0)>0,
        centers         = centers.isel(time=0),
        sw              = sw,
        periodic        = True,
        average         = True,
        min_frac_valid  = None ,
        mask_zeros      = True,
    )
    z = comp0[dim3]
    data = np.tile(compg, (len(z), 1))
    data[z > algo.hcp.mean().item(), :] = np.nan
    
    fig, ax = plt.subplots(1,1)
    sc = ax.pcolor(
        comp0[dim1], comp0[dim3], comp0, cmap="coolwarm",
        vmin=-np.percentile(comp0, 90), vmax=np.percentile(comp0, 90)
    )
    cbar = fig.colorbar(sc, ax=ax)
    cmap_gust = plt.cm.Greens.copy()
    cmap_gust.set_under(alpha=0)  # transparent for values <= vmin
    ax.pcolor(
        comp0[dim1], comp0[dim3], data, cmap=cmap_gust
    )
    ax.set_title(f"{field.name.strip()} - count : {count0}")
        #%% hcp
    hcp = algo.hcp.where(algo.DENS).isel(time=0)
    comphcp, nhcp, nhcpvalid, nhcptrue = _composite_mask(
        dim1            = dim1,
        dim2            = dim2,
        mask            = hcp,        # scalar field, not boolean
        centers         = centers.isel({dim_time: 0}),
        sw              = sw,
        periodic        = True,
        verbose         = True,
        average         = True,
        min_frac_valid  = None,
        mask_zeros      = False,
    )
    fig, ax = plt.subplots(1,1)
    sc = ax.pcolormesh(
        comp0[dim1], comp0[dim3], comp0, cmap="RdBu_r", 
        vmin=-np.percentile(comp0, 90), vmax=np.percentile(comp0, 90)
    )
    cbar = fig.colorbar(sc, ax=ax)
    ax.plot(comp0[dim1], comphcp, c="green", label="hcp",
            marker=".", linestyle="-", linewidth=1)
    ax.set_title(f"{field.name.strip()} - count : {nhcp}")
    ax.legend()
    fig.show()
    #%% COMPOSITE : composite_times
    zmax = 3500
    sw = 50
    quant = 0.999
    
    dim_transect1, dim_transect2, dim_fixed = "x", "z", "y"

    field = (algo.rho - algo.rho.mean(dim=[dim_transect1, dim_fixed])).rename("rho_anomaly")
    field.attrs["long_name"] = "Dry air volumic mass anomaly (x,y)"
    # field = (ds.TABS - ds.TABS.mean(dim=[dim_transect1, dim_fixed]))
    # field.attrs["long_name"] = f"TABS anomaly ({dim_transect1},{dim_fixed})"
    # field = ds.W

    centers_field = PREC.isel({"z": 0})
    centers_threshold = centers_field.quantile(0.999, dim=[dim_transect1, dim_fixed])
    centers = (centers_field >= centers_threshold)
    count, comp = _composite_times(
        dim_transect1   =  dim_transect1,
        dim_transect2   =  dim_transect2,
        dim_fixed       =  dim_fixed,
        dim_time        =  dim_time,
        field           =  field.sel({dim_transect2: slice(None, zmax)}),
        centers         =  centers,
        sw              =  sw,
        periodic        =  True
    )
    _, comp_u = _composite_times(
        dim_transect1   =  dim_transect1,
        dim_transect2   =  dim_transect2,
        dim_fixed       =  dim_fixed,
        dim_time        =  dim_time,
        field           =  ds.U.sel({dim_transect2: slice(None, zmax)}),
        centers         =  centers,
        sw              =  sw,
        periodic        =  True
    )
    _, comp_v = _composite_times(
        dim_transect1   =  dim_transect1,
        dim_transect2   =  dim_transect2,
        dim_fixed       =  dim_fixed,
        dim_time        =  dim_time,
        field           =  ds.V.sel({dim_transect2: slice(None, zmax)}),
        centers         =  centers,
        sw              =  sw,
        periodic        =  True
    )
    _, comp_w = _composite_times(
        dim_transect1   =  dim_transect1,
        dim_transect2   =  dim_transect2,
        dim_fixed       =  dim_fixed,
        dim_time        =  dim_time,
        field           =  ds.W.sel({dim_transect2: slice(None, zmax)}),
        centers         =  centers,
        sw              =  sw,
        periodic        =  True
    )
    fig, ax = plt.subplots(1,1)
    sc = ax.pcolor(
        comp[dim_transect1], comp[dim_transect2], comp, cmap="RdBu_r", 
        vmin=-comp.quantile(0.999), vmax=comp.quantile(0.999)
    )
    cbar = fig.colorbar(sc, ax=ax, label=f"{field.units.strip()}")

    ax.set_title(f"{field.long_name.strip()} - count {count}")
    fig.show()
    #%% COMPOSITE : composite_mask_times
    dim1, dim2, dim_time = "x", "y", "time"
    compg, ng, ngvalid, ngtrue = _composite_mask_times(
        dim1            = dim1,
        dim2            = dim2,
        dim_time        = dim_time,
        mask            = algo.GUST>0,
        centers         = centers,
        sw              = sw,
        periodic        = True,
        verbose         = True,
        progress_bar    = True,
        average         = True,
        min_frac_valid  = None,
        mask_zeros      = True,       
    )
    compg.plot()
        #%% hmix - hcp
    hcp = algo.hcp.where(algo.DENS)
    comphcp, nhcp, nhcpvalid, nhcptrue = _composite_mask_times(
        dim1            = dim1,
        dim2            = dim2,
        dim_time        = dim_time,
        mask            = hcp,
        centers         = centers,
        sw              = sw,
        periodic        = True,
        verbose         = True,
        progress_bar    = True,
        average         = True,
        min_frac_valid  = 0.1,
        mask_zeros      = False,       
    )
    hmix = algo.hmix
    comphmix, nhmix, nhmixvalid, nhmixtrue = _composite_mask_times(
        dim1            = dim1,
        dim2            = dim2,
        dim_time        = dim_time,
        mask            = hmix,
        centers         = centers,
        sw              = sw,
        periodic        = True,
        verbose         = True,
        progress_bar    = True,
        average         = True,
        min_frac_valid  = None,
        mask_zeros      = False,       
    )
    fig, ax = plt.subplots(1,1)
    sc = ax.pcolormesh(
        comp[dim_transect1], comp[dim_transect2], comp, cmap="RdBu", 
        vmin=-comp.quantile(0.95), vmax=comp.quantile(0.95)
    )
    cbar = fig.colorbar(sc, ax=ax)
    ax.plot(comp[dim_transect1], comphmix, c="orange", label="hmix", 
            linestyle="--", linewidth=2
    )
    ax.plot(comp[dim_transect1], comphcp, c="green", label="hcp", 
            linestyle="-", linewidth=1, marker="."
    )
    ax.set_title(f"{field.long_name.strip()} - count : {nhcp}")
    ax.legend()
    fig.show()
        #%% stream lines
    z = comp[dim_transect2].values
    x = comp[dim_transect1].values

    # Define a regular z grid spanning the same range
    z_reg = np.linspace(z.min(), z.max(), len(z))
    x_reg = x  # x is already regular; keep it as-is

    # Build interpolators (note: RegularGridInterpolator needs sorted axes)
    interp_u = RegularGridInterpolator(
        (z, x), comp_u.values, method="linear",
        bounds_error=False, fill_value=np.nan
    )
    interp_w = RegularGridInterpolator(
        (z, x), comp_w.values, method="linear",
        bounds_error=False, fill_value=np.nan
    )

    # Build the 2D mesh for query points
    XX, ZZ = np.meshgrid(x_reg, z_reg)
    pts = np.column_stack([ZZ.ravel(), XX.ravel()])  # shape (N, 2) → (z, x) order

    U_reg = interp_u(pts).reshape(ZZ.shape)
    W_reg = interp_w(pts).reshape(ZZ.shape)
        #%% Wlift with P(DENS)
    (dx, dz, ix_wlift1, ix_wlift2, i_zwlift,
    xleft1, xleft2, x_width, zbot, z_height,
    ulift1, vlift1, wlift1, Ulift1,
    ulift2, vlift2, wlift2, Ulift2,
    Ulift) = _wlift(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time,
        x = comp[dim_transect1],
        z = comp[dim_transect2],
        U_profile = ds.U.mean(dim=[dim_time, dim_x, dim_y]),
        comp_u = comp_u,
        comp_v = comp_v,
        comp_w = comp_w,
        comp_hcp = comphcp,
        zshear = 1000,
        shear_threshold = 1,
        nx = 2,
    )
        #%% plot comp_w
    fig, ax = plt.subplots(1,1, figsize=(10,8))
    for i in range(i_zwlift+1):
        ax.plot(x, comp_w.isel(z=i), label=f"z : {z[i]:.2f}m")
    # ax.set_xlim(-30e3,30e3)
    # ax.set_ylim(0,None)
    ax.set_title("composite(u) up to z ~ hwk")
    ax.legend(loc="lower right")
        #%% Wlift with P(GUST)
    izshear  = (ds[dim_z] >= 1000).argmax().item()
    uprofile = ds.U.isel({dim_z: slice(0, izshear)}).mean(dim=[dim_time, dim_x, dim_y])
    vprofile = ds.V.isel({dim_z:slice(0, izshear)}).mean(dim=[dim_time, dim_x, dim_y])
    ushear   = uprofile.differentiate(dim_z).mean() * 1e3
    vshear   = vprofile.differentiate(dim_z).mean() * 1e3
    
    Pgust   = 0.1

    x         = comp[dim_transect1]
    dx        = util._dz(x, add_0=False)[0]
    x_width   = dx

    ix_wlift2  = None
    xleft2     = None
    if ushear < -1 :
        ix_wlift1 = np.abs(compg.where(compg[dim_transect1] < 0) - Pgust).argmin().item()
    elif ushear > 1 :
        ix_wlift1 = np.abs(compg.where(compg[dim_transect1] > 0) - Pgust).argmin().item()
    else:
        ix_wlift1 = np.abs(compg.where(compg[dim_transect1] < 0) - Pgust).argmin().item()
        ix_wlift2 = np.abs(compg.where(compg[dim_transect1] > 0) - Pgust).argmin().item()
        xleft2    = x[ix_wlift2]
    xleft1 = x[ix_wlift1]

    z        = comp[dim_transect2]
    dz       = util._dz(z)
    # zwlift   = comphcp.mean(skipna=True).item()
    zwlift   = comphcp.max().item()
    i_zwlift = np.abs(z - zwlift).argmin().item() + 1
    z_height = dz[i_zwlift]
    if i_zwlift == 0:
        zbot = 0
    else:
        zbot = z[i_zwlift-1]

    ulift1 = comp_u.isel(z=i_zwlift, x=ix_wlift1).item()
    vlift1 = comp_v.isel(z=i_zwlift, x=ix_wlift1).item()
    wlift1 = comp_w.isel(z=i_zwlift, x=ix_wlift1).item()
    Ulift1 = np.sqrt(ulift1**2 + vlift1**2 + wlift1**2)
    if xleft2 is not None:
        ulift2 = comp_u.isel(z=i_zwlift, x=ix_wlift2).item()
        vlift2 = comp_v.isel(z=i_zwlift, x=ix_wlift2).item()
        wlift2 = comp_w.isel(z=i_zwlift, x=ix_wlift2).item()
        Ulift2 = np.sqrt(ulift2**2 + vlift2**2 + wlift2**2)
        Ulift = (Ulift1 + Ulift2) / 2
    else:
        Ulift = Ulift1
        #%% PLOT
    xscale = 1e-3
    zscale = 1e-3

    # to correctly plot edges
    x_edges = np.concatenate((x, [x[-1]+dx]))
    z_edges = np.concatenate(([0.0], z))
    
    fig, (ax1,ax2) = plt.subplots(
        2, 1, figsize=(10,10), layout="compressed",
        gridspec_kw={"height_ratios": [2, 1]}, sharex=True
    )
    sc = ax1.pcolormesh(
        # x*xscale, z*zscale, comp,  shading="auto",
        x_edges*xscale, z_edges*zscale, 
        comp_w,  
        shading="flat",
        cmap="RdBu_r",
        # vmin=-comp.quantile(0.95), vmax=comp.quantile(0.95)
        vmin=-1, vmax=1
    )
    cbar = fig.colorbar(sc, ax=ax1)
    cbar.set_label(
        # label=f"Dry air volumic mass anomaly [{comp.units.strip()}]", 
        label=f"Vertical wind [{comp_u.units.strip()}]", 
        fontsize=15
    )
    cbar.ax.tick_params(labelsize=15)
    ax1.streamplot(
        x_reg*xscale,
        z_reg*zscale,
        U_reg*xscale,
        W_reg*zscale,
        density=2,
        linewidth=0.8,
        color="black",
        arrowsize=1.2,
    )
    ax1.plot(x*xscale, comphmix*zscale, c="black",
            linestyle="-", linewidth=1, marker=".", markersize=6.5
    )
    ax1.plot(x*xscale, comphmix*zscale, c="orange", label="$h_{mix}$", 
            linestyle="-", linewidth=1, marker=".", markersize=6
    )
    ax1.plot(x*xscale, comphcp*zscale, c="black",
            linestyle="-", linewidth=1, marker="^", markersize=5.5
    )
    ax1.plot(x*xscale, comphcp*zscale, c="green", label="$h_{cp}$", 
            linestyle="-", linewidth=1, marker="^", markersize=5
    )
    ax1.add_patch(
        patches.Rectangle(
            (xleft1*xscale, zbot*zscale), x_width*xscale, z_height*zscale,
            linewidth=2, edgecolor="purple", facecolor="none", 
            alpha=1,
            label=(
                f"$w_{{lift}}$ : {wlift1:.2f}\n"
                rf"$||\vec{{U}}_{{lift}}|| : {Ulift1:.2f}$"
                ),
            zorder=5
        )
    )
    if xleft2 is not None:
        ax1.add_patch(
            patches.Rectangle(
                (xleft2*xscale, zbot*zscale), x_width*xscale, z_height*zscale,
                linewidth=2, edgecolor="red", facecolor="none", 
                alpha=1,
                label=(
                    f"$w_{{lift}}$ : {wlift2:.2f}\n"
                    rf"$||\vec{{U}}_{{lift}}|| : {Ulift2:.2f}$"
                    ),
                zorder=5
            )
        )
    
    ax1.set_title(f"\nTransect composite - count : {count}\n", fontsize=30)
    ax1.set_xlabel("x distance to extreme [km]", fontsize=20)
    ax1.set_ylabel("altitude [km]", fontsize=20)
    ax1.set_xlim(float(x.min())*xscale, float(x.max())*xscale)
    # ax1.set_xlim(-2, 2)
    ax1.set_ylim(0, float(z.max())*zscale)
    # ax1.set_ylim(0, 0.1)
    ax1.tick_params(axis="x", labelbottom=True, labelsize=15)
    ax1.tick_params(axis="y", labelsize=15)
    ax1.legend(fontsize=15, loc="upper right")
    # ax1.axvline(0, c="green", linewidth=2)
    
    dx_gust = float(x[1] - x[0]) if len(x) > 1 else 1.0
    ax2.bar(
        x*xscale, compg, width=dx_gust*xscale,
        color="green", alpha=0.9, edgecolor="black", align="center"
    )
    ax2.set_ylabel(ylabel="GUST\nProbability", fontsize=20)
    ax2.tick_params(axis="y", labelsize=15)
    ax2.tick_params(
        axis="x", top=True, bottom=False, 
        labeltop=False, labelbottom=False,
        labelsize=15
    )
    ax2.set_xlabel("")
    ax2.invert_yaxis()
    ax2.spines["bottom"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, 
                                    wspace=0.05, hspace=0.02)
    fig.show()
    #%% ALP
    W = ds.W
    ALP = 0.5 * rho * W
    def funn(it):
        fig, ax, cbar = plots._map(
            x    = ds[dim_x]/1e3,
            y    = ds[dim_y]/1e3,
            data = ALP.isel({dim_time: 0, dim_z: it}),
            title_kw  = {
                "label": f"\nALP, z = {ds.z[it]:.2f} m\n",
                "fontsize": 50
            },
            xlabel_kw = {"xlabel": "x [km]", "labelpad":20, "fontsize": 40}, 
            ylabel_kw = {"ylabel": "y [km]", "labelpad":20, "fontsize": 40},
            xticks_kw = {
                "size":15, "labelsize": 40, "pad": 30, "length":5, "width":5
            },
            yticks_kw = {
                "size":15, "labelsize": 40, "pad": 30, "length":5, "width":5
            },
            cbar_kw = {
                "fraction":0.07, "pad":0.05,
                "orientation": "vertical", "extend": "both"
            },
            cbarlabel_kw = {
                "label" : rf"ALP [$kg.m^{{2}}.s^{{3}}$]",
                "labelpad":20, "fontsize":40
            },
            cbarticks_kw = {"labelsize":40, "pad":30, "length":15, "width":5},
            cmap = "RdBu_r",
            vmin = -ALP.isel(z=it).quantile(0.999),
            vmax = ALP.isel(z=it).quantile(0.999),
        )
        return fig
    # fig = funn(1)
    # plots._animate(
    #     plot_fn     = funn,
    #     plot_fn_kw  = {},
    #     times       = ds.z.isel(z=slice(0,15)).values, 
    #     fps         = 4,
    #     dpi         = 100,
    #     filepath    = "", 
    #     filename    = "ALP",
    #     output_fmt  = "mp4",
    # )

    fig, ax = plt.subplots(1,1, figsize=(10,10), dpi=100)
    ax.plot(
        ALP.where((ALP>0) & (algo.GUST>0)).mean(dim=["time", "x", "y"], skipna=True), 
        ds.z
    )
    ax.set_ylim(0,5000)
    ax.set_title("\nALP\n", fontsize=30)
    ax.set_xlabel("ALP [$kg.m^{{2}}.s^{{3}}$]", fontsize=20)
    ax.set_ylabel("z [m]", fontsize=20)
    fig.show()
    #%% COMPOSITE : Plot Quiver
    zmax = 15000
    sw = 50
    quant = 0.999
    dim1, dim2, dim3 = "x", "y", "z"
    
    # field = (algo.rho - algo.rho.mean(dim=[dim1, dim2]))
    # field.attrs["long_name"] = f"rho anomaly ({dim1},{dim2})"
    field = (ds.TABS - ds.TABS.mean(dim=[dim1, dim2]))
    field.attrs["long_name"] = f"TABS anomaly ({dim1},{dim2})"
    # field = ds.W
    
    # centers_field = algo.divUV.isel({dim3:1})
    centers_field = PREC.isel({dim3:1})
    centers_threshold = centers_field.quantile(quant, dim=[dim1, dim2])
    centers = (centers_field >= centers_threshold)
    
    count, comp = _composite_times(
        dim1     =  dim1,
        dim2     =  dim2,
        dim3     =  dim3,
        dim_time =  dim_time,
        field    =  field,
        centers  =  centers,
        sw       =  sw,
        max3     =  zmax,
        periodic =  True
    )
    _, comp_u = _composite_times(
        dim1     =  dim1,
        dim2     =  dim2,
        dim3     =  dim3,
        dim_time =  dim_time,
        field    =  ds.U,
        # field    =  U_corr,
        centers  =  centers,
        sw       =  sw,
        max3     =  zmax,
        periodic =  True
    )
    _, comp_w = _composite_times(
        dim1     =  dim1,
        dim2     =  dim2,
        dim3     =  dim3,
        dim_time =  dim_time,
        field    =  ds.W,
        centers  =  centers,
        sw       =  sw,
        max3     =  zmax,
        periodic =  True
    )
    #%% PLOTS --- Map + Transect + Composite ---
    x, y = field[dim_transect1]/1e3, field[dim_fixed]/1e3
    
    prec = PREC.isel(time=0, z=0)
    prec_q = prec.quantile(0.999, dim=[dim_transect1, dim_fixed])
    y_idx, x_idx = np.where((prec >= prec_q).values)
    precx = prec[dim_transect1].values[x_idx] / 1e3
    precy = prec[dim_fixed].values[y_idx] / 1e3

    fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(30,18), dpi=100, layout="compressed"
        )
    fig, ax1, cbar1 = plots._map(
        x    = x,
        y    = y,
        data = field.isel({dim_time: 0, dim_z: 0}),
        fig  = fig,
        ax   = ax1,
        cbar = None,
        cmap = "RdBu_r",
        discrete_cmap = False,
        num_colors = 10,
        vmin = -field.quantile(0.99),
        vmax = field.quantile(0.99),
        xlim = None,
        ylim = None,
        aspect = "auto",
        pcolor_kw = {},
        cbar_kw   = {
            "fraction": 0.07, "pad": 0.04,
            "orientation": "horizontal", "extend": "both"
            },
        cbarlabel_kw = {
            "fontsize" : 40,
            "labelpad" : 30, 
            "label" : rf"Temperature Anomaly [$K$]"
            },
        cbarticks_kw = {"labelsize": 40},
        title_kw  = {
            "label": "\nTemperature Anomaly\n",
            "fontsize": 50
            }, 
        xlabel_kw = {"xlabel": f"x [km]", "fontsize": 40, "labelpad":30}, 
        ylabel_kw = {"ylabel": f"y [km]", "fontsize": 40, "labelpad":30},
        xticks_kw = {"labelsize": 40, "size": 15}, 
        yticks_kw = {"labelsize": 40, "size": 15},
    )
    ax1.scatter(
        precx, precy, c="black", marker="+", s=40, linewidths=30, 
        label=r"$PREC^{99.9^{th}}$"
        )
    ax1.plot(
        [x[65], x[80]], [y[111], y[111]], 
        c="green", linewidth=8, linestyle="-",
        label="transect example"
    )
    # ax1.legend(fontsize=40, loc="lower right")
    fig, ax2, cbar2 = plots._map(
        x    = comp[dim_transect1]/1e3,
        y    = comp[dim_transect2]/1e3,
        data = comp,
        fig  = fig,
        ax   = ax2,
        cbar = None,
        cmap = "RdBu_r",
        discrete_cmap = False,
        num_colors = 10,
        vmin = -comp.quantile(0.99),
        vmax = comp.quantile(0.99),
        xlim = None,
        ylim = None,
        aspect = "auto",
        pcolor_kw = {},
        cbar_kw   = {
            "fraction": 0.058, "pad": 0.04,
            "orientation": "horizontal", "extend": "both"
            },
        cbarlabel_kw = {
            "fontsize" : 40,
            "labelpad" : 30, 
            "label" : rf"Temperature Anomaly [$K$]"
            },
        cbarticks_kw = {"labelsize": 40},
        title_kw  = {
            "label": f"\nAverage transect ({count} composites)\n",
            "fontsize": 50
            }, 
        xlabel_kw = {"xlabel": f"x [km]", "fontsize": 40, "labelpad":30}, 
        ylabel_kw = {"ylabel": f"z [km]", "fontsize": 40, "labelpad":30},
        xticks_kw = {"labelsize": 40, "size": 15}, 
        yticks_kw = {"labelsize": 40, "size": 15},
    )
    ax2.streamplot(
        x_reg/1e3,
        z_reg/1e3,
        U_reg,
        W_reg,
        density=2,
        linewidth=0.8,
        color="black",
        arrowsize=1.2,
    )

    ax1.set_xticks([0, 50, 100, 150, 200, 250])
    ax1.set_yticks([0, 50, 100, 150, 200, 250])
    ax2.set_xlim(float(comp["x"].min())/1e3, float(comp["x"].max())/1e3)
    ax2.set_ylim(float(comp["z"].min())/1e3, float(comp["z"].max())/1e3)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.05, hspace=0.02)
    fig.show()
    #%% HOVMOLLER : hovmoller composite
    dim_transect = "x"
    dim_fixed = "y"
    iz = 0
    s_factor = 1e-3
    t_factor = 24 # * 60 * 60
    quant = 0.999
    
    field = PW
    # field = PREC.isel({dim_z: 0})
    t0 = field[dim_time][0].item() * t_factor
    pw_dim = field.assign_coords({
        dim_transect : field[dim_transect] * s_factor,
        dim_fixed    : field[dim_fixed] * s_factor,
        dim_time     : field[dim_time] * t_factor - t0,
    })
    prec_dim = PREC.assign_coords({
        dim_transect : PREC[dim_transect] * s_factor,
        dim_fixed    : PREC[dim_fixed] * s_factor,
        dim_time     : PREC[dim_time] * t_factor - t0,
    }).isel(z=iz)
    centers = (prec_dim >= prec_dim.quantile(quant, dim=[dim_transect, dim_fixed]))
    hov, count = _hovmoller_composite(
        field = pw_dim,
        centers = centers,
        dim_time = dim_time,
        dim_transect = dim_transect,
        dim_fixed = dim_fixed,
        tw = 24,
        sw = 25,
        periodic = True,
        verbose = True,
        progress_bar = False,
    )
    #%%
    mask = abs(hov[dim_time]) > 2
    hov = hov.where(mask)
        #%% PLOT
    xpts, ypts = PW[dim_transect]/1e3, PW[dim_fixed]/1e3
    fig, ax = plt.subplots(1, 3, figsize=(36,14), layout="compressed")
    ax1, ax2, ax3 = ax
    common_kw = {
        "title_kw"      : {"fontsize": 50}, 
        "xlabel_kw"     : {"xlabel": f"x [km]", "fontsize": 40}, 
        "ylabel_kw"     : {"ylabel": f"y [km]", "fontsize": 40},
        "xticks_kw"     : {"labelsize": 40, "size": 15, "pad":20}, 
        "yticks_kw"     : {"labelsize": 40, "size": 15, "pad":20},
    }
    map_kw = {
        "vmin"          : field.quantile(0.01),
        "vmax"          : field.quantile(0.99),
        "cmap"          : "Blues",
        "cbar_kw"       : {
            # "fraction": 0.05, "pad": 0.05,
            "ax": ax.tolist(), "location" : "bottom",
            "pad": 0.08, "aspect": 70, "shrink": 1,
        },
        "cbarlabel_kw"  : {"labelpad": 20},
        "cbarticks_kw"  : {"labelsize": 40},
    }

    fig, ax1, cbar = plots._panel(
            fig         = fig,
            ax          = ax1,
            it          = 0,
            x           = xpts,
            y           = ypts,
            data        = field,
            dim_time    = dim_time,
            dim_z       = dim_z,
            iz          = iz,
            # subtitles   = [ds[sub] for sub in subtitles],
            common_kw   = {
                **common_kw,
                "title_kw"  : {
                    **common_kw["title_kw"], 
                    "label": f"\nPrecipitable Water (t0)\n"
                    }
                },
            map_kw      = map_kw,
            verbose     = True,
    )
    fig, ax2, _ = plots._panel(
            fig         = fig,
            ax          = ax2,
            it          = len(PW[dim_time])-1,
            x           = xpts,
            y           = ypts,
            data        = field,
            dim_time    = dim_time,
            dim_z       = dim_z,
            iz          = iz,
            # subtitles   = [ds[sub] for sub in subtitles],
            common_kw   = {
                **common_kw,
                "title_kw"  : {
                    **common_kw["title_kw"], 
                    "label": (f"\nPrecipitable Water (t+"+
                              f"{hov[dim_time][len(hov[dim_time])-1]*2:.0f} h)\n")
                    }
                },
            map_kw      = {
                **map_kw,
                "cbar" : cbar,
            },
            verbose     = True,
    )
    fig, ax3, _ = plots._panel(
            fig         = fig,
            ax          = ax3,
            y           = hov[dim_time],
            x           = hov[dim_transect],
            data        = hov,
            # subtitles   = [ds[sub] for sub in subtitles],
            common_kw   = {
                **common_kw,
                "title_kw"  : {
                    **common_kw["title_kw"], 
                    "label": f"\nHovmöller ({count} composites)\n"
                    },
                "xlabel_kw" : {
                    **common_kw["xlabel_kw"],
                    "xlabel": f"{dim_transect} distance to extreme [km]"
                    },
                "ylabel_kw" : {
                    **common_kw["ylabel_kw"],
                    "ylabel": "time to extreme [h]"},
            },
            map_kw      = {
                **map_kw,
                "aspect"    : "auto",
                "cbar"      : cbar,
            },
            verbose     = True,
    )
    
    cbar.set_label(r"Precipitable Water [$kg.m^{-2}$]", fontsize=50, labelpad=20)
    # cbar.ax.locator_params(axis="x", nbins=7)
    # cbar.set_ticks([300, 301, 302, 303])

    y1, x1 = np.where(centers.isel({dim_time: 0}))
    ax1.scatter(
        xpts[x1], ypts[y1], 
        c="firebrick", marker="+", s=150, 
        label=r"$PREC^{99.9^{th}}$", linewidth=3,
    )
    # ax1.legend(fontsize=40, loc="upper left")
    y2, x2 = np.where(centers.isel({dim_time: -1}))
    ax2.scatter(
        xpts[x2], ypts[y2], 
        c="firebrick", marker="+", s=150, 
        label=r"$PREC^{99.9^{th}}$", linewidth=3,
    )
    # ax2.legend(fontsize=40, loc="upper left")
    ax3.axvline(0, color="k", linewidth=1, linestyle="--", alpha=0.7)
    ax3.axhline(0, color="k", linewidth=1, linestyle="--", alpha=0.7)
    ax1.set_xticks([0,50,100,150,200,250])
    ax1.set_yticks([0,50,100,150,200,250])
    ax2.set_xticks([0,50,100,150,200,250])
    ax2.set_yticks([0,50,100,150,200,250])
    # ax3.set_xticks([-100,-50,0,50,100])
    ax3.set_yticks([-6,-4,-2,0,2,4,6])
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.1, hspace=0.02)
    fig.show()
    fig.savefig(
        f"{Path(filename).stem}_hov{dim_transect}.png", dpi=100
    )
    #%% HOVMOLLER : Gaussian convolution & speed
    mu = np.array([0.0, 0.0])  # Gaussian mean value
    sigma = np.array([[1.0, -0.985],[-0.985, 1.0]])  # Gaussian variance
    theta_range_rad = np.linspace(0, np.pi, 1800)    # Angle values for gaussian filter
    theta_range = np.degrees(theta_range_rad)
    # hov_normalized = (
    #     (hov - hov.mean()) / hov.std()
    # )
    hov_normalized = hov
    gaussians, multi_conv = autocorrelation._multi_angle_convolution(
            autocorrelation = hov_normalized, 
            theta_range_rad = theta_range_rad, 
            mu = mu,
            sigma = sigma,
    )
    (alignment_score, R, alignment_sharpness, amplitude_norm,
    fit, fit_amplitude, fit_mean_deg, fit_std_deg,
    convomax, convomax_angle) = autocorrelation._anisotropy(
        multi_angle_convolution = multi_conv - multi_conv.min(),
        theta_range_rad = theta_range_rad,
        fit_function = "gauss",
        max_amplitude = 0.05,
        verbose = True,
        plot = False,
    )
    angle = np.radians(convomax_angle)
    dangle = np.pi / len(theta_range_rad)   # Angle resolution [rad]
    print(
        f"min {multi_conv.min():.2e}"
        + f" - max {multi_conv.max():.2e}"
        + f" - mean {multi_conv.mean():.2e}"
        + f"\nR² : {R:.2f}"
        + f"\nstd : {fit_std_deg:.2f}"
        + f"\namplitude : {fit_mean_deg:.2f}"
        + f"\nscore : {alignment_score:.2f}"
    )
    print(f"angle {convomax_angle:.2f}")
    
    # Speed
    x = hov[dim_transect]
    dx = float(x[1] - x[0])     # X resolution
    Dx = np.abs(x[-1] - x[0])   # X domain

    time = hov[dim_time]
    dt = float(time[1] - time[0])   # Time resolution
    Dt = np.abs(time[-1] - time[0]) # Time domain
    
    v = Dx / (Dt * np.tan(angle))
    dv = (Dx/Dt) * np.sqrt(
        (dangle / np.sin(angle)**2)**2 
        + (dx / (Dx*np.tan(angle)))**2 
        + (dt / (Dt*np.tan(angle)))**2
    )
    print(f"v = {v:.2f} +- {dv:.2f}")
    
    fig, (ax1,ax2) = plt.subplots(1,2,figsize=(16,6))
    sc1 = ax1.pcolormesh(
        hov_normalized[dim_transect], hov_normalized[dim_time], hov_normalized,
        cmap='Blues')
    idx = np.argmin(np.abs(theta_range - convomax_angle))
    ax1.contourf(
        hov_normalized[dim_transect], hov_normalized[dim_time],
        gaussians[idx], 
        # levels=[0.5, 1.5], 
        cmap="Reds", alpha=0.3)
    cbar1 = fig.colorbar(sc1, ax=ax1)
    ax2.plot(theta_range, multi_conv - multi_conv.min())
    ax2.plot(theta_range, fit)
    # ax2.set_ylim(0, 0.2)
    fig.show()
        #%% PLOT
    fig, ax = plt.subplots(1,1, figsize = (20,15))
    sc = ax.pcolormesh(
        hov[dim_transect], hov[dim_time],
        hov, cmap="Blues", shading="auto"
    )
    cbar = plt.colorbar(sc, ax=ax)
    
    ax.contourf(
        hov[dim_transect],
        hov[dim_time], 
        gaussians[0],
        # np.where(gaussians[0] > 0.01, gaussians[0], np.nan),
        cmap="Reds",
        alpha=0.3
        )
    cbar.set_label(hov.attrs.get("units", "").strip(), fontsize=20)
    ax.axvline(0, color="k", linewidth=1, linestyle="--", alpha=0.7)
    ax.axhline(0, color="k", linewidth=1, linestyle="--", alpha=0.7)
    ax.set_xlabel("distance to the extreme [km]", fontsize=20)
    ax.set_ylabel("time [h]", fontsize=20)
    ax.tick_params("x", labelsize=20)
    ax.tick_params("y", labelsize=20)
    ax.set_xlim(float(hov[dim_transect].min()), float(hov[dim_transect].max()))
    ax.set_ylim(float(hov[dim_time].min()), float(hov[dim_time].max()))
    plt.show()
    #%% HOVMOLLER : OLD hovmoller average y
    s_factor = 1e-3
    t_factor = 24
    t0 = PW[dim_time][0].item() * t_factor

    pw_dim = PW.assign_coords({
        dim_x:    PW[dim_x] * s_factor,
        dim_y:    PW[dim_y] * s_factor,
        dim_time: PW[dim_time] *t_factor - t0,
    })
    prec_dim = PREC.assign_coords({
        dim_x:    PREC[dim_x] * s_factor,
        dim_time: PREC[dim_time] * t_factor - t0,
    })
    hov, extremes = OLD_hovmoller(
        field = pw_dim,
        field_extreme = prec_dim,
        dim_time = "time",
        dim_x = "x",
        dim_y = "y",
    )
    fig, ax = plt.subplots(1,1, figsize = (20,15))
    sc = ax.pcolormesh(hov[dim_x], hov[dim_time], hov, cmap="Blues")
    cbar = plt.colorbar(sc, ax=ax)
    ax.scatter(extremes, hov[dim_time], c="red", marker="+", s=100)
    cbar.set_label(hov.units.strip(), fontsize=20)
    ax.axvline(0, color="k", linewidth=1, linestyle="--", alpha=0.7)
    ax.axhline(0, color="k", linewidth=1, linestyle="--", alpha=0.7)
    ax.set_xlabel("distance to the extreme [km]", fontsize=20)
    ax.set_ylabel("time [h]", fontsize=20)
    ax.tick_params("x", labelsize=20)
    ax.tick_params("y", labelsize=20)
    plt.show()
    #%% HOVMOLLER : OLD Gaussian convolution & speed
    mu = np.array([0.0, 0.0])  # Gaussian mean value
    sigma = np.array([[1.0, -0.985],[-0.985, 1.0]])  # Gaussian variance
    theta_range_rad = np.linspace(0, np.pi, 1800)    # Angle values for gaussian filter

    x = pw_dim[dim_x]
    nx = len(x)
    dx = float(x[1] - x[0])     # X resolution
    Dx = np.abs(x[-1] - x[0])   # X domain

    time = pw_dim[dim_time]
    nt = len(time)
    dt = float(time[1] - time[0])   # Time resolution
    Dt = np.abs(time[-1] - time[0]) # Time domain

    field_normalized = (
        (field - field.mean()) / field.std()
    )
    multi_conv = autocorrelation._multi_angle_convolution(
            autocorrelation = field_normalized, 
            theta_range_rad = theta_range_rad, 
            mu = mu, 
            sigma = sigma,
        )
    align, convomax_angle = autocorrelation._alignment(
        multi_angle_convolution = multi_conv,
        theta_range_rad = theta_range_rad,
        verbose = True
    )
    print(f"min {multi_conv.min():.2e} - max {multi_conv.max():.2e} - mean {multi_conv.mean():.2e}")
    print(f"angle {convomax_angle:.2f}")
    # ── Speed ────────────────────────────────────────────────
    angle = np.radians(convomax_angle)
    dangle = np.pi / len(theta_range_rad)   # Angle resolution [rad]

    v = Dx / (Dt * np.tan(angle))
    dv = (Dx/Dt) * np.sqrt(
        (dangle / np.sin(angle)**2)**2 
        + (dx / (Dx*np.tan(angle)))**2 
        + (dt / (Dt*np.tan(angle)))**2
    )

    print(f"v = {v:.2f} +- {dv:.2f}")
    conv, gaussian_filter = autocorrelation._convolution_with_gaussian(
        autocorrelation = field_normalized, 
        theta = angle,
        mu = mu,
        sigma = sigma,
        plot_gaussian = False,
        cmap="Blues",
        )
    fig, ax = plt.subplots(1,1, figsize = (20,15))
    sc = ax.pcolormesh(field[dim_x], field[dim_time], field, cmap="Blues")
    cbar = plt.colorbar(sc, ax=ax)
    ax.scatter(extremes, field[dim_time], c="red", marker="+", s=100)
    ax.contourf(
        field[dim_x], field[dim_time], 
        gaussian_filter, 
        cmap="viridis", 
        origin="lower", alpha=0.4
        )
    cbar.set_label(field.units.strip(), fontsize=20)
    ax.axvline(0, color="k", linewidth=1, linestyle="--", alpha=0.7)
    ax.axhline(0, color="k", linewidth=1, linestyle="--", alpha=0.7)
    ax.set_xlabel("distance to the extreme", fontsize=20)
    ax.set_ylabel("time", fontsize=20)
    ax.tick_params("x", labelsize=20)
    ax.tick_params("y", labelsize=20)
    plt.show()
    #%% HOVMOLLER : Plot gaussian convolution
    mu = np.array([0.0, 0.0])  # Gaussian mean value
    sigma = np.array([[1.0, -0.985],[-0.985, 1.0]])  # Gaussian variance
    
    conv, gaussian_filter = autocorrelation._convolution_with_gaussian(
        autocorrelation = hov_normalized, 
        theta = 92*np.pi/180,
        mu = mu,
        sigma = sigma,
        plot_gaussian = False,
        cmap="Blues",
        )
    fig, ax = plt.subplots(1,1,figsize=(20,15))
    sc = ax.pcolor(
        hov_normalized, cmap="Blues"
        )
    ax.contourf(
        gaussian_filter, cmap="viridis", origin="lower", alpha=0.5
        )
    cbar = fig.colorbar(sc, ax=ax)