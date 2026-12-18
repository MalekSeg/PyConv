import numpy as np
import dask
import xarray as xr
xr.set_options(use_new_combine_kwarg_defaults=True)
import time as timeit
from scipy.ndimage import label, binary_dilation
from skimage.measure import regionprops, regionprops_table
import matplotlib.pyplot as plt
import traceback
from PyConv import util, physics

##############################################################################
#                               DETECTION
##############################################################################
def _domain_area_and_cells(x_vals: np.ndarray, y_vals: np.ndarray, xgrid_position: str, ygrid_position: str):
    """Compute 2D cell areas and total domain area from 1D coordinate arrays."""
    cell_area = util.compute_cell_area(
        x=x_vals, y=y_vals, xgrid_position=xgrid_position, ygrid_position=ygrid_position
    )
    domain_area = max(float(cell_area.sum()), 1e-12)
    return cell_area, domain_area


def _label_and_stats_2d(
    mask_2d: np.ndarray,
    cell_area: np.ndarray,
    domain_area: float,
    merge: bool = False,
    periodic: bool = False,
):
    """Label 2D boolean mask, optionally merge objects, and compute count/density/area stats."""
    if not np.any(mask_2d):
        return np.zeros(mask_2d.shape, dtype=np.int32), 0, 0.0, 0.0, 0.0, 0.0
    labeled, _ = label(mask_2d)
    if merge:
        labeled = util.merge_labels(labeled)
        if periodic:
            labeled = util.merge_labels_periodic(labeled)
    labeled = np.asarray(labeled, dtype=np.int32)
    labels = np.unique(labeled)
    labels = labels[labels != 0]
    n_obj = int(len(labels))
    if n_obj == 0:
        return labeled, 0, 0.0, 0.0, 0.0, 0.0
    d_obj = float(n_obj / domain_area)
    areas = np.bincount(labeled.ravel(), weights=cell_area.ravel())[labels]
    return labeled, n_obj, d_obj, float(areas.sum()), float(areas.mean()), float(areas.std())


def _cold_byhmix_2d(mask_2d: np.ndarray, periodic: bool = False) -> np.ndarray:
    """Label and merge cold pools from an hmix threshold mask."""
    if not np.any(mask_2d):
        return np.zeros(mask_2d.shape, dtype=np.int32)
    labeled, _ = label(mask_2d)
    merged = util.merge_labels(labeled)
    if periodic:
        merged = util.merge_labels_periodic(merged)
    return np.asarray(merged, dtype=np.int32)


def _filter_dens_by_hcp_2d(dens: np.ndarray, hmix_arr: np.ndarray, hcp_arr: np.ndarray) -> np.ndarray:
    """Reject DENS objects whose mean (hcp - hmix) <= mean(hmix) or < 0 in O(H*W) via np.bincount."""
    dens_out = np.asarray(dens, dtype=np.int32).copy()
    max_lbl = int(dens_out.max()) if dens_out.size > 0 else 0
    if max_lbl <= 0:
        return dens_out
    dstrat_flat = (hcp_arr - hmix_arr).ravel()
    hmix_flat = hmix_arr.ravel()
    lbl_flat = dens_out.ravel()
    valid_ds = (lbl_flat > 0) & (~np.isnan(dstrat_flat))
    valid_hm = (lbl_flat > 0) & (~np.isnan(hmix_flat))
    # Single O(H*W) bincount pass replaces O(N_objects * H * W) per-label boolean scans
    cnt_ds = np.bincount(lbl_flat[valid_ds], minlength=max_lbl + 1)
    sum_ds = np.bincount(lbl_flat[valid_ds], weights=dstrat_flat[valid_ds], minlength=max_lbl + 1)
    cnt_hm = np.bincount(lbl_flat[valid_hm], minlength=max_lbl + 1)
    sum_hm = np.bincount(lbl_flat[valid_hm], weights=hmix_flat[valid_hm], minlength=max_lbl + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_ds = np.where(cnt_ds > 0, sum_ds / cnt_ds, np.nan)
        mean_hm = np.where(cnt_hm > 0, sum_hm / cnt_hm, np.nan)
    drop_lut = (mean_ds <= mean_hm) | (mean_ds < 0)
    drop_lut[0] = False
    if np.any(drop_lut):
        dens_out[drop_lut[dens_out]] = 0
    return dens_out


def _dens_2d(
    cold_arr: np.ndarray,
    gust_arr: np.ndarray,
    hmix_arr: np.ndarray | None,
    hcp_arr: np.ndarray | None,
    cell_area: np.ndarray,
    domain_area: float,
    filter_hcp: bool = False,
):
    """2D NumPy kernel for DENS: keep COLD objects touching GUST; optionally also return hcp-filtered mask."""
    if not np.any(cold_arr) or not np.any(gust_arr):
        zeros = np.zeros(cold_arr.shape, dtype=np.int32)
        if filter_hcp:
            return zeros, 0, 0.0, 0.0, 0.0, 0.0, zeros.copy()
        return zeros, 0, 0.0, 0.0, 0.0, 0.0
    dens = util.keep_touching_labels(cold_arr, gust_arr).astype(np.int32)
    labels = np.unique(dens)
    labels = labels[labels != 0]
    n_dens = int(len(labels))
    if n_dens == 0:
        if filter_hcp:
            return dens, 0, 0.0, 0.0, 0.0, 0.0, dens.copy()
        return dens, 0, 0.0, 0.0, 0.0, 0.0
    d_dens = float(n_dens / domain_area)
    areas = np.bincount(dens.ravel(), weights=cell_area.ravel())[labels]
    if filter_hcp:
        dens_filtered = (
            _filter_dens_by_hcp_2d(dens, hmix_arr, hcp_arr)
            if (hmix_arr is not None and hcp_arr is not None)
            else dens.copy()
        )
        return dens, n_dens, d_dens, float(areas.sum()), float(areas.mean()), float(areas.std()), dens_filtered
    return dens, n_dens, d_dens, float(areas.sum()), float(areas.mean()), float(areas.std())


def _cgust_2d(u_arr: np.ndarray, v_arr: np.ndarray, dens_arr: np.ndarray, gust_arr: np.ndarray) -> float:
    """2D NumPy kernel for CGUST wake propagation speed."""
    if not np.any(dens_arr) or not np.any(gust_arr):
        return np.nan
    dens_touch = binary_dilation(dens_arr > 0, structure=np.ones((3, 3)))
    touching_ids = np.unique(gust_arr[dens_touch])
    touching_ids = touching_ids[touching_ids != 0]
    if len(touching_ids) == 0:
        return np.nan
    mask = np.isin(gust_arr, touching_ids) & (dens_arr.astype(bool))
    if not np.any(mask):
        return np.nan
    u = float(np.nanmean(u_arr[mask]))
    v = float(np.nanmean(v_arr[mask]))
    return float(np.sqrt(u**2 + v**2))


def _gust_width_mean_2d(gust_arr: np.ndarray, pixel_scale: float) -> float:
    """2D NumPy kernel for mean gust front width [m]."""
    if not np.any(gust_arr):
        return np.nan
    # regionprops_table avoids allocating full RegionProperties wrappers for thousands of objects
    tbl = regionprops_table(gust_arr.astype(int), properties=("axis_minor_length",))
    widths = tbl["axis_minor_length"] * pixel_scale
    return float(np.mean(widths)) if widths.size > 0 else np.nan


def get_density(
        T: xr.DataArray, 
        P: xr.DataArray,
        Rd: float = 287,
        verbose: bool = True
    ):
        """
        Computes volumic mass [kg/m3] as a function of Pressure [Pa] and Temperature [K] 
        for dry air (ideal gas)
        
        Parameters
        ----------
        T : xr.DataArray, shape(t, z, y, x)
        Temperature [K].
        
        P : xr.DataArray, shape(t, z, y, x) or (time, z)
            Pressure [Pa].

        Rd : float, default = 287
            Dry air specific constant [J/K/kg].

        verbose : bool, optional
            If True print details.

        Returns
        -------
        rho : xr.DataArray, shape(t,z,y,x)
            Density [kg/m3]
        """
        util.check_dataarray(T, "T")
        util.check_dataarray(P, "P")
        util.check_positive(Rd, "Rd")
        try:
            show_timer = util.should_log_time(verbose, T, P)
            if show_timer:
                start_time = timeit.time()
                print("Density...", end="\r")

            rho = (1 / T) * P / Rd # in this order because p has only z dim

            rho.attrs = {
                "long_name": "Dry air volumic mass",
                "units": "kg/m3",
            }
            rho = rho.rename("rho")

            if show_timer:
                end_time = timeit.time()
                print("Density... Done"+
                      f"\t({end_time - start_time:.2f}s)")
            
            return rho
        except Exception:
            print(f"density failed\n{traceback.format_exc()}")
            return
        

def get_potential_temperature(
        T: xr.DataArray, 
        P: xr.DataArray, 
        P0: float = 1e5, 
        Rd: float = 287, 
        Cp: float = 1006, 
        verbose: bool = True
    ):
    """
    Computes potential temperature [K] from Temperature [K] and Pressure [Pa]
    Definition : Conserved in any adiabatic air motion.
    
    Parameters
    ----------
    T : xr.DataArray, shape(t, z, y, x)
        Temperature [K].

    P : xr.DataArray, shape(t, z, y, x) or (time, z)
        Pressure [Pa].
    
    P0 : float, default = 1e5
        Standard Pressure [Pa].
    
    Rd : float, default = 287
        Dry air gas constant [J/kg/K].

    Cp : float, default = 1006
        Dry air specific heat capacity [J/kg/K].

    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    theta : xr.DataArray
        Potential temperature [K].
    """
    util.check_dataarray(T, "T")
    util.check_dataarray(P, "P")
    util.check_positive(P0, "P0")
    util.check_positive(Rd, "Rd")
    util.check_positive(Cp, "Cp")
    try:
        show_timer = util.should_log_time(verbose, T, P)
        if show_timer:
            start_time = timeit.time()
            print("Potential temperature...", end="\r")

        K = Rd / Cp
        theta = xr.DataArray(T * (P0/P)**K)  # [K] potential temperature
        
        theta.attrs = {
            "long_name" : "Potential Temperature",
            "units" : "K",
            }
        theta = theta.rename("theta")
        
        if show_timer:
            end_time = timeit.time()
            print("Potential temperature... Done"+
                  f"\t({end_time - start_time:.2f}s)")

        return theta
    except Exception:
        print(f"potential_temperature failed\n{traceback.format_exc()}")
        return


def get_virtual_potential_temperature(
        QV: xr.DataArray, 
        theta: xr.DataArray, 
        verbose: bool = True
    ):
    """
    Computes the virtual potential temperature from "potential temperature" [K]
    "water vapor mixed ratio" and "liquid water mixed ratio" [kg water/kg air]
    
    Parameters
    ----------
    QV : xr.DataArray
        Water vapor mixed ratio [kg/kg].
    
    theta : xr.DataArray
        Potential temperature [K].

    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    theta_v : xr.DataArray
        Virtual potential temperature [K].
    """
    util.check_dataarray(QV, "QV")
    util.check_dataarray(theta, "theta")
    try:
        show_timer = util.should_log_time(verbose, QV, theta)
        if show_timer:
            start_time = timeit.time()
            print("Virtual potential temperature...", end="\r")
        
        theta_v = xr.DataArray(theta * (1 + 0.61 * QV))
        
        theta_v.attrs = {
            "long_name" : "Virtual Potential Temperature",
            "units" : "K",
            }
        theta_v = theta_v.rename("theta_v")
        
        if show_timer:
            end_time = timeit.time()
            print("Virtual potential temperature... Done"+
                  f"\t({end_time - start_time:.2f}s)")
        
        return theta_v
    except Exception:
        print(f"virtual_potential_temperature failed\n{traceback.format_exc()}")
        return


def get_theta_v_tilde(
        dim_z: str, 
        rho: xr.DataArray, 
        theta_v: xr.DataArray, 
        zmax: float = 3e3, 
        zgrid_position: str = "midpoint",
        verbose: bool = True
    ):
    """
    Computes the virtual potential temperature mass-weighted average at each altitude (up to 3km),
    used to define "hmix" the mixed layer height by using a threshold based on "theta_v".
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.
    
    rho : xr.DataArray, shape(z, y, x)
        Density [kg/m3].
    
    theta_v : xr.DataArray, shape(z, y, x)
        Virtual potential temperature [K].

    zmax : float, default = 3000
        Maximum altitude [m] to which we integrate.
    
    zgrid_position : str, default "midpoint"
        "midpoint" if z represents cell centers; "edge" if z represents cell interfaces.

    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    theta_v_tilde : xr.DataArray, shape(z, y, x)
        Virtual potential temperature mass-weighted average
    """
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(rho, "rho", required_dims=[dim_z])
    util.check_dataarray(theta_v, "theta_v", required_dims=[dim_z])
    util.check_positive(zmax, "zmax")
    util.check_option(zgrid_position, ["midpoint", "edge"], "zgrid_position")
    try:
        show_timer = util.should_log_time(verbose, rho, theta_v)
        if show_timer:
            start_time = timeit.time()
            print("Virtual potential temperature mass weigthed average...", end="\r")
        
        z = rho[dim_z]
        dz = util.dz(z, zgrid_position=zgrid_position)

        # Clamp zmax to the actual z range
        zmax = min(zmax, float(z[-1].values)) # In case zmax > z.max()

        # We only compute between z0 and zmax (inclusive) to save computing time
        zmax_i = util.find_nearest_index(z, zmax, dim=dim_z)
        
        # Get density [kg/m2] and virtual potential temperature [K] 
        rho = rho.isel({dim_z: slice(None, zmax_i + 1)})
        theta_v = theta_v.isel({dim_z: slice(None, zmax_i + 1)})
        
        # Get dz
        dz = dz.isel({dim_z: slice(None, zmax_i + 1)})
        
        # Upper term integral : virtual potential temperature [K] x volumic mass [kg/m3]
        theta_rho_DZ = (theta_v * rho * dz).cumsum(dim = dim_z)
        # Lower term integral : volumic mass [kg/m3]
        rho_DZ = (rho * dz).cumsum(dim = dim_z)
        # Virtual potential temperature mass-weighted average [K]
        theta_v_tilde = theta_rho_DZ / rho_DZ
        # DataArray metadata
        theta_v_tilde.attrs = {
            "long_name": "Virtual potential temperature mass-weighted average",
            "units" : "K"
        }
        theta_v_tilde = theta_v_tilde.rename("theta_v_tilde")
        
        if show_timer:
            end_time = timeit.time()
            print("Virtual potential temperature mass weigthed average... Done"+
                  f"\t({end_time - start_time:.2f}s)")
        
        return theta_v_tilde
    except Exception:
        print(f"theta_v_tilde failed\n{traceback.format_exc()}")
        return      


def get_hmix_interpolate(
        dim_z: str, 
        theta_v: xr.DataArray, 
        threshold_theta_v: xr.DataArray, 
        zmax: float = 3000
    ):
    """
    Interpolate hmix: the altitude where theta_v >= threshold_theta_v.
    At each horizontal point (y, x), this function interpolates the 
    height at which the virtual potential temperature (theta_v) first 
    exceeds the threshold value (theta_v_tilde). If no value meets this 
    condition along the vertical (z), hmix is set to zmax.
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.

    theta_v : xr.DataArray, shape(z, y, x)
        Virtual potential temperature [K].
    
    threshold_theta_v : xr.DataArray, shape(z, y, x)
        Virtual potential temperature threshold.
    
    zmax : float, default 3000
        Maximum altitude [m] if no point satisfies the condition.
    
    Returns
    -------
    hmix : xr.DataArray, shape(y, x)
        Mixed-layer height [m].
    """
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(theta_v, "theta_v", required_dims=[dim_z])
    util.check_dataarray(threshold_theta_v, "threshold_theta_v")
    util.check_positive(zmax, "zmax")
    try:
        z = theta_v[dim_z]

        # Clamp zmax to actual z range so fallback stays within 
        # bounds for interp_z2D
        zmax = min(zmax, float(z[-1].values))   # In case zmax > z.max()

        def _hmix_interp_block(thtv_arr: np.ndarray, thresh_arr: np.ndarray, z_vals: np.ndarray, zmax_val: float) -> np.ndarray:
            mask = thtv_arr >= thresh_arr
            valid_points = np.any(mask, axis=-1)
            z_idx = np.clip(np.argmax(mask, axis=-1), 1, len(z_vals) - 1)
            idx_up = z_idx[..., np.newaxis]
            idx_lo = (z_idx - 1)[..., np.newaxis]

            z_upper = z_vals[z_idx]
            z_lower = z_vals[z_idx - 1]
            theta_upper = np.take_along_axis(thtv_arr, idx_up, axis=-1)[..., 0]
            theta_lower = np.take_along_axis(thtv_arr, idx_lo, axis=-1)[..., 0]
            thresh_upper = np.take_along_axis(thresh_arr, idx_up, axis=-1)[..., 0]
            thresh_lower = np.take_along_axis(thresh_arr, idx_lo, axis=-1)[..., 0]

            denom = theta_upper - theta_lower - thresh_upper + thresh_lower
            safe_denom = np.where(denom != 0, denom, 1.0)
            hmix_interp = z_lower + (thresh_lower - theta_lower) * (z_upper - z_lower) / safe_denom
            hmix_interp = np.where(denom != 0, hmix_interp, z_upper)
            return np.where(valid_points, hmix_interp, zmax_val)

        z_vals = z.values
        thtv_c = util.ensure_core_dim_unchunked(theta_v, [dim_z])
        thresh_c = util.ensure_core_dim_unchunked(threshold_theta_v.broadcast_like(theta_v), [dim_z])
        hmix = xr.apply_ufunc(
            lambda tv, th: _hmix_interp_block(tv, th, z_vals, zmax),
            thtv_c,
            thresh_c,
            input_core_dims=[[dim_z], [dim_z]],
            output_core_dims=[[]],
            dask="parallelized",
            output_dtypes=[float],
        )
        return hmix
    except Exception:
        print(f"hmix_interpolate failed\n{traceback.format_exc()}")
        return


def get_hmix(
        dim_z: str,
        theta_v: xr.DataArray, 
        theta_v_tilde: xr.DataArray, 
        threshold_hmix: float = 0.2, 
        zmax: float = 3e3, 
        interpolate: bool = True, 
        verbose: bool = True
    ):
    """
    Compute the mixed layer height (hmix).
    Returns the lowest altitude `z` above `Zmin` where the virtual potential temperature 
    `θv` exceeds its mass-weighted average from `Zmin` to `z`. This defines the 
    mixed layer height.
    
    Based on Rochetin et al. (2021).
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.
    
    theta_v : xr.DataArray
        Virtual potential temperature [K].

    theta_v_tilde : xr.DataArray
        Virtual potential temperature mass-weighted average [K].
    
    threshold_hmix : float, default = 0.2

    zmax : float, default = 3000
        Limit altitude for the vertical average of theta_v

    interpolate : bool, optional
        If True, interpolate `hmix` for smoother vertical resolution.
        Default is False.
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    hmix : xr.DataArray, shape (t,x,y)
        Mixed layer height in meters.
    """
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(theta_v, "theta_v", required_dims=[dim_z])
    util.check_dataarray(theta_v_tilde, "theta_v_tilde")
    util.check_positive(zmax, "zmax")
    try:
        z = theta_v[dim_z]
        
        # Clamp zmax to actual z range
        zmax = min(zmax, float(z[-1].values)) # In case zmax > z.max()

        show_timer = util.should_log_time(verbose, theta_v, theta_v_tilde)
        if show_timer:
            start_time = timeit.time()
            print(f"hmix (interpolate {interpolate})...", end="\r")
        
        if interpolate:
            # Threshold for each level "z" (t,y,x)
            threshold_theta_v = theta_v_tilde + threshold_hmix
            
            hmix = get_hmix_interpolate(
                    dim_z = dim_z,
                    theta_v = theta_v,
                    threshold_theta_v = threshold_theta_v,
                    zmax=zmax
                    )
        else:
            # Threshold for each level "z" (t,y,x)
            threshold_theta_v = theta_v_tilde + threshold_hmix
            
            # Boolean array where condition is met
            mask = theta_v >= threshold_theta_v
            
            # Find the first altitude z that satisfies the condition for each (t,y,x) point
            hmix = z.where(mask).min(dim=dim_z)

            # If mask was never satisfied, fall back to max z
            hmix = hmix.where(hmix.notnull(), zmax)

        # DataArray
        hmix.attrs = {"long_name": "Mixed layer height", "units" : "m"}
        hmix = hmix.rename("hmix")

        if show_timer:
            end_time = timeit.time()
            print(f"hmix (interpolate {interpolate})... Done "+
                f"\t({end_time - start_time:.2f}s)")    
            
        return hmix
    except Exception:
        print(f"hmix failed\n{traceback.format_exc()}")
        return


def interp_z1D(
        dim_z: str, 
        variable: xr.DataArray,
        z_interp: float
    ):
    """
    Linearly interpolate a 3D variable (z, y, x) at a given altitude.
    Performs a vertical linear interpolation of the input variable to extract its
    value at the specified altitude `z_interp`.
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.

    variable : xr.DataArray, shape(z, y, x)
        Variable to interpolate along the vertical axis.
    
    z_interp : float
        Target altitude at which to interpolate the variable.
    
    Returns
    -------
    interp_var : xr.DataArray, shape(y, x)
        Interpolated values of the variable at the specified altitude.
    """
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(variable, "variable", required_dims=[dim_z])
    util.check_type(z_interp, (int, float, np.number), "z_interp")
    try:
        z = variable[dim_z]

        z_min = min(float(z[0].values), float(z[-1].values))
        z_max = max(float(z[0].values), float(z[-1].values))
        z_interp = float(np.clip(z_interp, z_min, z_max))
        
        # Find [zlower; zupper] indexes around z_interp
        is_ascending = bool(float(z[-1].values) >= float(z[0].values))
        if is_ascending:
            z_index_upper = int((z >= z_interp).argmax(dim=dim_z))  # First z >= z_interp
        else:
            z_index_upper = int((z <= z_interp).argmax(dim=dim_z))  # First z <= z_interp
        if z_index_upper == 0:
            return variable.isel({dim_z: 0})
        z_index_lower = z_index_upper - 1  # First lower z 
        
        # Select variable and z values corresponding
        z_upper = _index_z(z, dim_z, z_index_upper)
        z_lower = _index_z(z, dim_z, z_index_lower)
        var_upper = variable.isel({dim_z: z_index_upper})
        var_lower = variable.isel({dim_z: z_index_lower})
        
        denom = (z_upper - z_lower)
        if denom == 0:
            return var_upper
        # Linear interpolation: var_interp = var_low + (z_interp - z1) * (var_up - var_low) / (zup - zlow) 
        interp_var = var_lower + (z_interp - z_lower) * (var_upper - var_lower) / denom
        
        return interp_var
    except Exception:
        print(f"interp_z1D failed\n{traceback.format_exc()}")
        return


def _index_z(z: xr.DataArray, dim_z: str, index):
    """Index 1D vertical coordinate ``z`` with a scalar or (possibly Dask-chunked) DataArray."""
    if isinstance(index, xr.DataArray) and hasattr(index.data, "chunks"):
        # Indexing an unchunked 1D coordinate with a chunked DataArray raises ValueError in xarray
        z_chunked = xr.DataArray(z.values, dims=[dim_z]).chunk({dim_z: -1})
        return z_chunked.isel({dim_z: index})
    return z.isel({dim_z: index})


def _interp_z_block(
    var_z: np.ndarray,
    z_target: np.ndarray,
    z_vals: np.ndarray,
    z_min: float,
    z_max: float,
    is_ascending: bool,
) -> np.ndarray:
    """NumPy block kernel along trailing vertical axis (-1) for lazy vertical interpolation."""
    z_t = np.clip(np.asarray(z_target, dtype=np.float64), z_min, z_max)
    if is_ascending:
        z_idx_up = np.argmax(z_vals >= z_t[..., np.newaxis], axis=-1)
    else:
        z_idx_up = np.argmax(z_vals <= z_t[..., np.newaxis], axis=-1)
    z_idx_lo = np.maximum(z_idx_up - 1, 0)

    z_up = z_vals[z_idx_up]
    z_lo = z_vals[z_idx_lo]
    var_up = np.take_along_axis(var_z, z_idx_up[..., np.newaxis], axis=-1)[..., 0]
    var_lo = np.take_along_axis(var_z, z_idx_lo[..., np.newaxis], axis=-1)[..., 0]

    denom = z_up - z_lo
    safe_denom = np.where(denom == 0, 1.0, denom)
    interp = var_lo + (z_t - z_lo) * (var_up - var_lo) / safe_denom
    return np.where(z_idx_up == 0, var_up, interp)


def _select_z_block(var_z: np.ndarray, z_target: np.ndarray, z_vals: np.ndarray, is_ascending: bool) -> np.ndarray:
    """NumPy block kernel selecting first vertical level >= z_target (or <= when descending)."""
    z_t = np.asarray(z_target, dtype=np.float64)
    if is_ascending:
        z_idx = np.argmax(z_vals >= z_t[..., np.newaxis], axis=-1)
    else:
        z_idx = np.argmax(z_vals <= z_t[..., np.newaxis], axis=-1)
    return np.take_along_axis(var_z, z_idx[..., np.newaxis], axis=-1)[..., 0]


def _select_z_level(dim_z: str, variable: xr.DataArray, z_target: xr.DataArray) -> xr.DataArray:
    """
    Lazily select the value of ``variable`` at the first vertical level >= ``z_target``.
    Using ``xr.apply_ufunc`` with ``dim_z`` as the only core dim avoids xarray's
    chunked-indexer vindex errors when ``variable`` is chunked along ``dim_z`` while
    keeping horizontal ``(y, x)`` Dask chunks parallel.
    """
    z = variable[dim_z]
    z_vals = np.asarray(z.values, dtype=np.float64)
    is_ascending = bool(z_vals[-1] >= z_vals[0])
    var_c = util.ensure_core_dim_unchunked(variable, [dim_z])
    z_target_da = z_target if isinstance(z_target, xr.DataArray) else xr.DataArray(float(z_target))
    return xr.apply_ufunc(
        lambda v, zt: _select_z_block(v, zt, z_vals, is_ascending),
        var_c,
        z_target_da,
        input_core_dims=[[dim_z], []],
        output_core_dims=[[]],
        dask="parallelized",
        output_dtypes=[np.result_type(variable.dtype, np.float64) if np.issubdtype(variable.dtype, np.floating) else float],
    )


def _select_z_by_index_block(var_z: np.ndarray, idx: np.ndarray, z_len: int) -> np.ndarray:
    """NumPy block kernel selecting ``var_z`` along trailing ``dim_z`` by integer index."""
    safe_idx = np.clip(np.asarray(idx, dtype=np.int64), 0, z_len - 1)
    if var_z.ndim == 1:
        # 1D vertical coordinate array indexed by arbitrary batch shape (scalar, (time,), (time,y,x))
        return var_z[safe_idx]
    b_idx = np.broadcast_to(safe_idx, var_z.shape[:-1])[..., np.newaxis]
    return np.take_along_axis(var_z, b_idx, axis=-1)[..., 0]


def _select_z_by_index(dim_z: str, variable: xr.DataArray, z_index: xr.DataArray) -> xr.DataArray:
    """
    Lazily index ``variable`` along ``dim_z`` using an integer index DataArray.
    Avoids xarray's chunked-indexer ValueError/IndexError while keeping non-z Dask chunks parallel.
    """
    var_c = util.ensure_core_dim_unchunked(variable, [dim_z]) if util.is_dask(variable) else variable
    idx_da = z_index if isinstance(z_index, xr.DataArray) else xr.DataArray(int(z_index))
    z_len = variable.sizes[dim_z]
    return xr.apply_ufunc(
        lambda v, idx: _select_z_by_index_block(v, idx, z_len),
        var_c,
        idx_da,
        input_core_dims=[[dim_z], []],
        output_core_dims=[[]],
        dask="parallelized",
        output_dtypes=[variable.dtype if np.issubdtype(variable.dtype, np.floating) else float],
    )


def interp_z2D(
        dim_z: str, 
        variable: xr.DataArray, 
        z_interp: xr.DataArray
    ):
    """
    Linearly interpolate a 3D/4D variable (..., z, y, x) at given altitudes 
    for each (y, x) [and time] point lazily via Dask.
    """
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(variable, "variable", required_dims=[dim_z])
    util.check_dataarray(z_interp, "z_interp")
    try:
        z = variable[dim_z]
        z_vals = np.asarray(z.values, dtype=np.float64)
        z_min = float(min(z_vals[0], z_vals[-1]))
        z_max = float(max(z_vals[0], z_vals[-1]))
        is_ascending = bool(z_vals[-1] >= z_vals[0])

        # Only dim_z needs to reside in a single chunk; (time, y, x) chunks remain parallel
        var_c = util.ensure_core_dim_unchunked(variable, [dim_z])
        return xr.apply_ufunc(
            lambda v, zt: _interp_z_block(v, zt, z_vals, z_min, z_max, is_ascending),
            var_c,
            z_interp,
            input_core_dims=[[dim_z], []],
            output_core_dims=[[]],
            dask="parallelized",
            output_dtypes=[np.float64],
        )
    except Exception:
        print(f"interp_z2D failed\n{traceback.format_exc()}")
        return


def differentiate_yx_linear(
        variable: np.ndarray,
        y: np.ndarray, 
        x: np.ndarray
    ):
    """
    Compute spatial derivatives d(variable)/dx and d(variable)/dy 
    using central finite differences and forward/backward differences
    in a 2D linear domain.
     - Central differences for interior point
     - Forward/backward difference for boundary points.
    
    Parameters
    ----------
    variable : np.ndarray, shape(y, x)
        2D array of the variable to differentiate.
    
    y : np.ndarray, shape(y,)
        1D array of y-coordinate values.
    
    x : np.ndarray, shape(x,)
        1D array of x-coordinate values.
    
    Returns
    -------
    dvar_dy : np.ndarray, shape(y, x)
        Partial derivative of the variable with respect to y.
   
    dvar_dx : np.ndarray, shape(y, x)
        Partial derivative of the variable with respect to x.
    """
    util.check_ndarray(variable, "variable", ndim=2)
    util.check_ndarray(y, "y", ndim=1)
    util.check_ndarray(x, "x", ndim=1)
    # Check dimensions
    assert variable.shape == (len(y), len(x)), "The shape of 'variable' must match the lengths of 'y' and 'x'."
    dvar_dy = np.empty_like(variable, dtype=float)
    dvar_dx = np.empty_like(variable, dtype=float)
    dy = y[1] - y[0]  # Assumes uniform spacing
    dx = x[1] - x[0]
    
    # Central differences for interior points
    dvar_dy[1:-1, :] = (variable[2:, :] - variable[:-2, :]) / (2 * dy)
    dvar_dx[:, 1:-1] = (variable[:, 2:] - variable[:, :-2]) / (2 * dx)
    
    # Forward difference at the lower boundary (y = 0)
    dvar_dy[0, :] = (variable[1, :] - variable[0, :]) / dy
    
    # Backward difference at the upper boundary (y = -1)
    dvar_dy[-1, :] = (variable[-1, :] - variable[-2, :]) / dy
    
    # Forward difference at the left boundary (x = 0)
    dvar_dx[:, 0] = (variable[:, 1] - variable[:, 0]) / dx
    
    # Backward difference at the right boundary (x = -1)
    dvar_dx[:, -1] = (variable[:, -1] - variable[:, -2]) / dx
    
    return dvar_dy, dvar_dx


def differentiate_yx_periodic_linear(
        variable: np.ndarray,
        y: np.ndarray, 
        x: np.ndarray
    ):
    """
    Compute spatial derivatives d(variable)/dx and d(variable)/dy using central finite differences
    in a 2D periodic linear domain.
     - Central differences
     - Assumes periodic boundary conditions in both x and y directions.
    
    Parameters
    ----------
    variable : np.ndarray, shape(y, x)
        2D array of the variable to differentiate.
    
    y : np.ndarray, shape(y,)
        1D array of y-coordinate values.
    
    x : np.ndarray, shape(x,)
        1D array of x-coordinate values.
    
    Returns
    -------
    dvar_dy : np.ndarray, shape(y, x)
        Partial derivative of the variable with respect to y.
    
    dvar_dx : np.ndarray, shape(y, x)
        Partial derivative of the variable with respect to x.
    """
    util.check_ndarray(variable, "variable", ndim=2)
    util.check_ndarray(y, "y", ndim=1)
    util.check_ndarray(x, "x", ndim=1)
    # Check dimensions
    assert variable.shape == (len(y), len(x)), "The shape of 'variable' must match the lengths of 'y' and 'x'."
    dvar_dy = np.empty_like(variable, dtype=float)
    dvar_dx = np.empty_like(variable, dtype=float)
    dy = y[1] - y[0]
    dx = x[1] - x[0]
    
    # Central finite differences (indexes = [y,x])
    dvar_dy[1:-1, :] = (variable[2:, :] - variable[:-2, :]) / (2 * dy)
    dvar_dx[:, 1:-1] = (variable[:, 2:] - variable[:, :-2]) / (2 * dx)
    
    # Boundaries: Upper (y=0) & Lower (y=-1) - Périodicité
    dvar_dy[0, :] = (variable[1, :] - variable[-1, :]) / (2 * dy)
    dvar_dy[-1, :] = (variable[0, :] - variable[-2, :]) / (2 * dy)
    
    # Boundaries: Left (x=0) & Right (x=-1) - Périodicité
    dvar_dx[:, 0] = (variable[:, 1] - variable[:, -1]) / (2 * dx)
    dvar_dx[:, -1] = (variable[:, 0] - variable[:, -2]) / (2 * dx)
    
    return dvar_dy, dvar_dx


def get_UV_at_hmix(
        dim_z: str,
        hmix: xr.DataArray, 
        U: xr.DataArray, 
        V: xr.DataArray, 
        interpolate: bool = True, 
        verbose: bool = True
    ):
    """
    Return the horizontal wind components (U, V) at the mixed-layer height (hmix).
    Optionally interpolates the wind fields to the hmix altitude and can force recomputation
    of intermediate variables if needed.
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.

    hmix : xr.DataArray
        Mixed layed height [m].

    U : xr.DataArray
        X wind component [m/s].
    
    V : xr.DataArray
        V wind component [m/s].
    
    interpolate : bool, optional
        If True, interpolates U and V fields at the hmix altitude. Default is True.
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    U_at_hmix : xr.DataArray
        X-wind component at hmix.
    
    V_at_hmix : xr.DataArray
        Y-wind component at hmix.
    """
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(hmix, "hmix")
    util.check_dataarray(U, "U", required_dims=[dim_z])
    util.check_dataarray(V, "V", required_dims=[dim_z])
    try:
        show_timer = util.should_log_time(verbose, hmix, U, V)
        if show_timer:
                start_time = timeit.time()
                print(f"U_at_hmix, V_at_hmix (interpolate {interpolate})...", end="\r")

        z = U[dim_z]
        
        if interpolate:
            U_at_hmix = interp_z2D(dim_z = dim_z, 
                                    variable = U, 
                                    z_interp = hmix)
            V_at_hmix = interp_z2D(dim_z = dim_z,
                                    variable = V, 
                                    z_interp = hmix)
        else:
            # Lazily select vertical level >= hmix via core-dim ufunc (avoids Dask vindex errors)
            U_at_hmix = _select_z_level(dim_z=dim_z, variable=U, z_target=hmix)
            V_at_hmix = _select_z_level(dim_z=dim_z, variable=V, z_target=hmix)
            
        if show_timer:
            end_time = timeit.time()
            print(f"U_at_hmix, V_at_hmix (interpolate {interpolate})... Done "+
                f"\t({end_time - start_time:.2f}s)")
        
        U_at_hmix.attrs = {"long_name" : f"x wind component at mixed layer height (interpolate {interpolate})", "units" : "m/s"}
        V_at_hmix.attrs = {"long_name" : f"y wind component at mixed layer height (interpolate {interpolate})", "units" : "m/s"}
        U_at_hmix = U_at_hmix.rename("U_at_hmix")
        V_at_hmix = V_at_hmix.rename("V_at_hmix")
            
        return U_at_hmix, V_at_hmix
    except Exception:
        print(f"UV_at_hmix failed\n{traceback.format_exc()}")
        return None, None


def get_UV_mix(
        dim_z: str,
        U: xr.DataArray, 
        V: xr.DataArray, 
        rho: xr.DataArray, 
        hmix: xr.DataArray, 
        interpolate: bool = True, 
        zgrid_position: str = "midpoint",
        verbose: bool = True
    ):
    """
    Return the mass-weighted average horizontal wind (U, V) between z0 and hmix.
    Used to compute horizontal advection terms.
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.
    
    U : xr.DataArray, shape (x,y,z)
        X wind component [m/s].

    V : xr.DataArray, shape (x,y,z)
        Y wind component [m/s].
    
    rho : xr.DataArray, shape (x,y,z)
        Density [kg/m3].
    
    hmix : xr.DataArray, shape (x,y)
        Mixed layed height [m].
    
    interpolate : bool, default True
        If True, interpolates U and V before averaging. Default is True.
    
    zgrid_position : str, default "midpoint"
        "midpoint" if z represents cell centers; "edge" if z represents cell interfaces.

    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    Umix : xr.DataArray, shape (x,y)
        Mass-weighted average X-wind component between z0 and hmix.
    
    Vmix : xr.DataArray, shape (x,y)
        Mass-weighted average Y-wind component between z0 and hmix.
    """
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(U, "U", required_dims=[dim_z])
    util.check_dataarray(V, "V", required_dims=[dim_z])
    util.check_dataarray(rho, "rho", required_dims=[dim_z])
    util.check_dataarray(hmix, "hmix")
    util.check_option(zgrid_position, ["midpoint", "edge"], "zgrid_position")
    try:
        show_timer = util.should_log_time(verbose, U, V, rho, hmix)
        if show_timer:
            start_time = timeit.time()
            print(f"Umix, Vmix (interpolate {interpolate})...", end="\r")
        
        z = U[dim_z]
        dz = util.dz(z, zgrid_position=zgrid_position)

        # Build vertical mask (..., z, y, x) without eagerly broadcasting 1D dz
        mask = z <= hmix

        # Keep 1D dz so xarray/Dask broadcasts lazily along dim_z
        U_masked = U.where(mask)
        V_masked = V.where(mask)
        rho_masked = rho.where(mask)
        
        # Mass-weighted vertical integrals
        U_int = (U_masked * rho_masked * dz).sum(dim=dim_z)
        V_int = (V_masked * rho_masked * dz).sum(dim=dim_z)
        rho_int = (rho_masked * dz).sum(dim=dim_z)
        
        if interpolate:
            U_at_hmix = interp_z2D(
                dim_z = dim_z,
                variable = U,
                z_interp = hmix
            )
            V_at_hmix = interp_z2D(
                dim_z = dim_z,
                variable = V,
                z_interp = hmix
            )
            rho_at_hmix = interp_z2D(
                dim_z = dim_z,
                variable = rho,
                z_interp = hmix
            )
            has_above = (z > hmix).any(dim=dim_z)
            z_index = (z > hmix).argmax(dim=dim_z)
            z_at_hmix = _index_z(z, dim_z, (z_index - 1).clip(min=0))
            dz_at_hmix = xr.where(has_above & (z_index > 0), hmix - z_at_hmix, 0.0).clip(min=0.0)
            
            U_interp = U_at_hmix * rho_at_hmix * dz_at_hmix
            V_interp = V_at_hmix * rho_at_hmix * dz_at_hmix
            rho_interp = rho_at_hmix * dz_at_hmix

            U_int = U_int + U_interp
            V_int = V_int + V_interp
            rho_int = rho_int + rho_interp

        # Mixed-layer mass weighted average wind
        Umix = U_int / rho_int
        Vmix = V_int / rho_int
        
        Umix.attrs = {
            "long_name" : f"x wind component mixed layer mass-weighted average (interpolate {interpolate})", 
            "units" : "m/s",
        }
        Vmix.attrs = {
            "long_name" : f"y wind component mixed layer mass-weighted average (interpolate {interpolate})", 
            "units" : "m/s",
        }
        
        Umix = Umix.rename("Umix")
        Vmix = Vmix.rename("Vmix")
            
        if show_timer:
            end_time = timeit.time()
            print(f"Umix, Vmix (interpolate {interpolate})... Done "+
                f"\t({end_time - start_time:.2f}s)")
            
        return Umix, Vmix
    except Exception:
        print(f"UV_mix failed\n{traceback.format_exc()}")
        return None, None


def get_theta_v_mix(
        dim_z: str,
        hmix: xr.DataArray, 
        theta_v_tilde: xr.DataArray, 
        interpolate: bool = True,
        verbose: bool = True
    ):
    """
    Return the mass-weighted average of the virtual potential temperature (θv) in the mixed layer.
    Integrated from the surface (first z value) to hmix, used to compute horizontal advection of θv_mix.
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.

    hmix : xr.DataArray, shape (t,x,y)
        Mixed layer height in meters.
    
    theta_v_tilde : xr.DataArray, shape (t,x,y)
        Virtual potential temperature mass-weighted average [K].
    
    interpolate : bool, optional
        If True, interpolates the value at hmix before averaging. 
        Default is True.
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    theta_v_mix : xr.DataArray
        Mass-weighted average virtual potential temperature in the mixed layer.
    """
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(hmix, "hmix")
    util.check_dataarray(theta_v_tilde, "theta_v_tilde", required_dims=[dim_z])
    try:
        show_timer = util.should_log_time(verbose, hmix, theta_v_tilde)
        if show_timer:
            start_time = timeit.time()
            print(f"theta_v_mix (interpolate {interpolate})...", end="\r")

        z = theta_v_tilde[dim_z]
        
        if interpolate:
            theta_v_mix = interp_z2D(dim_z = dim_z, 
                                      variable = theta_v_tilde, 
                                      z_interp = hmix)
        else:
            # Lazily select vertical level >= hmix via core-dim ufunc
            theta_v_mix = _select_z_level(dim_z=dim_z, variable=theta_v_tilde, z_target=hmix)
        
        theta_v_mix.attrs = {"long_name" : ("Virtual potential temperature mass"+
                                            "weighted average in the mixed layer"+
                                            f"(interpolate {interpolate})"),
                                            "units" : "K"}
        theta_v_mix = theta_v_mix.rename("theta_v_mix")
            
        if show_timer:
            end_time = timeit.time()
            print(f"theta_v_mix (interpolate {interpolate})... Done "+
                f"\t({end_time - start_time:.2f}s)")
                
        return theta_v_mix
    except Exception:
        print(f"theta_v_mix failed\n{traceback.format_exc()}")
        return


def get_hadv_flux_yx_periodic(
        theta: np.ndarray,
        U: np.ndarray,
        V: np.ndarray,
        y: np.ndarray,
        x: np.ndarray,
    ):
    """
    Compute horizontal advection as a flux-difference (import-left minus import-right)
    scheme, using the wind at neighboring points rather than at the center point.

    For each axis, e.g. x with points ... 2, 3, 4 ... (3 = center):

        adv_x[3] = -( U[2]*(T[2]-T[3])/dx - U[4]*(T[4]-T[3])/dx )

    i.e. "what U2 imports into 3 from the left" minus "what U4 imports into 3 from the right".
    Periodic boundary conditions in both directions (implemented via np.roll).

    Parameters
    ----------
    theta : np.ndarray, shape (y, x)
        Variable being advected (e.g. theta_v_mix).
    U : np.ndarray, shape (y, x)
        Wind component in x.
    V : np.ndarray, shape (y, x)
        Wind component in y.
    y, x : np.ndarray, shape (y,), (x,)
        Coordinate vectors (assumed regularly spaced).

    Returns
    -------
    adv_x, adv_y : np.ndarray, shape (y, x)
        Advection contribution from each direction (already includes the leading minus sign,
        so hadv = adv_x + adv_y).
    """
    util.check_ndarray(theta, "theta", ndim=2)
    util.check_ndarray(U, "U", ndim=2)
    util.check_ndarray(V, "V", ndim=2)
    util.check_ndarray(y, "y", ndim=1)
    util.check_ndarray(x, "x", ndim=1)
    dy = y[1] - y[0]
    dx = x[1] - x[0]

    # --- x-direction (axis=1) ---
    T_left_x  = np.roll(theta, shift=1,  axis=1)   # point i-1
    T_right_x = np.roll(theta, shift=-1, axis=1)   # point i+1
    U_left    = np.roll(U,     shift=1,  axis=1)
    U_right   = np.roll(U,     shift=-1, axis=1)

    # imported_left_x  = U_left  * (T_left_x  - theta) / dx
    # imported_right_x = U_right * (T_right_x - theta) / dx
    # adv_x = -(imported_left_x - imported_right_x)

    adv_x = ((U_left * T_left_x) - (U_right * T_right_x) - (theta * (U_left - U_right))) / dx

    # --- y-direction (axis=0) ---
    T_left_y  = np.roll(theta, shift=1,  axis=0)   # point j-1
    T_right_y = np.roll(theta, shift=-1, axis=0)   # point j+1
    V_left    = np.roll(V,     shift=1,  axis=0)
    V_right   = np.roll(V,     shift=-1, axis=0)

    # imported_left_y  = V_left  * (T_left_y  - theta) / dy
    # imported_right_y = V_right * (T_right_y - theta) / dy
    # adv_y = - (imported_left_y - imported_right_y)

    adv_y = ((V_left * T_left_y) - (V_right * T_right_y) - (theta * (V_left - V_right))) / dy

    return adv_x, adv_y


def get_hadv_thetavmix(
        dim_x: str, 
        dim_y: str,
        Umix: xr.DataArray, 
        Vmix: xr.DataArray, 
        theta_v_mix: xr.DataArray, 
        periodic: bool, 
        grid_staggered: bool = True,
        test: bool = False, 
        verbose: bool = True
    ):
    """
    Compute the horizontal advection of virtual potential temperature (θv).
    This term is used to identify gust fronts.
    
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    Umix : xr.DataArray
        Mass-weighted average X-wind component between z0 and hmix.
    
    Vmix : xr.DataArray
        Mass-weighted average Y-wind component between z0 and hmix.
    
    theta_v_mix : xr.DataArray
        Virtual potential temperature mass-weighted average over hmix [K].

    periodic : bool
        Set to True if periodic domain.

    grid_staggered : bool, default True
        Set to True if winds are staggered on cell interfaces (C-grid).
    
    test : bool, optional
        If True, returns additional variables for testing/debugging. Default is False.
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    hadv_thetavmix : xr.DataArray
        Horizontal advection of θv_mix, in K/s.
    """
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"))
    util.check_dataarray(Umix, "Umix", required_dims=[dim_y, dim_x])
    util.check_dataarray(Vmix, "Vmix", required_dims=[dim_y, dim_x])
    util.check_dataarray(theta_v_mix, "theta_v_mix", required_dims=[dim_y, dim_x])
    try:
        show_timer = util.should_log_time(verbose, Umix, Vmix, theta_v_mix)
        if show_timer:
            start_time = timeit.time()
            print(f"Horizontal advection of theta_v_mix...", end="\r")

        x = theta_v_mix[dim_x]
        y = theta_v_mix[dim_y]
        
        if grid_staggered:
            if periodic:
                U_center = 0.5 * (Umix + Umix.roll({dim_x: -1}, roll_coords=False))
                V_center = 0.5 * (Vmix + Vmix.roll({dim_y: -1}, roll_coords=False))
            else:
                U_center = 0.5 * (Umix + Umix.shift({dim_x: -1}).fillna(Umix.isel({dim_x: -1})))
                V_center = 0.5 * (Vmix + Vmix.shift({dim_y: -1}).fillna(Vmix.isel({dim_y: -1})))
        else:
            U_center = Umix
            V_center = Vmix

        if periodic:
            dx = float((x[1] - x[0]).values)
            dy = float((y[1] - y[0]).values)
            # Periodic central finite differences via roll preserve spatial (y, x) Dask
            # chunks across tiles instead of forcing the entire plane into 1 chunk
            dtheta_dx = (
                theta_v_mix.roll({dim_x: -1}, roll_coords=False)
                - theta_v_mix.roll({dim_x: 1}, roll_coords=False)
            ) / (2.0 * dx)
            dtheta_dy = (
                theta_v_mix.roll({dim_y: -1}, roll_coords=False)
                - theta_v_mix.roll({dim_y: 1}, roll_coords=False)
            ) / (2.0 * dy)
            hadv_thetavmix = U_center * dtheta_dx + V_center * dtheta_dy
        else:
            dtheta_dx = util.safe_differentiate(theta_v_mix, dim_x)
            dtheta_dy = util.safe_differentiate(theta_v_mix, dim_y)
            hadv_thetavmix = U_center * dtheta_dx + V_center * dtheta_dy
        
        hadv_thetavmix.attrs = {
            "long_name": "Horizontal advection of theta_v_mix",
            "units": "K/s",
        }
        hadv_thetavmix = hadv_thetavmix.rename("hadv_thetavmix")
        
        if show_timer:
            end_time = timeit.time()
            print(f"Horizontal advection of theta_v_mix... Done "
                  f"\t({end_time - start_time:.2f}s)")
        
        if test:
            return dtheta_dx, dtheta_dy, hadv_thetavmix
        else:
            return hadv_thetavmix
    except Exception:
        print(f"hadv_thetavmix failed\n{traceback.format_exc()}")
        return (None, None, None) if test else None


def get_divUV_mix(
    dim_x: str,
    dim_y: str,
    dim_z: str,
    U: xr.DataArray,
    V: xr.DataArray,
    rho: xr.DataArray,
    hmix: xr.DataArray,
    interpolate: bool = True,
    periodic: bool = True,
    grid_staggered: bool = True,
    zgrid_position: str = "midpoint",
    verbose: bool = True,
    ):
    """
    Compute the mass-weighted
    average horizontal wind divergence in hmix.
    U and V must share same grid and aligment.
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.

    dim_y : str
        Name of the y dimension.

    dim_z : str
        Name of the z dimension.

    U : xr.DataArray, shape (x,y,z)
        X wind component [m/s].
    
    V : xr.DataArray, shape (x,y,z)
        Y wind component [m/s].
    
    rho : xr.DataArray, shape (x,y,z)
        Density [kg/m3].

    hmix : xr.DataArray, shape (x,y)
        Mixed layer height in meters.
    
    interpolate : bool, default True
        If True, interpolates the value at hmix before averaging.
        Default is True.

    periodic : bool, default True
        Set to True if periodic horizontal domain.

    grid_staggered : bool, default True
        Set to True if winds are staggered on cell interfaces (C-grid).

    zgrid_position : str, default "midpoint"
        Vertical grid position ('midpoint' or 'edge').
    
    verbose : bool, default True
        If True print details.

    Returns
    -------
    divUV : xr.DataArray, shape (x,y,z)
        Horizontal wind divergence.

    divUV_mix : xr.DataArray, shape (x,y)
        Mass-weighted average horizontal wind divergence in hmix.
    """
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"))
    util.check_dataarray(U, "U", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(V, "V", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(rho, "rho", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(hmix, "hmix", required_dims=[dim_y, dim_x])
    util.check_type(periodic, bool, "periodic")
    util.check_option(zgrid_position, ["midpoint", "edge"], "zgrid_position")
    try:
        show_timer = util.should_log_time(verbose, U, V, rho, hmix)
        if show_timer:
            start_time = timeit.time()
            print(f"divUV_mix (interpolate {interpolate})...", end="\r")
        
        z = U[dim_z]
        dz = util.dz(z, zgrid_position=zgrid_position)

        if grid_staggered:
            dx = float(np.abs(U[dim_x][1] - U[dim_x][0]))
            dy = float(np.abs(V[dim_y][1] - V[dim_y][0]))
            if periodic:
                dudx = (U.roll({dim_x: -1}, roll_coords=False) - U) / dx
                dvdy = (V.roll({dim_y: -1}, roll_coords=False) - V) / dy
            else:
                # Left-face C-grid: U[i] sits at i - 1/2, so cell-center flux diff is (U[i+1] - U[i]) / dx
                dudx_fwd = (U.shift({dim_x: -1}) - U) / dx
                dvdy_fwd = (V.shift({dim_y: -1}) - V) / dy
                is_last_x = xr.DataArray(np.arange(U.sizes[dim_x]) == U.sizes[dim_x] - 1, dims=[dim_x], coords={dim_x: U[dim_x]})
                is_last_y = xr.DataArray(np.arange(V.sizes[dim_y]) == V.sizes[dim_y] - 1, dims=[dim_y], coords={dim_y: V[dim_y]})
                dudx = dudx_fwd.where(~is_last_x, dudx_fwd.shift({dim_x: 1}))
                dvdy = dvdy_fwd.where(~is_last_y, dvdy_fwd.shift({dim_y: 1}))
            divUV = dudx + dvdy
        else:
            divUV = (util.safe_differentiate(U, dim_x) + util.safe_differentiate(V, dim_y))

        # Build vertical mask (..., z, y, x) and multiply 1D dz lazily along dim_z
        mask = z <= hmix

        divUV_masked = divUV.where(mask)
        rho_masked = rho.where(mask)
        
        # Mass-weighted vertical integrals (no pre-broadcast 4D dz copy)
        divUV_int = (divUV_masked * rho_masked * dz).sum(dim=dim_z)
        rho_int = (rho_masked * dz).sum(dim=dim_z)
        
        if interpolate:
            divUV_at_hmix = interp_z2D(
                dim_z = dim_z,
                variable = divUV,
                z_interp = hmix
            )
            rho_at_hmix = interp_z2D(
                dim_z = dim_z,
                variable = rho,
                z_interp = hmix
            )
            # dz between z(closest below hmix) and hmix
            has_above = (z > hmix).any(dim=dim_z)
            z_index = (z > hmix).argmax(dim=dim_z)
            z_at_hmix = _index_z(z, dim_z, (z_index - 1).clip(min=0))
            dz_at_hmix = xr.where(has_above & (z_index > 0), hmix - z_at_hmix, 0.0).clip(min=0.0)
            
            # mass weighted average between z(closest below hmix) and hmix
            divUV_interp = divUV_at_hmix * rho_at_hmix * dz_at_hmix
            rho_interp = rho_at_hmix * dz_at_hmix
            
            # Add the value to total mass-weighted average
            divUV_int = divUV_int + divUV_interp
            rho_int = rho_int + rho_interp

        # Mixed-layer mass weighted average horizontal wind divergence
        divUV_mix = divUV_int / rho_int

        divUV = divUV.rename("divUV").assign_attrs({"long_name": "Horizontal wind divergence", "units": "/s"})
        divUV_mix = divUV_mix.rename("divUV_mix").assign_attrs({
            "long_name": f"Horizontal wind divergence mixed-layer mass weighted average (interpolate {interpolate})",
            "units": "/s",
        })
        
        if show_timer:
            end_time = timeit.time()
            print(f"divUV_mix (interpolate {interpolate})... Done "+
                f"\t({end_time - start_time:.2f}s)")

        return divUV, divUV_mix
    except Exception:
        print(f"divUV_mix failed\n{traceback.format_exc()}")
        return None, None


def get_GUST(
        dim_x: str,
        dim_y: str,
        hadv_thetavmix: xr.DataArray,
        hadv_thetavmix_threshold: float,
        merge: bool = True,
        periodic: bool = False,
        xgrid_position: str = "edge",
        ygrid_position: str = "edge",
        verbose: bool = True,
        plot: bool = False,
    ):
    """
    Detect gust fronts in a 2D (y, x) or N-D (..., y, x) field based on
    Rochetin et al. (2021) using a threshold on horizontal advection of
    mixed-layer virtual potential temperature:
    ``hadv_thetavmix > hadv_thetavmix_threshold``.

    Supports eager NumPy-backed and lazy Dask-backed ``xr.DataArray`` inputs.

    Parameters
    ----------
    dim_x : str
        Name of the x dimension.

    dim_y : str
        Name of the y dimension.

    hadv_thetavmix : xr.DataArray, shape (..., y, x)
        Horizontal advection of theta_v_mix [K/s].

    hadv_thetavmix_threshold : float
        Advection threshold for gust front detection [K/s].

    merge : bool, default True
        If True, merge 8-connected and diagonally adjacent gust objects.

    periodic : bool, default False
        Set to True if horizontal domain is periodic.

    xgrid_position : str, default "edge"
        Grid position for x ('edge' or 'midpoint').

    ygrid_position : str, default "edge"
        Grid position for y ('edge' or 'midpoint').

    verbose : bool, default True
        If True print timing details.

    plot : bool, default False
        If True and ``hadv_thetavmix`` is a 2D eager DataArray, plot gust diagnostics.

    Returns
    -------
    GUST : xr.DataArray, shape (..., y, x)
        Labeled gust front mask.

    nGUST : xr.DataArray
        Number of gust fronts detected.

    dGUST : xr.DataArray
        Spatial density of gust fronts [/m2].

    sGUSTtot : xr.DataArray
        Total gust front area [m2].

    sGUSTavg : xr.DataArray
        Mean area per gust front [m2].

    sGUSTstd : xr.DataArray
        Standard deviation of area per gust front [m2].
    """
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"))
    util.check_dataarray(hadv_thetavmix, "hadv_thetavmix", required_dims=[dim_y, dim_x])
    util.check_type(hadv_thetavmix_threshold, (int, float), "hadv_thetavmix_threshold")
    util.check_type(merge, bool, "merge")
    util.check_type(periodic, bool, "periodic")
    util.check_option(xgrid_position, ["edge", "midpoint"], "xgrid_position")
    util.check_option(ygrid_position, ["edge", "midpoint"], "ygrid_position")
    util.check_type(verbose, bool, "verbose")
    util.check_type(plot, bool, "plot")
    try:
        show_timer = util.should_log_time(verbose, hadv_thetavmix)
        if show_timer:
            start_time = timeit.time()
            print("GUST...", end="\r")

        x_vals = hadv_thetavmix[dim_x].values
        y_vals = hadv_thetavmix[dim_y].values
        cell_area, domain_area = _domain_area_and_cells(
            x_vals, y_vals, xgrid_position, ygrid_position
        )

        GUST_mask = hadv_thetavmix > hadv_thetavmix_threshold
        if plot and hadv_thetavmix.ndim == 2 and not util.is_dask(hadv_thetavmix):
            fig, ax = plt.subplots(1, 2, figsize=(25, 10))
            ax1, ax2 = ax
            sc1 = ax1.pcolormesh(hadv_thetavmix, cmap="RdBu_r", vmin=-2e-3, vmax=2e-3)
            ax1.pcolormesh(
                np.ma.masked_where(GUST_mask, np.ones_like(GUST_mask)),
                cmap="gray",
                vmin=0,
                vmax=1,
                alpha=0.5,
            )
            fig.colorbar(sc1, ax=ax1, label="K/s")
            ax1.set_title(f"advection thtv_mix & > {hadv_thetavmix_threshold}")
            ax2.pcolormesh(GUST_mask > 0)
            ax2.set_title("GUST")
            fig.tight_layout()
            plt.show()

        # Keep (y, x) unchunked so connected-component labeling runs lazily per slice
        mask_ready = util.ensure_core_dim_unchunked(GUST_mask, [dim_y, dim_x])
        GUST, nGUST, dGUST, sGUSTtot, sGUSTavg, sGUSTstd = xr.apply_ufunc(
            lambda m: _label_and_stats_2d(
                m, cell_area, domain_area, merge=merge, periodic=periodic
            ),
            mask_ready,
            input_core_dims=[[dim_y, dim_x]],
            output_core_dims=[[dim_y, dim_x], [], [], [], [], []],
            dask="parallelized",
            vectorize=True,
            output_dtypes=[np.int32, int, float, float, float, float],
        )

        GUST = GUST.rename("GUST").assign_attrs({
            "long_name": "Gusts labeled mask",
            "units": "",
            "hadv_threshold": f"{hadv_thetavmix_threshold} K/s",
        })
        nGUST = nGUST.rename("nGUST").assign_attrs({
            "long_name": "Gusts number",
            "units": "",
            "hadv_threshold": f"{hadv_thetavmix_threshold} K/s",
        })
        dGUST = dGUST.rename("dGUST").assign_attrs({
            "long_name": "Gusts spatial density",
            "units": "/m2",
            "hadv_threshold": f"{hadv_thetavmix_threshold} K/s",
        })
        sGUSTtot = sGUSTtot.rename("sGUSTtot").assign_attrs({
            "long_name": "Total GUST area",
            "units": "m2",
        })
        sGUSTavg = sGUSTavg.rename("sGUSTavg").assign_attrs({
            "long_name": "Mean area per GUST",
            "units": "m2",
        })
        sGUSTstd = sGUSTstd.rename("sGUSTstd").assign_attrs({
            "long_name": "Standard deviation of area per GUST",
            "units": "m2",
        })

        if show_timer:
            end_time = timeit.time()
            print(f"GUST... Done \t({end_time - start_time:.2f}s)")

        return GUST, nGUST, dGUST, sGUSTtot, sGUSTavg, sGUSTstd
    except Exception:
        print(f"GUST failed\n{traceback.format_exc()}")
        return None, None, None, None, None, None


def get_ENV(
        dim_x: str,
        dim_y: str,
        GUST: xr.DataArray,
        theta_v_mix: xr.DataArray, 
        gust_percentile: float = 0.25,
        verbose: bool = True
    ):
    """
    Detect environment through the mass-weighted average of virtual 
    potential temperature in the mixed layer within gust regions.
    
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    theta_v_mix : xr.DataArray, 2D
        Mass-weighted average virtual potential temperature in the mixed layer.
    
    GUST : xr.DataArray, 2D
        Gust region mask (labeled or not).
    
    gust_percentile : float, default = 0.25
        Gust theta_v_mix distribution percentile 
        under which we identify cold pools.
    
    verbose : bool, default True
        If True print details.

    Returns
    -------
    ENV : xr.DataArray, 2D
        Environment mask, identifying the region within the thresholds.
    """
    util.check_dim_names([dim_x, dim_y], ["dim_x", "dim_y"])
    util.check_dataarray(theta_v_mix, "theta_v_mix")
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST")
    util.check_range(gust_percentile, "gust_percentile", 0.0, 1.0)
    util.check_type(verbose, bool, "verbose")

    try:
        show_timer = util.should_log_time(verbose, GUST, theta_v_mix)
        if show_timer:
            start_time = timeit.time()
            print("ENV...", end="\r")

        if isinstance(GUST, (int, float)) and GUST == 0:
            if verbose:
                print("GUST mask is empty, no object to compute (ENV), returns empty mask")
            ENV_mask = xr.zeros_like(theta_v_mix, dtype=bool)
        else:
            GUST_mask = GUST > 0
            theta_v_mix_gust = util.ensure_core_dim_unchunked(theta_v_mix.where(GUST_mask), [dim_y, dim_x])
            theta_v_mix_gust_max = theta_v_mix_gust.max(dim=[dim_y, dim_x], keep_attrs=True)
            theta_v_mix_gust_ref = theta_v_mix_gust.quantile(gust_percentile, dim=[dim_y, dim_x], keep_attrs=True)
            ENV_mask = (theta_v_mix > theta_v_mix_gust_ref) & (theta_v_mix < theta_v_mix_gust_max)

        ENV = ENV_mask.rename("ENV").assign_attrs({"long_name": "Environment mask", "units": ""})
        
        if show_timer:
            end_time = timeit.time()
            print("ENV... Done "+
                f"\t({end_time - start_time:.2f}s)")
            
        return ENV
    except Exception:
        print(f"ENV failed\n{traceback.format_exc()}")
        return None


def get_COLD_byhmix(
        dim_x: str,
        dim_y: str,
        hmix: xr.DataArray,
        hmix_threshold: float = 400,
        periodic: bool = False,
        verbose: bool = True,
    ):
    """
    Detect cold pools using a threshold on the mixed-layer height
    (``hmix < hmix_threshold``) across 2D or N-D fields (eager or Dask).

    Parameters
    ----------
    dim_x : str
        Name of the x dimension.

    dim_y : str
        Name of the y dimension.

    hmix : xr.DataArray, shape (..., y, x)
        Mixed-layer height [m].

    hmix_threshold : float, default 400
        Threshold on hmix to detect cold pools [m].

    periodic : bool, default False
        Set to True if horizontal domain is periodic.

    verbose : bool, default True
        If True print timing details.

    Returns
    -------
    COLD_byhmix : xr.DataArray, shape (..., y, x)
        Labeled cold pool mask detected by the hmix threshold.
    """
    util.check_dim_names([dim_x, dim_y], ["dim_x", "dim_y"])
    util.check_dataarray(hmix, "hmix", required_dims=[dim_y, dim_x])
    util.check_type(hmix_threshold, (int, float), "hmix_threshold")
    util.check_type(periodic, bool, "periodic")
    util.check_type(verbose, bool, "verbose")

    try:
        show_timer = util.should_log_time(verbose, hmix)
        if show_timer:
            start_time = timeit.time()
            print("COLD_byhmix...", end="\r")

        mask_ready = util.ensure_core_dim_unchunked(hmix < hmix_threshold, [dim_y, dim_x])
        COLD_byhmix = xr.apply_ufunc(
            lambda m: _cold_byhmix_2d(m, periodic=periodic),
            mask_ready,
            input_core_dims=[[dim_y, dim_x]],
            output_core_dims=[[dim_y, dim_x]],
            dask="parallelized",
            vectorize=True,
            output_dtypes=[np.int32],
        )
        COLD_byhmix = COLD_byhmix.rename("COLD_byhmix").assign_attrs({
            "long_name": "Cold pools labeled mask (by hmix threshold)",
            "units": "",
            "hmix_threshold": f"{hmix_threshold} m",
        })

        if show_timer:
            end_time = timeit.time()
            print(f"COLD_byhmix... Done \t({end_time - start_time:.2f}s)")

        return COLD_byhmix
    except Exception:
        print(f"COLD_byhmix failed\n{traceback.format_exc()}")
        return None


def get_COLD(
        dim_x: str,
        dim_y: str,
        GUST: xr.DataArray,
        theta_v_mix: xr.DataArray,
        gust_percentile: float = 0.25,
        periodic: bool = False,
        xgrid_position: str = "edge",
        ygrid_position: str = "edge",
        verbose: bool = True,
    ):
    """
    Detect cold pools in a 2D or N-D domain using the mixed-layer virtual
    potential temperature distribution inside gust regions (Rochetin et al., 2021).

    Supports eager NumPy-backed and lazy Dask-backed ``xr.DataArray`` inputs.

    Parameters
    ----------
    dim_x : str
        Name of the x dimension.

    dim_y : str
        Name of the y dimension.

    GUST : xr.DataArray or 0, shape (..., y, x)
        Gust front labeled mask (or 0 if empty).

    theta_v_mix : xr.DataArray, shape (..., y, x)
        Mass-weighted average virtual potential temperature in the mixed layer [K].

    gust_percentile : float, default 0.25
        Quantile of theta_v_mix inside GUST used as the cold pool upper threshold.

    periodic : bool, default False
        Set to True if horizontal domain is periodic.

    xgrid_position : str, default "edge"
        Grid position for x ('edge' or 'midpoint').

    ygrid_position : str, default "edge"
        Grid position for y ('edge' or 'midpoint').

    verbose : bool, default True
        If True print timing details.

    Returns
    -------
    COLD : xr.DataArray, shape (..., y, x)
        Labeled cold pool mask.

    nCOLD : xr.DataArray
        Number of cold pools detected.

    dCOLD : xr.DataArray
        Spatial density of cold pools [/m2].

    sCOLDtot : xr.DataArray
        Total cold pool area [m2].

    sCOLDavg : xr.DataArray
        Mean area per cold pool [m2].

    sCOLDstd : xr.DataArray
        Standard deviation of area per cold pool [m2].
    """
    util.check_dim_names([dim_x, dim_y], ["dim_x", "dim_y"])
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST", required_dims=[dim_y, dim_x])
    util.check_dataarray(theta_v_mix, "theta_v_mix", required_dims=[dim_y, dim_x])
    util.check_range(gust_percentile, "gust_percentile", 0.0, 1.0)
    util.check_type(periodic, bool, "periodic")
    util.check_option(xgrid_position, "xgrid_position", ["edge", "midpoint"])
    util.check_option(ygrid_position, "ygrid_position", ["edge", "midpoint"])
    util.check_type(verbose, bool, "verbose")

    try:
        show_timer = util.should_log_time(verbose, GUST, theta_v_mix)
        if show_timer:
            start_time = timeit.time()
            print("COLD...", end="\r")

        x_vals = theta_v_mix[dim_x].values
        y_vals = theta_v_mix[dim_y].values
        cell_area, domain_area = _domain_area_and_cells(
            x_vals, y_vals, xgrid_position, ygrid_position
        )

        if isinstance(GUST, (int, float)) and GUST == 0:
            COLD_mask = xr.zeros_like(theta_v_mix, dtype=bool)
        else:
            theta_v_mix_gust = util.ensure_core_dim_unchunked(
                theta_v_mix.where(GUST > 0), [dim_y, dim_x]
            )
            theta_v_mix_gust_min = theta_v_mix_gust.min(dim=[dim_y, dim_x], keep_attrs=True)
            theta_v_mix_gust_ref = theta_v_mix_gust.quantile(
                gust_percentile, dim=[dim_y, dim_x], keep_attrs=True
            )
            COLD_mask = (theta_v_mix >= theta_v_mix_gust_min) & (
                theta_v_mix <= theta_v_mix_gust_ref
            )

        mask_ready = util.ensure_core_dim_unchunked(COLD_mask, [dim_y, dim_x])
        COLD, nCOLD, dCOLD, sCOLDtot, sCOLDavg, sCOLDstd = xr.apply_ufunc(
            lambda m: _label_and_stats_2d(
                m, cell_area, domain_area, merge=True, periodic=periodic
            ),
            mask_ready,
            input_core_dims=[[dim_y, dim_x]],
            output_core_dims=[[dim_y, dim_x], [], [], [], [], []],
            dask="parallelized",
            vectorize=True,
            output_dtypes=[np.int32, int, float, float, float, float],
        )

        COLD = COLD.rename("COLD").assign_attrs({
            "long_name": "Cold pools labeled mask",
            "units": "",
        })
        nCOLD = nCOLD.rename("nCOLD").assign_attrs({
            "long_name": "Cold pools number",
            "units": "",
        })
        dCOLD = dCOLD.rename("dCOLD").assign_attrs({
            "long_name": "Cold pools spatial density",
            "units": "/m2",
        })
        sCOLDtot = sCOLDtot.rename("sCOLDtot").assign_attrs({
            "long_name": "Total COLD area",
            "units": "m2",
        })
        sCOLDavg = sCOLDavg.rename("sCOLDavg").assign_attrs({
            "long_name": "Mean area per COLD",
            "units": "m2",
        })
        sCOLDstd = sCOLDstd.rename("sCOLDstd").assign_attrs({
            "long_name": "Standard deviation of area per COLD",
            "units": "m2",
        })

        if show_timer:
            end_time = timeit.time()
            print(f"COLD... Done \t({end_time - start_time:.2f}s)")

        return COLD, nCOLD, dCOLD, sCOLDtot, sCOLDavg, sCOLDstd
    except Exception:
        print(f"COLD failed\n{traceback.format_exc()}")
        return None, None, None, None, None, None


def get_hcp_interpolate(
        dim_z: str,
        zmax: xr.DataArray,
        theta_v: xr.DataArray,
        threshold_theta_v: float,
        COLD: xr.DataArray,
        hmix: xr.DataArray,
        test: bool = False
    ):
    """
    Interpolate hcp: the altitude where virtual potential temperature 
    (theta_v) is greater than or equal to the mean of theta_v_mix_env.
    Physical condition: hcp must be higher than hmix. If the first value of 
    theta_v is above the threshold, only values of theta_v above hmix are considered.
    
    Note: If no value meets the mask condition at a given point (y, x), then hcp is set to zmax.
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.
    
    zmax : float
        Default value if hcp not found [m].
    
    theta_v : xr.DataArray, shape(z, y, x)
        Virtual potential temperature.
    
    threshold_theta_v : float
        Virtual potential temperature threshold, typically the mean of theta_v_mix_env.
    
    COLD : xr.DataArray, shape(y, x)
        COLD mask, used to ensure hcp is above hmix outside COLD region.
    
    hmix : xr.DataArray, shape(y, x)
        Mixed layer height, used to ensure hcp is above hmix.
    
    test : bool, optional
        If True, returns testing variables. Default is False.
    
    Returns
    -------
    hcp : xr.DataArray, shape(y, x)
        Interpolated height of the environment average mixed layer [m].
    """
    util.check_dim_names([dim_z], ["dim_z"])
    util.check_type(zmax, (int, float, xr.DataArray), "zmax")
    util.check_dataarray(theta_v, "theta_v")
    util.check_type(threshold_theta_v, (int, float, xr.DataArray), "threshold_theta_v")
    if not (isinstance(COLD, (int, float)) and COLD == 0):
        util.check_dataarray(COLD, "COLD")
    util.check_dataarray(hmix, "hmix")
    util.check_type(test, bool, "test")

    try:
        if isinstance(COLD, (int, float)) and COLD == 0:
            COLD = xr.zeros_like(hmix, dtype=bool)
        elif COLD.dtype != bool:
            COLD = COLD > 0
        
        z = theta_v[dim_z]
        
        def _hcp_interp_block(thtv_arr, thresh_arr, hmix_arr, cold_arr, z_vals, zmax_val):
            mask = thtv_arr >= thresh_arr[..., np.newaxis]
            valid_points = np.any(mask, axis=-1)
            z_idx = np.clip(np.argmax(mask, axis=-1), 1, len(z_vals) - 1)
            idx_up = z_idx[..., np.newaxis]
            idx_lo = (z_idx - 1)[..., np.newaxis]

            z_upper = z_vals[z_idx]
            z_lower = z_vals[z_idx - 1]
            theta_upper = np.take_along_axis(thtv_arr, idx_up, axis=-1)[..., 0]
            theta_lower = np.take_along_axis(thtv_arr, idx_lo, axis=-1)[..., 0]

            dz_v = z_upper - z_lower
            dtheta = theta_upper - theta_lower
            safe_dtheta = np.where(dtheta != 0, dtheta, 1.0)
            hcp_interp = z_lower + (thresh_arr - theta_lower) * (dz_v / safe_dtheta)
            hcp_interp = np.where(dtheta != 0, hcp_interp, z_upper)
            hcp_val = np.where(valid_points, hcp_interp, zmax_val)

            above_mask = z_vals > hmix_arr[..., np.newaxis]
            has_above = np.any(above_mask, axis=-1)
            z_above_idx = np.where(has_above, np.argmax(above_mask, axis=-1), len(z_vals) - 1)
            z_above = z_vals[z_above_idx]
            return np.where(cold_arr, hcp_val, z_above)

        z_vals = z.values
        thtv_c = util.ensure_core_dim_unchunked(theta_v, [dim_z])
        thresh_da = threshold_theta_v if isinstance(threshold_theta_v, xr.DataArray) else xr.full_like(hmix, float(threshold_theta_v))
        hcp = xr.apply_ufunc(
            lambda tv, th, hm, cd: _hcp_interp_block(tv, th, hm, cd, z_vals, zmax),
            thtv_c, thresh_da, hmix, COLD,
            input_core_dims=[[dim_z], [], [], []],
            output_core_dims=[[]],
            dask="parallelized",
            output_dtypes=[float],
        )
        return hcp
    except Exception:
        print(f"hcp_interpolate failed\n{traceback.format_exc()}")
        return (None, None, None, None, None, None) if test else None


def get_hcp(
        dim_x: str, 
        dim_y: str, 
        dim_z: str,
        hmix: xr.DataArray, 
        theta_v: xr.DataArray, 
        theta_v_mix: xr.DataArray, 
        ENV: xr.DataArray, 
        COLD: xr.DataArray,
        zmax: float = 0,
        interpolate: bool = True,
        verbose: bool = True
    ):
    """
    Returns the lowest altitude "z" above "Zmin" where the
    virtual potential temperature "theta_v" is equal to the
    virtual potential temperature mass-weighted average in the
    environment mixed layer "theta_v_env_mix".
    
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    dim_z : str
        Name of the z dimension.
    
    hmix : xr.DataArray, shape (y, x)
        Mixed-layer height [m].
    
    theta_v : xr.DataArray, shape(t, z, y, x)
        Virtual potential temperature [K].
    
    theta_v_mix : xr.DataArray, shape (t,x,y)
        Virtual potential temperature mass-weighted
        average over hmix [K].
    
    ENV : xr.DataArray, shape (t,x,y)
        Environment mask.

    COLD : xr.DataArray, shape (t,x,y)
        Cold pools mask.

    zmax : float
        Default value if hcp not found [m].
        
    interpolate : bool, optional
        If True, interpolates hcp before computing. Default is True.
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    hcp : xr.DataArray, shape (t,x,y)
        Density current upper limit, corresponding to the height above ground where
        theta_v equals theta_v_mix averaged in the ENV region at each timetep.
    """
    util.check_dim_names([dim_x, dim_y, dim_z], ["dim_x", "dim_y", "dim_z"])
    util.check_dataarray(hmix, "hmix")
    util.check_dataarray(theta_v, "theta_v")
    util.check_dataarray(theta_v_mix, "theta_v_mix")
    if not (isinstance(ENV, (int, float)) and ENV == 0):
        util.check_dataarray(ENV, "ENV")
    if not (isinstance(COLD, (int, float)) and COLD == 0):
        util.check_dataarray(COLD, "COLD")
    util.check_type(zmax, (int, float), "zmax")
    util.check_type(interpolate, bool, "interpolate")
    util.check_type(verbose, bool, "verbose")

    try:
        z = theta_v[dim_z]
        
        show_timer = util.should_log_time(verbose, hmix, theta_v, theta_v_mix, ENV, COLD)
        if show_timer:
            start_time = timeit.time()
            print(f"hcp (interpolate {interpolate})...", end="\r")

        # Get theta_v_mix (y,x) in the ENV region
        if isinstance(COLD, (int, float)) and COLD == 0:
            COLD_mask = xr.zeros_like(hmix, dtype=bool)
        else:
            COLD_mask = COLD != 0
        if isinstance(ENV, (int, float)) and ENV == 0:
            ENV_mask = ~COLD_mask
        else:
            ENV_mask = ENV != 0
        theta_v_mix_env = theta_v_mix.where(ENV_mask)
        
        # Mean theta_v_mix in the ENV region
        theta_v_mix_env_mean = theta_v_mix_env.mean(dim=[dim_y, dim_x])
        
        if interpolate:
            hcp = get_hcp_interpolate(
                dim_z = dim_z,
                zmax = zmax,
                theta_v = theta_v,
                threshold_theta_v = theta_v_mix_env_mean,
                COLD = COLD_mask,
                hmix = hmix,
                test = False
                )
        else:
            # Boolean array where condition is met
            mask = theta_v >= theta_v_mix_env_mean
            
            # First altitude z that satisfies the condition for each (t,y,x) point
            hcp = z.where(mask).min(dim=dim_z)
            hcp = hcp.fillna(zmax)    # If no altitude found then set to zmax
            
            # Outside COLD region: assign first z level above hmix (clamped to model top)
            above_hmix = z > hmix
            z_above_hmix_index = xr.where(
                above_hmix.any(dim=dim_z),
                above_hmix.argmax(dim=dim_z),
                z.sizes[dim_z] - 1,
            )
            z_above_hmix = _index_z(z, dim_z, z_above_hmix_index)
            hcp = xr.where(~COLD_mask, z_above_hmix, hcp)
        
        hcp.attrs = {
            "long_name": f"DENS upper limit", 
            "units" : "m",
            "interpolated": interpolate
            }
        hcp = hcp.rename("hcp")

        if show_timer:
            end_time = timeit.time()
            print(f"hcp (interpolate {interpolate})... Done "
                  f"\t({end_time - start_time:.2f}s)")
        
        return hcp
    except Exception:
        print(f"hcp failed\n{traceback.format_exc()}")
        return None


def get_DENS(
        dim_x: str,
        dim_y: str,
        GUST: xr.DataArray,
        COLD: xr.DataArray,
        hmix: xr.DataArray | None = None,
        hcp: xr.DataArray | None = None,
        filter_hcp: bool = False,
        periodic: bool = False,
        xgrid_position: str = "edge",
        ygrid_position: str = "edge",
        verbose: bool = True,
    ):
    """
    Detect density currents in a 2D or N-D domain (eager or Dask) as cold pool
    objects intersecting or adjacent to a gust front (Rochetin et al., 2021).

    Parameters
    ----------
    dim_x : str
        Name of the x dimension.

    dim_y : str
        Name of the y dimension.

    GUST : xr.DataArray or 0, shape (..., y, x)
        Gust front labeled mask.

    COLD : xr.DataArray or 0, shape (..., y, x)
        Cold pool labeled mask.

    hmix : xr.DataArray, shape (..., y, x), optional
        Mixed-layer height [m]. Required when ``filter_hcp=True``.

    hcp : xr.DataArray, shape (..., y, x), optional
        Cold pool height [m]. Required when ``filter_hcp=True``.

    filter_hcp : bool, default False
        If True, additionally compute and return ``DENS_filtered`` excluding density currents
        whose object-mean ``(hcp - hmix) <= mean(hmix)`` (``DENS`` and its stats remain unfiltered).

    periodic : bool, default False
        Set to True if horizontal domain is periodic.

    xgrid_position : str, default "edge"
        Grid position for x ('edge' or 'midpoint').

    ygrid_position : str, default "edge"
        Grid position for y ('edge' or 'midpoint').

    verbose : bool, default True
        If True print timing details.

    Returns
    -------
    DENS : xr.DataArray or int, shape (..., y, x)
        Labeled density current mask.

    nDENS : xr.DataArray or int
        Number of detected density currents.

    dDENS : xr.DataArray or float
        Spatial density of density currents [/m2].

    sDENStot : xr.DataArray or float
        Total DENS area [m2].

    sDENSavg : xr.DataArray or float
        Mean area per DENS [m2].

    sDENSstd : xr.DataArray or float
        Standard deviation of area per DENS [m2].

    DENS_filtered : xr.DataArray or int, shape (..., y, x), optional
        Returned as a 7th element only when ``filter_hcp=True``: labeled density current
        mask filtered by ``mean(hcp - hmix) > mean(hmix)``.
    """
    util.check_dim_names([dim_x, dim_y], ["dim_x", "dim_y"])
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST", required_dims=[dim_y, dim_x])
    if not (isinstance(COLD, (int, float)) and COLD == 0):
        util.check_dataarray(COLD, "COLD", required_dims=[dim_y, dim_x])
    if filter_hcp:
        if hmix is None:
            raise ValueError("hmix cannot be None when filter_hcp=True.")
        if hcp is None:
            raise ValueError("hcp cannot be None when filter_hcp=True.")
        util.check_dataarray(hmix, "hmix", required_dims=[dim_y, dim_x])
        util.check_dataarray(hcp, "hcp", required_dims=[dim_y, dim_x])
    else:
        if hmix is not None:
            util.check_dataarray(hmix, "hmix", required_dims=[dim_y, dim_x])
        if hcp is not None:
            util.check_dataarray(hcp, "hcp", required_dims=[dim_y, dim_x])
    util.check_type(filter_hcp, bool, "filter_hcp")
    util.check_type(periodic, bool, "periodic")
    util.check_option(xgrid_position, "xgrid_position", ["edge", "midpoint"])
    util.check_option(ygrid_position, "ygrid_position", ["edge", "midpoint"])
    util.check_type(verbose, bool, "verbose")

    try:
        show_timer = util.should_log_time(verbose, GUST, COLD, hmix, hcp)
        if show_timer:
            start_time = timeit.time()
            print("DENS...", end="\r")

        ref = (
            COLD if isinstance(COLD, xr.DataArray)
            else (
                GUST if isinstance(GUST, xr.DataArray)
                else (hmix if isinstance(hmix, xr.DataArray) else hcp)
            )
        )
        if ref is None:
            if verbose:
                msg = (
                    "COLD and GUST masks are 0 and no reference DataArray provided, "
                    "returns (0, 0, 0.0, 0.0, 0.0, 0.0, 0)"
                    if filter_hcp
                    else "COLD and GUST masks are 0 and no reference DataArray provided, "
                    "returns (0, 0, 0.0, 0.0, 0.0, 0.0)"
                )
                print(msg)
            if filter_hcp:
                return 0, 0, 0.0, 0.0, 0.0, 0.0, 0
            return 0, 0, 0.0, 0.0, 0.0, 0.0

        # Handle integer 0 fast-path lazily without triggering any Dask compute
        if (isinstance(COLD, (int, float)) and COLD == 0) or (
            isinstance(GUST, (int, float)) and GUST == 0
        ):
            zero_stat = ref.isel({dim_y: 0, dim_x: 0}, drop=True)
            DENS = xr.zeros_like(ref, dtype=np.int32).rename("DENS").assign_attrs({
                "long_name": "Density currents labeled mask",
                "units": "",
            })
            nDENS = xr.zeros_like(zero_stat, dtype=int).rename("nDENS").assign_attrs({
                "long_name": "Density currents number",
                "units": "",
            })
            dDENS = xr.zeros_like(zero_stat, dtype=float).rename("dDENS").assign_attrs({
                "long_name": "Density currents spatial density",
                "units": "/m2",
            })
            sDENStot = xr.zeros_like(zero_stat, dtype=float).rename("sDENStot").assign_attrs({
                "long_name": "Total DENS area",
                "units": "m2",
            })
            sDENSavg = xr.zeros_like(zero_stat, dtype=float).rename("sDENSavg").assign_attrs({
                "long_name": "Mean area per DENS",
                "units": "m2",
            })
            sDENSstd = xr.zeros_like(zero_stat, dtype=float).rename("sDENSstd").assign_attrs({
                "long_name": "Standard deviation of area per DENS",
                "units": "m2",
            })
            if filter_hcp:
                DENS_filtered = xr.zeros_like(ref, dtype=np.int32).rename("DENS_filtered").assign_attrs({
                    "long_name": "Density currents labeled mask (filtered by hcp - hmix > hmix)",
                    "units": "",
                })
                if show_timer:
                    end_time = timeit.time()
                    print(f"DENS... Done \t({end_time - start_time:.2f}s)")
                return DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd, DENS_filtered
            if show_timer:
                end_time = timeit.time()
                print(f"DENS... Done \t({end_time - start_time:.2f}s)")
            return DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd

        x_vals = ref[dim_x].values
        y_vals = ref[dim_y].values
        cell_area, domain_area = _domain_area_and_cells(
            x_vals, y_vals, xgrid_position, ygrid_position
        )

        COLD_c = util.ensure_core_dim_unchunked(COLD, [dim_y, dim_x])
        GUST_c = util.ensure_core_dim_unchunked(GUST, [dim_y, dim_x])

        if filter_hcp and hmix is not None and hcp is not None:
            hmix_c = util.ensure_core_dim_unchunked(hmix, [dim_y, dim_x])
            hcp_c = util.ensure_core_dim_unchunked(hcp, [dim_y, dim_x])
            DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd, DENS_filtered = xr.apply_ufunc(
                lambda c, g, hm, hc: _dens_2d(
                    c, g, hm, hc, cell_area, domain_area, filter_hcp=True
                ),
                COLD_c,
                GUST_c,
                hmix_c,
                hcp_c,
                input_core_dims=[[dim_y, dim_x]] * 4,
                output_core_dims=[[dim_y, dim_x], [], [], [], [], [], [dim_y, dim_x]],
                dask="parallelized",
                vectorize=True,
                output_dtypes=[np.int32, int, float, float, float, float, np.int32],
            )
        else:
            DENS_filtered = None
            DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd = xr.apply_ufunc(
                lambda c, g: _dens_2d(
                    c, g, None, None, cell_area, domain_area, filter_hcp=False
                ),
                COLD_c,
                GUST_c,
                input_core_dims=[[dim_y, dim_x], [dim_y, dim_x]],
                output_core_dims=[[dim_y, dim_x], [], [], [], [], []],
                dask="parallelized",
                vectorize=True,
                output_dtypes=[np.int32, int, float, float, float, float],
            )

        DENS = DENS.rename("DENS").assign_attrs({
            "long_name": "Density currents labeled mask",
            "units": "",
        })
        nDENS = nDENS.rename("nDENS").assign_attrs({
            "long_name": "Density currents number",
            "units": "",
        })
        dDENS = dDENS.rename("dDENS").assign_attrs({
            "long_name": "Density currents spatial density",
            "units": "/m2",
        })
        sDENStot = sDENStot.rename("sDENStot").assign_attrs({
            "long_name": "Total DENS area",
            "units": "m2",
        })
        sDENSavg = sDENSavg.rename("sDENSavg").assign_attrs({
            "long_name": "Mean area per DENS",
            "units": "m2",
        })
        sDENSstd = sDENSstd.rename("sDENSstd").assign_attrs({
            "long_name": "Standard deviation of area per DENS",
            "units": "m2",
        })

        if DENS_filtered is not None:
            DENS_filtered = DENS_filtered.rename("DENS_filtered").assign_attrs({
                "long_name": "Density currents labeled mask (filtered by hcp - hmix > hmix)",
                "units": "",
            })
            if show_timer:
                end_time = timeit.time()
                print(f"DENS... Done \t({end_time - start_time:.2f}s)")
            return DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd, DENS_filtered

        if show_timer:
            end_time = timeit.time()
            print(f"DENS... Done \t({end_time - start_time:.2f}s)")

        return DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd
    except Exception:
        print(f"DENS failed\n{traceback.format_exc()}")
        if filter_hcp:
            return None, None, None, None, None, None, None
        return None, None, None, None, None, None


def get_OUT(
        dim_x: str,
        dim_y: str,
        GUST: xr.DataArray,
        theta_v_mix: xr.DataArray,
        verbose: bool = True
    ):
    """
    Detect the OUT domain using the virtual potential temperature 
    mass-weighted average in the mixed layer within the gust domain.
    
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    theta_v_mix : xr.DataArray, 2D
        Mass-weighted average virtual potential temperature in the mixed layer.
    
    GUST : xr.DataArray, 2D
        Gust region mask (labeled or not).
    
    verbose : bool, default True
        If True print details.

    Returns
    -------
    OUT : xr.DataArray, shape(y, x)
        OUT domain mask.
    """
    util.check_dim_names([dim_x, dim_y], ["dim_x", "dim_y"])
    util.check_dataarray(theta_v_mix, "theta_v_mix")
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST")
    util.check_type(verbose, bool, "verbose")

    try:
        show_timer = util.should_log_time(verbose, GUST, theta_v_mix)
        if show_timer:
            start_time = timeit.time()
            print("OUT...", end="\r")
        
        if isinstance(GUST, (int, float)) and GUST == 0:
            if verbose:
                print("GUST mask is empty, no object to compute (OUT), returns empty mask")
            OUT_mask = xr.zeros_like(theta_v_mix, dtype=bool)
        else:
            GUST_mask = GUST > 0
            theta_v_mix_gust = theta_v_mix.where(GUST_mask)
            theta_v_mix_gust_min = theta_v_mix_gust.min(dim=[dim_y, dim_x], keep_attrs=True)
            theta_v_mix_gust_max = theta_v_mix_gust.max(dim=[dim_y, dim_x], keep_attrs=True)
            OUT_mask = (theta_v_mix > theta_v_mix_gust_max) | (theta_v_mix < theta_v_mix_gust_min)

        OUT = OUT_mask.rename("OUT").assign_attrs({"long_name": "OUT mask", "units": ""})
        
        if show_timer:
            end_time = timeit.time()
            print("OUT... Done "+
                f"\t({end_time - start_time:.2f}s)")
            
        return OUT
    except Exception:
        print(f"OUT failed\n{traceback.format_exc()}")
        return None

##############################################################################
#                               OTHER FIELDS
##############################################################################
def get_UV_at_hcp(
        dim_z: str,
        hcp: xr.DataArray,
        U: xr.DataArray, 
        V: xr.DataArray, 
        interpolate: bool = True, 
        verbose: bool = True
    ):
    """
    Return the horizontal wind components (U, V) at the  cold pool height.
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.

    hcp : xr.DataArray, shape (y, x)
        Cold pool height [m].

    U : xr.DataArray, shape (z, y, x)
        X wind component [m/s].
    
    V : xr.DataArray, shape (z, y, x)
        V wind component [m/s].
    
    interpolate : bool, optional
        If True, interpolates U and V fields at the hcp altitude. Default is True.
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    U_at_hcp : xr.DataArray, shape (y, x)
        X-wind component at cold pool height.
    
    V_at_hcp : xr.DataArray, shape (y, x)
        Y-wind component at cold pool height.
    """
    util.check_dim_names([dim_z], ["dim_z"])
    util.check_dataarray(hcp, "hcp")
    util.check_dataarray(U, "U")
    util.check_dataarray(V, "V")
    util.check_type(interpolate, bool, "interpolate")
    util.check_type(verbose, bool, "verbose")

    try:
        show_timer = util.should_log_time(verbose, hcp, U, V)
        if show_timer:
                start_time = timeit.time()
                print(f"U_at_hcp, V_at_hcp (interpolate {interpolate})...", end="\r")

        z = U[dim_z]
        
        if interpolate:
            U_at_hcp = interp_z2D(dim_z = dim_z, 
                                    variable = U, 
                                    z_interp = hcp)
            V_at_hcp = interp_z2D(dim_z = dim_z,
                                    variable = V, 
                                    z_interp = hcp)
        else:
            # Lazily select vertical level >= hcp via core-dim ufunc
            U_at_hcp = _select_z_level(dim_z=dim_z, variable=U, z_target=hcp)
            V_at_hcp = _select_z_level(dim_z=dim_z, variable=V, z_target=hcp)
            
        if show_timer:
            end_time = timeit.time()
            print(f"U_at_hcp, V_at_hcp (interpolate {interpolate})... Done "+
                f"\t({end_time - start_time:.2f}s)")
        
        U_at_hcp.attrs = {"long_name" : f"x wind component at cold pool height (interpolate {interpolate})", "units" : "m/s"}
        V_at_hcp.attrs = {"long_name" : f"y wind component at cold pool height (interpolate {interpolate})", "units" : "m/s"}
        U_at_hcp = U_at_hcp.rename("U_at_hcp")
        V_at_hcp = V_at_hcp.rename("V_at_hcp")
            
        return U_at_hcp, V_at_hcp
    except Exception:
        print(f"UV_at_hcp failed\n{traceback.format_exc()}")
        return None, None


def get_UVscl(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        U: xr.DataArray,
        V: xr.DataArray,
        hcp: xr.DataArray,
        DENS: xr.DataArray,
        zgrid_position: str = "midpoint",
        verbose: bool = True
    ):
    """
    Computes the vertically averaged horizontal wind
    up to the cold pool height average.
    
    Parameters
    ----------
    dim_x : str
        Name of the X dimension.

    dim_y : str
        Name of the Y dimension.

    dim_z : str
        Name of the Z dimension.

    U : xr.DataArray (z, y, x)
        X-wind component.
    
    V : xr.DataArray (z, y, x)
        Y-wind component.

    hcp : xr.DataArray (y, x)
        Density currents height.

    DENS : xr.DataArray (y, x)
        Density currents mask.

    zgrid_position : str, default "midpoint"
        Vertical grid position ('midpoint' or 'edge').

    verbose : bool, default True
        If True print details.

    Returns
    -------
    Uscl : xr.DataArray, shape(x,y)
        X wind averaged on the average DENS height.

    Vscl : xr.DataArray, shape(x,y)
        Y wind averaged on the average DENS height.
    """
    util.check_dim_names([dim_x, dim_y, dim_z], ["dim_x", "dim_y", "dim_z"])
    util.check_dataarray(U, "U")
    util.check_dataarray(V, "V")
    if not (isinstance(hcp, (int, float)) and hcp == 0):
        util.check_dataarray(hcp, "hcp")
    if not (isinstance(DENS, (int, float)) and DENS == 0):
        util.check_dataarray(DENS, "DENS")
    util.check_option(zgrid_position, "zgrid_position", ["edge", "midpoint"])
    util.check_type(verbose, bool, "verbose")

    try:
        show_timer = util.should_log_time(verbose, U, V, hcp, DENS)
        if show_timer:
            start_time = timeit.time()
            print("Uscl...", end="\r")
        
        if (isinstance(DENS, (int, float)) and DENS == 0) or (isinstance(hcp, (int, float)) and hcp == 0):
            if not util.is_dask(U) and all(d in U.dims for d in (dim_x, dim_y)) and len(U.dims) == 3:
                print("DENS mask is empty, no object to compute (Uscl,Vscl), returns (None,None)")
                return None, None

        z = U[dim_z]
        dz = util.dz(z, zgrid_position=zgrid_position)
        z_vals = np.asarray(z.values, dtype=np.float64)
        z_min = float(np.min(z_vals))
        z0 = float(z_vals[0])
        dz0 = float(dz.isel({dim_z: 0}).values)
        dz0 = dz0 if dz0 > 0 else 1.0

        is_batched = (len(U.dims) > 3) or util.is_dask(U) or util.is_dask(DENS) or util.is_dask(hcp)
        if not is_batched:
            if bool((DENS == 0).all()):
                print("DENS mask is empty, no object to compute (Uscl,Vscl), returns (None,None)")
                return None, None
            hcp_avg = hcp.where(DENS != 0).mean(dim=[dim_x, dim_y])
            hcp_val = float(hcp_avg)
            if np.isnan(hcp_val) or hcp_val < z_min:
                print("hcp_avg is NaN or below lowest level, returning (None, None)")
                return None, None
            zmax_i = int(z.where(z <= hcp_avg).fillna(-np.inf).argmax(dim=dim_z))
            U_sliced = U.isel({dim_z: slice(None, zmax_i + 1)})
            V_sliced = V.isel({dim_z: slice(None, zmax_i + 1)})
            dz_sliced = dz.isel({dim_z: slice(None, zmax_i + 1)})
            zN = float(z_vals[zmax_i])
            denom = abs(zN - z0)
            if denom <= 0:
                denom = dz0
            Uscl = ((U_sliced * dz_sliced).sum(dim=dim_z) / denom)
            Vscl = ((V_sliced * dz_sliced).sum(dim=dim_z) / denom)
        else:
            # Lazy vectorized path: mask k_idx <= zmax_i per timestep instead of calling .item()
            if (isinstance(DENS, (int, float)) and DENS == 0) or (isinstance(hcp, (int, float)) and hcp == 0):
                Uscl = xr.zeros_like(U.isel({dim_z: 0}, drop=True), dtype=float)
                Vscl = xr.zeros_like(V.isel({dim_z: 0}, drop=True), dtype=float)
            else:
                has_dens = (DENS != 0).any(dim=[dim_x, dim_y])
                hcp_avg = hcp.where(DENS != 0).mean(dim=[dim_x, dim_y])
                valid = has_dens & hcp_avg.notnull() & (hcp_avg >= z_min)
                zmax_i = z.where(z <= hcp_avg).fillna(-np.inf).argmax(dim=dim_z)
                k_idx = xr.DataArray(np.arange(z.sizes[dim_z]), dims=[dim_z], coords={dim_z: z})
                level_mask = k_idx <= zmax_i
                zN = _select_z_by_index(dim_z, z, zmax_i)
                denom = xr.where(np.abs(zN - z0) > 0, np.abs(zN - z0), dz0)
                Uscl = (U * dz).where(level_mask).sum(dim=dim_z) / denom
                Vscl = (V * dz).where(level_mask).sum(dim=dim_z) / denom
                Uscl = xr.where(valid, Uscl, 0.0)
                Vscl = xr.where(valid, Vscl, 0.0)
        
        # DataArray metadata
        Uscl.attrs = {
            "long_name": "X wind component between surface and density currents avegared top",
            "units" : "m/s"
        }
        Vscl.attrs = {
            "long_name": "Y wind component between surface and density currents avegared top",
            "units" : "m/s"
        }
        Uscl = Uscl.rename("Uscl")
        Vscl = Vscl.rename("Vscl")

        if show_timer:
            end_time = timeit.time()
            print("Uscl... Done "+
                f"\t({end_time - start_time:.2f}s)")
            
        return Uscl, Vscl
    except Exception:
        print(f"UVscl failed\n{traceback.format_exc()}")
        return None, None


def get_UVsteer(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        P: xr.DataArray,
        U: xr.DataArray,
        V: xr.DataArray,
        Pmin: float = 60000,
        Pmax: float = 85000,
        zgrid_position: str = "midpoint",
        verbose = True
    ):
    """
    Computes the average steering level wind:
    vertically averaged horizontal wind from Pmin to Pmax.
    
    Parameters
    ----------
    dim_x : str
        Name of the X dimension.

    dim_y : str
        Name of the Y dimension.

    dim_z : str
        Name of the Z dimension.
    
    P : xr.DataArray (z, y, x)
        Pressure [Pa].

    U : xr.DataArray (z, y, x)
        X-wind component.
    
    V : xr.DataArray (z, y, x)
        Y-wind component.
    
    Pmin : float, default 60000
        Steering level upper pressure boundary [Pa].
        
    Pmax : float, default 85000
        Steering level lower pressure boundary [Pa].

    zgrid_position : str, default "midpoint"
        Vertical grid position ('midpoint' or 'edge').

    verbose : bool, default True
        If True print details.
        
    Returns
    -------
    Usteer : xr.DataArray, shape()
        X wind averaged from Pmin to Pmax.

    Vsteer : xr.DataArray, shape()
        Y wind averaged from Pmin to Pmax
    """
    util.check_dim_names([dim_x, dim_y, dim_z], ["dim_x", "dim_y", "dim_z"])
    util.check_dataarray(P, "P")
    util.check_dataarray(U, "U")
    util.check_dataarray(V, "V")
    util.check_positive(Pmin, "Pmin")
    util.check_positive(Pmax, "Pmax")
    util.check_option(zgrid_position, "zgrid_position", ["edge", "midpoint"])
    util.check_type(verbose, bool, "verbose")

    try:
        show_timer = util.should_log_time(verbose, P, U, V)
        if show_timer:
            start_time = timeit.time()
            print("Usteer...", end="\r")
        
        z = U[dim_z]
        dz = util.dz(z, zgrid_position=zgrid_position)
        mask = (P <= Pmax) & (P >= Pmin)

        # Broadcast 1D dz directly in arithmetic instead of materializing dz.broadcast_like(U)
        U_dz = (U.where(mask) * dz).sum(dim=dim_z)
        V_dz = (V.where(mask) * dz).sum(dim=dim_z)
        thickness = xr.where(mask, dz, 0.0).sum(dim=dim_z)

        is_batched = (len(U.dims) > 3) or util.is_dask(P) or util.is_dask(U) or util.is_dask(V)
        if not is_batched:
            thickness_total = float(thickness.sum())
            if thickness_total == 0 or np.isnan(thickness_total):
                print(f"No points found in pressure range [{Pmin}, {Pmax}], returning (None, None)")
                return None, None

        denom_thick = xr.where(thickness == 0, 1.0, thickness)
        Usteer = (U_dz / denom_thick).where(thickness > 0).mean(dim=[dim_x, dim_y])
        Vsteer = (V_dz / denom_thick).where(thickness > 0).mean(dim=[dim_x, dim_y])
        
        # DataArray metadata
        Usteer.attrs = {
            "long_name": f"Average X wind component between {Pmin/1e2:.0f} and {Pmax/1e2:.0f} hPa",
            "units" : "m/s",
            "Pmin (hPa)": Pmin/1e2,
            "Pmax (hPa)": Pmax/1e2,
        }
        Vsteer.attrs = {
            "long_name": f"Average Y wind component between {Pmin/1e2:.0f} and {Pmax/1e2:.0f} hPa",
            "units" : "m/s",
            "Pmin (hPa)": Pmin/1e2,
            "Pmax (hPa)": Pmax/1e2,
        }
        Usteer = Usteer.rename("Usteer")
        Vsteer = Vsteer.rename("Vsteer")

        if show_timer:
            end_time = timeit.time()
            print("Usteer... Done "+
                f"\t({end_time - start_time:.2f}s)")
            
        return Usteer, Vsteer
    except Exception:
        print(f"UVsteer failed\n{traceback.format_exc()}")
        return None, None


def get_WAPE(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        theta_v: xr.DataArray,
        DENS: xr.DataArray,
        hcp: float,
        g: float = 9.81,
        interpolate: bool = False,
        zgrid_position: str = "midpoint",
        verbose: bool = True
    ):
    """
    Computes the wake available potential energy [J/kg].
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.
    
    dim_z : str
        Name of the z dimension.
    
    theta_v : xr.DataArray (z,y,x)
        Virtual potential temperature.

    DENS : xr.DataArray (y,x)
        Density currents mask.
    
    hcp : float
        Density currents mean height.
        
    g : float, default 9.81
        Gravitationnal constant [m/s2].

    interpolate : bool, default False
        If True, interpolates values.

    zgrid_position : str, default "midpoint"
        Vertical grid position ('midpoint' or 'edge').

    verbose : bool, default True
        If True print details.

    Returns
    -------
    WAPE : xr.DataArray
        Wake available potential energy [J/kg].
    """
    util.check_dim_names([dim_x, dim_y, dim_z], ["dim_x", "dim_y", "dim_z"])
    util.check_dataarray(theta_v, "theta_v")
    if not (isinstance(DENS, (int, float)) and DENS == 0):
        util.check_dataarray(DENS, "DENS")
    util.check_type(hcp, (int, float, xr.DataArray), "hcp")
    util.check_positive(g, "g")
    util.check_type(interpolate, bool, "interpolate")
    util.check_option(zgrid_position, "zgrid_position", ["edge", "midpoint"])
    util.check_type(verbose, bool, "verbose")

    try:
        show_timer = util.should_log_time(verbose, theta_v, DENS, hcp)
        if show_timer:
            start_time = timeit.time()
            print(f"WAPE (interpolate {interpolate})...", end="\r")

        is_batched = (len(theta_v.dims) > 3) or util.is_dask(theta_v) or util.is_dask(DENS) or util.is_dask(hcp)
        if not is_batched:
            if (isinstance(DENS, (int, float)) and DENS == 0) or bool((DENS == 0).all()):
                print("DENS mask is empty, no object to compute (WAPE), returns (None)")
                return None

        z = theta_v[dim_z]
        dz = util.dz(z, zgrid_position=zgrid_position)

        if isinstance(DENS, (int, float)) and DENS == 0:
            # Empty mask fallback in batched/Dask mode (returns 0 along non-spatial dims)
            return xr.zeros_like(theta_v.isel({dim_z: 0}, drop=True).mean(dim=[dim_y, dim_x]), dtype=float)

        dens_bool = DENS != 0
        has_dens = dens_bool.any(dim=[dim_y, dim_x])
        thtv_w = theta_v.where(dens_bool)

        z_index = (z >= hcp).argmax(dim=dim_z)
        spatial_idx_dims = [d for d in (dim_y, dim_x) if isinstance(z_index, xr.DataArray) and d in z_index.dims]
        zmax_idx = z_index.max(dim=spatial_idx_dims) if spatial_idx_dims else z_index

        k_idx = xr.DataArray(np.arange(z.sizes[dim_z]), dims=[dim_z], coords={dim_z: z})
        thtv_avg = theta_v.mean(dim=[dim_y, dim_x], skipna=True)
        thtv_w_avg = thtv_w.mean(dim=[dim_y, dim_x], skipna=True)
        dtht_v = (thtv_w_avg - thtv_avg) / thtv_avg

        if interpolate:
            if not is_batched and (not isinstance(z_index, xr.DataArray) or z_index.ndim == 0):
                zmax = int(zmax_idx)
                z_at_hcp = z.isel({dim_z: max(0, zmax - 1)})
            else:
                z_at_hcp = _select_z_by_index(dim_z, z, (z_index - 1).clip(min=0))
            dz_at_hcp = hcp - z_at_hcp

            if not is_batched and (isinstance(hcp, (int, float, np.number)) or (isinstance(hcp, xr.DataArray) and hcp.ndim == 0)):
                hcp_scalar = float(hcp)
                thtv_at_hcp = interp_z1D(dim_z=dim_z, variable=theta_v, z_interp=hcp_scalar)
            else:
                hcp_da = hcp if isinstance(hcp, xr.DataArray) else xr.DataArray(float(hcp))
                thtv_at_hcp = interp_z2D(dim_z=dim_z, variable=theta_v, z_interp=hcp_da)
            thtv_w_at_hcp = thtv_at_hcp.where(dens_bool)

            thtv_at_hcp_avg = thtv_at_hcp.mean(dim=[dim_y, dim_x], skipna=True)
            thtv_w_at_hcp_avg = thtv_w_at_hcp.mean(dim=[dim_y, dim_x], skipna=True)
            dtht_v_hcp = (thtv_w_at_hcp_avg - thtv_at_hcp_avg) / thtv_at_hcp_avg

            dz_at_hcp_avg = dz_at_hcp.mean(dim=[d for d in (dim_y, dim_x) if isinstance(dz_at_hcp, xr.DataArray) and d in dz_at_hcp.dims], skipna=True) if (isinstance(dz_at_hcp, xr.DataArray) and any(d in dz_at_hcp.dims for d in (dim_y, dim_x))) else dz_at_hcp
            # Mask levels < zmax_idx instead of slicing by an eager zmax scalar
            dthtv_dz = (dtht_v * dz).where(k_idx < zmax_idx).sum(dim=dim_z) + (dtht_v_hcp * dz_at_hcp_avg)
        else:
            dthtv_dz = (dtht_v * dz).where(k_idx <= zmax_idx).sum(dim=dim_z)

        if is_batched:
            dthtv_dz = xr.where(has_dens, dthtv_dz, 0.0).fillna(0.0)
        
        WAPE = - g * dthtv_dz
        WAPE = WAPE.rename("WAPE")
        WAPE.attrs = {"long_name" : ("Wake available potential energy"+
                                    f"(interpolate {interpolate})"),
                                    "units" : "m2/s2 or J/kg"}
        if show_timer:
            end_time = timeit.time()
            print(f"WAPE (interpolate {interpolate})... Done "+
                f"\t({end_time - start_time:.2f}s)")
        
        return WAPE
    except Exception:
        print(f"WAPE failed\n{traceback.format_exc()}")
        return None


def get_Cstar(
        WAPE: xr.DataArray,
        verbose: bool = True
    ):
    """
    Computes the wake spreading speed [m/s].
    
    Parameters
    ----------
    WAPE : xr.DataArray, shape()
        Wake available potential energy [J/kg].
    
    verbose : bool, default True
        If True print details.

    Returns
    -------
    Cstar : xr.DataArray, shape()
        Wake spreading speed [m/s].
    """
    if WAPE is None:
        return None
    util.check_type(WAPE, (int, float, xr.DataArray), "WAPE")
    util.check_type(verbose, bool, "verbose")

    try:
        show_timer = util.should_log_time(verbose, WAPE)
        if show_timer:
            start_time = timeit.time()
            print(f"Cstar...", end="\r")

        Cstar = np.sqrt(np.maximum(0.0, 2 * WAPE))
        
        Cstar = Cstar.rename("Cstar")
        Cstar.attrs = {"long_name" : "Wake spreading speed",
                       "units" : "m/s"}
        if show_timer:
            end_time = timeit.time()
            print(f"Cstar... Done "+
                f"\t({end_time - start_time:.2f}s)")
        
        return Cstar
    except Exception:
        print(f"Cstar failed\n{traceback.format_exc()}")
        return None


def get_CGUST(
        U: xr.DataArray,
        V: xr.DataArray,
        DENS: xr.DataArray | int | float,
        GUST: xr.DataArray | int | float,
        dim_x: str | None = None,
        dim_y: str | None = None,
        verbose: bool = True,
    ):
    """
    Compute wake propagating speed ``CGUST`` [m/s] over gust fronts adjacent
    to density currents, for 2D or N-D fields (eager or Dask).

    Parameters
    ----------
    U : xr.DataArray, shape (..., y, x)
        X wind component [m/s].

    V : xr.DataArray, shape (..., y, x)
        Y wind component [m/s].

    DENS : xr.DataArray or 0, shape (..., y, x)
        Density current labeled mask.

    GUST : xr.DataArray or 0, shape (..., y, x)
        Gust front labeled mask.

    dim_x : str or None, default None
        Name of the x dimension. If None, uses the last dimension of ``U``.

    dim_y : str or None, default None
        Name of the y dimension. If None, uses the second-to-last dimension of ``U``.

    verbose : bool, default True
        If True print timing details.

    Returns
    -------
    CGUST : xr.DataArray
        Wake propagating speed [m/s] (NaN where no touching DENS/GUST objects exist).
    """
    util.check_dataarray(U, "U")
    util.check_dataarray(V, "V")
    if U.ndim < 2 or V.ndim < 2:
        raise ValueError("U and V must have at least 2 spatial dimensions")
    if not (isinstance(DENS, (int, float)) and DENS == 0):
        util.check_dataarray(DENS, "DENS")
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST")
    if dim_x is not None:
        util.check_dim_names((dim_x, "dim_x"))
    if dim_y is not None:
        util.check_dim_names((dim_y, "dim_y"))
    util.check_type(verbose, bool, "verbose")

    try:
        show_timer = util.should_log_time(verbose, U, V, DENS, GUST)
        if show_timer:
            start_time = timeit.time()
            print("CGUST...", end="\r")

        if dim_x is not None and dim_y is not None:
            core_dims = [dim_y, dim_x] if U.dims.index(dim_y) < U.dims.index(dim_x) else [dim_x, dim_y]
        else:
            core_dims = list(U.dims[-2:])

        if (isinstance(DENS, (int, float)) and DENS == 0) or (
            isinstance(GUST, (int, float)) and GUST == 0
        ):
            spatial_zero = {d: 0 for d in core_dims}
            CGUST = xr.full_like(U.isel(spatial_zero, drop=True), np.nan, dtype=float)
        else:
            U_c = util.ensure_core_dim_unchunked(U, core_dims)
            V_c = util.ensure_core_dim_unchunked(V, core_dims)
            DENS_c = util.ensure_core_dim_unchunked(DENS, core_dims)
            GUST_c = util.ensure_core_dim_unchunked(GUST, core_dims)
            CGUST = xr.apply_ufunc(
                _cgust_2d,
                U_c,
                V_c,
                DENS_c,
                GUST_c,
                input_core_dims=[core_dims] * 4,
                output_core_dims=[[]],
                dask="parallelized",
                vectorize=True,
                output_dtypes=[float],
            )

        CGUST = CGUST.rename("CGUST").assign_attrs({
            "long_name": "Wake propagating speed",
            "units": "m/s",
        })
        if show_timer:
            end_time = timeit.time()
            print(f"CGUST... Done \t({end_time - start_time:.2f}s)")

        return CGUST
    except Exception:
        print(f"CGUST failed\n{traceback.format_exc()}")
        return None


def get_gust_width(
        dim_x: str,
        dim_y: str,
        GUST: xr.DataArray | int | float,
        verbose: bool = True,
    ):
    """
    Compute the mean minor-axis width [m] of labeled gust front objects
    for 2D or N-D fields (eager or Dask).

    Parameters
    ----------
    dim_x : str
        Name of the x dimension.

    dim_y : str
        Name of the y dimension.

    GUST : xr.DataArray or 0, shape (..., y, x)
        Labeled gust front mask.

    verbose : bool, default True
        If True print timing details.

    Returns
    -------
    dgust : xr.DataArray or None
        Mean gust front width [m] (NaN on empty timesteps; None if ``GUST == 0``).
    """
    util.check_dim_names([dim_x, dim_y], ["dim_x", "dim_y"])
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST", required_dims=[dim_y, dim_x])
    util.check_type(verbose, bool, "verbose")

    try:
        show_timer = util.should_log_time(verbose, GUST)
        if show_timer:
            start_time = timeit.time()
            print("dgust...", end="\r")

        if isinstance(GUST, (int, float)) and GUST == 0:
            return None

        dx = float(np.abs(GUST[dim_x].diff(dim_x)).mean())
        dy = float(np.abs(GUST[dim_y].diff(dim_y)).mean())
        pixel_scale = float(np.sqrt(dx * dy))

        GUST_c = util.ensure_core_dim_unchunked(GUST, [dim_y, dim_x])
        dgust = xr.apply_ufunc(
            lambda g: _gust_width_mean_2d(g, pixel_scale),
            GUST_c,
            input_core_dims=[[dim_y, dim_x]],
            output_core_dims=[[]],
            dask="parallelized",
            vectorize=True,
            output_dtypes=[float],
        )
        dgust = dgust.rename("dgust").assign_attrs({
            "long_name": "Average gust width",
            "units": "m",
        })

        if show_timer:
            end_time = timeit.time()
            print(f"dgust... Done \t({end_time - start_time:.2f}s)")

        return dgust
    except Exception:
        print(f"get_gust_width failed\n{traceback.format_exc()}")
        return None


def get_WGUST(
        dim_z: str,
        W: xr.DataArray,
        hcp: xr.DataArray | int | float,
        DENS: xr.DataArray | int | float,
        GUST: xr.DataArray | int | float,
        verbose: bool = True,
        plot: bool = False,
    ):
    """
    Compute mean and maximum upward vertical velocity ``W`` [m/s] above gust
    fronts adjacent to density currents at the mean ``hcp`` altitude.

    Works on both 3D (z, y, x) and N-D (..., z, y, x) fields (eager or Dask).

    Parameters
    ----------
    dim_z : str
        Name of the z dimension.

    W : xr.DataArray, shape (..., z, y, x)
        Vertical wind component [m/s].

    hcp : xr.DataArray or 0, shape (..., y, x)
        Cold pool height [m].

    DENS : xr.DataArray or 0, shape (..., y, x)
        Density current labeled mask.

    GUST : xr.DataArray or 0, shape (..., y, x)
        Gust front labeled mask.

    verbose : bool, default True
        If True print timing details.

    plot : bool, default False
        If True and ``W`` is a 3D eager DataArray, show diagnostic plots.

    Returns
    -------
    WGUSTmean : xr.DataArray
        Mean upward wind speed above GUST [m/s].

    WGUSTmax : xr.DataArray
        Maximum upward wind speed above GUST [m/s].
    """
    util.check_dim_names([dim_z], ["dim_z"])
    util.check_dataarray(W, "W", required_dims=[dim_z])
    if W.ndim < 3:
        raise ValueError("W must have at least 3 dimensions (z, y, x)")
    if not (isinstance(hcp, (int, float)) and hcp == 0):
        util.check_dataarray(hcp, "hcp")
    if not (isinstance(DENS, (int, float)) and DENS == 0):
        util.check_dataarray(DENS, "DENS")
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST")
    util.check_type(verbose, bool, "verbose")
    util.check_type(plot, bool, "plot")

    try:
        show_timer = util.should_log_time(verbose, W, hcp, DENS, GUST)
        if show_timer:
            start_time = timeit.time()
            print("WGUST...", end="\r")

        if isinstance(DENS, xr.DataArray):
            spatial_dims = [d for d in DENS.dims[-2:] if d in W.dims]
        elif isinstance(GUST, xr.DataArray):
            spatial_dims = [d for d in GUST.dims[-2:] if d in W.dims]
        else:
            spatial_dims = [d for d in W.dims if d != dim_z][-2:]

        zero_sel = {dim_z: 0, spatial_dims[0]: 0, spatial_dims[1]: 0}
        nan_out = xr.full_like(W.isel(zero_sel, drop=True), np.nan, dtype=float)

        if (
            (isinstance(DENS, (int, float)) and DENS == 0)
            or (isinstance(GUST, (int, float)) and GUST == 0)
            or (isinstance(hcp, (int, float)) and hcp == 0)
        ):
            WGUSTmean = nan_out.rename("WGUSTmean")
            WGUSTmax = nan_out.rename("WGUSTmax")
        else:
            GUSTifDENS = util.keep_touching_labels(
                GUST, DENS, dim_x=spatial_dims[-1], dim_y=spatial_dims[-2]
            ) > 0
            has_touch = GUSTifDENS.any(dim=spatial_dims)
            hcp_avg = hcp.where(DENS != 0).mean(dim=spatial_dims, skipna=True)
            z = W[dim_z]
            z_min = float(z.min().values)
            valid = has_touch & hcp_avg.notnull() & (hcp_avg >= z_min)
            z_i = z.where(z <= hcp_avg).fillna(-np.inf).argmax(dim=dim_z)

            # Vectorized z selection avoids xarray's vindex error when z_i is Dask-backed
            W_at_hcp = _select_z_by_index(dim_z, W, z_i)
            W_pos = W_at_hcp.where((W_at_hcp > 0) & GUSTifDENS)
            WGUSTmax = xr.where(valid, W_pos.max(dim=spatial_dims, skipna=True), np.nan).rename("WGUSTmax")
            WGUSTmean = xr.where(valid, W_pos.mean(dim=spatial_dims, skipna=True), np.nan).rename("WGUSTmean")

            if plot and W.ndim == 3 and not (util.is_dask(W) or util.is_dask(GUST) or util.is_dask(DENS)):
                gust_mask = GUST > 0
                dens_mask = DENS > 0
                GUST_ENV = gust_mask & ~dens_mask
                GUSTifDENS_ENV = GUSTifDENS & ~dens_mask
                WGUST_ENV = W_at_hcp.where(GUST_ENV).mean(skipna=True)
                WGUSTifDENS_ENV = W_at_hcp.where(GUSTifDENS_ENV).mean(skipna=True)

                hcp_scalar = float(hcp_avg.item())
                w_slice = W.sel({dim_z: hcp_scalar}, method="nearest")
                vmax = float(w_slice.max().item())
                vmin = -vmax
                w_units = str(W.attrs.get("units", "")).strip()

                fig, ax = plt.subplots(2, 2, figsize=(9, 8))
                (ax1, ax2, ax3, ax4) = (ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1])

                sc1 = ax1.pcolormesh(w_slice, cmap="seismic", vmin=vmin, vmax=vmax)
                fig.colorbar(sc1, ax=ax1, label=w_units)
                ax1.contour(gust_mask.values.astype(float), levels=[0.5], colors="green")
                ax1.contour(dens_mask.values.astype(float), levels=[0.5], colors="black")
                ax1.set_title(
                    f"DENS (black), GUST (green), WGUST : {W_at_hcp.where(GUST > 0).mean(skipna=True).item():.3f} m/s"
                )

                ax2.pcolormesh(w_slice, cmap="seismic", vmin=vmin, vmax=vmax)
                ax2.contour(GUST_ENV.values.astype(float), levels=[0.5], colors="green")
                ax2.set_title(f"GUST & ~DENS, WGUST : {WGUST_ENV.item():.3f} m/s")

                ax3.pcolormesh(w_slice, cmap="seismic", vmin=vmin, vmax=vmax)
                ax3.contour(GUSTifDENS.values.astype(float), levels=[0.5], colors="green")
                ax3.set_title(f"GUST if DENS, WGUST : {WGUSTmax.item():.3f} m/s")

                ax4.pcolormesh(w_slice, cmap="seismic", vmin=vmin, vmax=vmax)
                ax4.contour(GUSTifDENS_ENV.values.astype(float), levels=[0.5], colors="green")
                ax4.set_title(f"(GUST if DENS) & ~DENS, WGUST : {WGUSTifDENS_ENV.item():.3f} m/s")

                fig.suptitle(
                    f"average get_hcp(DENS): {hcp_scalar:.2f} m\nW at {z.isel({dim_z: int(z_i.item())}).item():.2f} m"
                )
                fig.tight_layout()
                plt.show()

        WGUSTmean.attrs = {
            "long_name": "Mean vertical wind speed above GUST",
            "units": "m/s",
        }
        WGUSTmax.attrs = {
            "long_name": "Maximum vertical wind speed above GUST",
            "units": "m/s",
        }

        if show_timer:
            end_time = timeit.time()
            print(f"WGUST... Done \t({end_time - start_time:.2f}s)")

        return WGUSTmean, WGUSTmax
    except Exception:
        print(f"WGUST failed\n{traceback.format_exc()}")
        return None, None


def get_vorticity(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        U: xr.DataArray,
        V: xr.DataArray,
        W: xr.DataArray,
        zmax: float = 2000,
        grid_staggered: bool = True,
        periodic: bool = True,
        verbose: bool = True,
    ):
    """
    Computes 3D vorticity components (vortx, vorty, vortz).
    
    Parameters
    ----------
    dim_x : str
        Name of X dimension

    dim_y : str
        Name of Y dimension

    dim_z : str
        Name of Z dimension

    U : xr.DataArray, shape(z, y, x)
        X wind component [m/s].

    V : xr.DataArray, shape(z, y, x)
        Y wind component [m/s].

    W : xr.DataArray, shape(z, y, x)
        Z wind component [m/s].

    zmax : float, default 2000
        Maximum altitude [m] up to which vorticity is computed.

    grid_staggered : bool, default True
        Set to True if winds are staggered on cell interfaces (C-grid).
        If True, W is projected from interfaces to midpoints along dim_z,
        and U, V to cell centers, before taking derivatives.

    periodic : bool, default True
        Set to True if periodic horizontal domain.
    
    verbose : bool, default True
        If True print details.

    Returns
    -------
    vortx : xr.DataArray, shape(z,y,x)
    
    vorty : xr.DataArray, shape(z,y,x)

    vortz : xr.DataArray, shape(z,y,x)
    """
    util.check_dim_names([dim_x, dim_y, dim_z], ["dim_x", "dim_y", "dim_z"])
    util.check_dataarray(U, "U")
    util.check_dataarray(V, "V")
    util.check_dataarray(W, "W")
    util.check_positive(zmax, "zmax")
    util.check_type(grid_staggered, bool, "grid_staggered")
    util.check_type(periodic, bool, "periodic")
    util.check_type(verbose, bool, "verbose")

    try:
        show_timer = util.should_log_time(verbose, U, V, W)
        if show_timer:
            start_time = timeit.time()
            print(f"vorticity...", end="\r")
        
        z = U[dim_z]
        zmax_clamped = min(float(zmax), float(z.max().values))
        zmax_i = util.find_nearest_index(z, zmax_clamped, dim=dim_z)
        U = U.isel({dim_z: slice(None, zmax_i + 1)})
        V = V.isel({dim_z: slice(None, zmax_i + 1)})
        W = W.isel({dim_z: slice(None, zmax_i + 1)})

        if grid_staggered:
            # W is on interface levels; project to cell midpoints along dim_z
            w_next = W.shift({dim_z: -1}).fillna(W.isel({dim_z: -1}))
            W = 0.5 * (W + w_next)
            # U is on x-faces, V is on y-faces; project to cell centers
            if periodic:
                U = 0.5 * (U + U.roll({dim_x: -1}, roll_coords=False))
                V = 0.5 * (V + V.roll({dim_y: -1}, roll_coords=False))
            else:
                u_next = U.shift({dim_x: -1}).fillna(U.isel({dim_x: -1}))
                v_next = V.shift({dim_y: -1}).fillna(V.isel({dim_y: -1}))
                U = 0.5 * (U + u_next)
                V = 0.5 * (V + v_next)

        dudy = util.safe_differentiate(U, dim_y)
        dudz = util.safe_differentiate(U, dim_z)
        dvdx = util.safe_differentiate(V, dim_x)
        dvdz = util.safe_differentiate(V, dim_z)
        dwdx = util.safe_differentiate(W, dim_x)
        dwdy = util.safe_differentiate(W, dim_y)

        vortx = dwdy - dvdz
        vorty = dudz - dwdx
        vortz = dvdx - dudy

        vortx = vortx.rename("vortx")
        vorty = vorty.rename("vorty")
        vortz = vortz.rename("vortz")
        vortx.attrs = {
            "long_name" : "X vorticity component",
            "units" : "/s"
        }
        vorty.attrs = {
            "long_name" : "Y vorticity component",
            "units" : "/s"
        }
        vortz.attrs = {
            "long_name" : "Z vorticity component",
            "units" : "/s"
        }
        if show_timer:
            end_time = timeit.time()
            print(f"vorticity... Done "+
                f"\t({end_time - start_time:.2f}s)")
        
        return vortx, vorty, vortz
    except Exception:
        print(f"vorticity failed\n{traceback.format_exc()}")
        return None, None, None
    
##############################################################################
#                                 ALGORITHM
##############################################################################
def launch_algorithm(
    dim_x: str,
    dim_y: str,
    dim_z: str,
    T: xr.DataArray,
    P: xr.DataArray,
    U: xr.DataArray,
    V: xr.DataArray,
    QV: xr.DataArray,
    U_anomaly: xr.DataArray | None = None,
    P0: float = 1e5,
    Rd: float = 287,
    Cp: float = 1006,
    zmax_hmix: float = 5e3,
    threshold_hmix: float = 0.2,
    zmax_hcp: float = 0,
    hadv_thetavmix_threshold: float = 1e-3,
    gust_percentile: float = 0.25,
    cp_hmix_threshold: float = 400,
    merge: bool = True,
    periodic: bool = False,
    grid_staggered: bool = True,
    xgrid_position: str = "edge",
    ygrid_position: str = "edge",
    zgrid_position: str = "midpoint",
    interpolate: bool = True,
    filter_hcp: bool = True,
    verbose: bool = True,
    plot: bool = False,
    persist_inputs: bool = False,
    ):
    """
    Cold Pool detection algorithm (based on Rochetin et al., 2021).
    Detects cold pools, gust fronts, density currents, and their environmental state
    across 3D (z, y, x) or N-D (e.g. time, z, y, x) eager or Dask-backed fields.

    Parameters
    ----------
    dim_x : str
        Name of the x dimension.

    dim_y : str
        Name of the y dimension.

    dim_z : str
        Name of the z dimension.

    T : xr.DataArray, shape (..., z, y, x)
        Temperature [K].

    P : xr.DataArray, shape (..., z) or (..., z, y, x)
        Pressure [Pa].

    U : xr.DataArray, shape (..., z, y, x)
        Zonal wind component [m/s].

    V : xr.DataArray, shape (..., z, y, x)
        Meridional wind component [m/s].

    QV : xr.DataArray, shape (..., z, y, x)
        Water vapor mixing ratio [kg/kg].

    U_anomaly : xr.DataArray, shape (..., z, y, x), optional
        Zonal wind component anomaly [m/s] used for mixed-layer wind advection.

    P0 : float, default = 1e5
        Reference pressure [Pa].

    Rd : float, default = 287
        Dry air gas constant [J/kg/K].

    Cp : float, default = 1006
        Dry air specific heat capacity [J/kg/K].

    zmax_hmix : float, default = 5e3
        Maximum altitude to search for hmix [m].

    threshold_hmix : float, default = 0.2
        Threshold above minimum of virtual potential temperature [K] to define hmix.

    zmax_hcp : float, default = 0
        Maximum altitude to search for hcp [m].

    hadv_thetavmix_threshold : float, default = 1e-3
        Threshold to detect gusts as ``hadv_thetavmix > hadv_thetavmix_threshold`` [K/s].

    gust_percentile : float, default = 0.25
        Quantile on ``theta_v_mix`` inside GUST used to detect cold pools.

    cp_hmix_threshold : float, default = 400
        Threshold on hmix to detect ``COLD_byhmix`` [m].

    merge : bool, default = True
        Set to True to merge adjacent gust front objects.

    periodic : bool, default = False
        Set to True if horizontal domain is periodic.

    grid_staggered : bool, default = True
        Set to True if winds are staggered on cell interfaces (C-grid).

    xgrid_position : str, default = "edge"
        Grid position for x ('edge' or 'midpoint').

    ygrid_position : str, default = "edge"
        Grid position for y ('edge' or 'midpoint').

    zgrid_position : str, default = "midpoint"
        Vertical grid position ('midpoint' or 'edge').

    interpolate : bool, default = True
        Set to True to vertically interpolate hmix, theta_v_mix, U/Vmix, and hcp.

    filter_hcp : bool, default = True
        Set to True to also compute and include ``DENS_filtered`` (keeping only DENS objects
        where mean ``(hcp - hmix) > mean(hmix)``), while leaving ``DENS`` unfiltered.

    verbose : bool, default = True
        If True print details.

    plot : bool, default = False
        If True and inputs are 2D horizontally (single timestep, eager), plot gust diagnostics.

    persist_inputs : bool, default = False
        If True and inputs are Dask-backed (e.g. remote Zarr), persist raw inputs once
        across Dask workers before deriving diagnostic fields.

    Returns
    -------
    ds : xr.Dataset
        Dataset containing all cold pool algorithm diagnostics.
    """
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"))
    util.check_dataarray(T, "T", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(P, "P", required_dims=[dim_z])
    util.check_dataarray(U, "U", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(V, "V", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(QV, "QV", required_dims=[dim_z, dim_y, dim_x])
    if U_anomaly is not None:
        util.check_dataarray(U_anomaly, "U_anomaly", required_dims=[dim_z, dim_y, dim_x])
    util.check_positive(P0=P0, Rd=Rd, Cp=Cp)
    util.check_type(zmax_hmix, (int, float), "zmax_hmix")
    util.check_type(threshold_hmix, (int, float), "threshold_hmix")
    util.check_type(zmax_hcp, (int, float), "zmax_hcp")
    util.check_type(hadv_thetavmix_threshold, (int, float), "hadv_thetavmix_threshold")
    util.check_range(gust_percentile, "gust_percentile", 0.0, 1.0)
    util.check_positive(cp_hmix_threshold=cp_hmix_threshold)
    util.check_option(xgrid_position, "xgrid_position", ["edge", "midpoint"])
    util.check_option(ygrid_position, "ygrid_position", ["edge", "midpoint"])
    util.check_option(zgrid_position, "zgrid_position", ["edge", "midpoint"])
    util.check_type(merge, bool, "merge")
    util.check_type(periodic, bool, "periodic")
    util.check_type(grid_staggered, bool, "grid_staggered")
    util.check_type(interpolate, bool, "interpolate")
    util.check_type(filter_hcp, bool, "filter_hcp")
    util.check_type(verbose, bool, "verbose")
    util.check_type(plot, bool, "plot")
    util.check_type(persist_inputs, bool, "persist_inputs")

    show_timer = util.should_log_time(verbose, T, P, U, V, QV, U_anomaly)
    if show_timer:
        start_time = timeit.time()

    if persist_inputs:
        to_persist = [
            a for a in (T, P, U, V, QV, U_anomaly)
            if isinstance(a, xr.DataArray) and util.is_dask(a)
        ]
        if to_persist:
            persisted = dict(zip(map(id, to_persist), dask.persist(*to_persist)))
            T = persisted.get(id(T), T)
            P = persisted.get(id(P), P)
            U = persisted.get(id(U), U)
            V = persisted.get(id(V), V)
            QV = persisted.get(id(QV), QV)
            if U_anomaly is not None:
                U_anomaly = persisted.get(id(U_anomaly), U_anomaly)

    U_for_mix = U_anomaly if U_anomaly is not None else U

    rho = get_density(
        T=T,
        P=P,
        Rd=Rd,
        verbose=verbose,
    )
    theta = get_potential_temperature(
        T=T,
        P=P,
        P0=P0,
        Rd=Rd,
        Cp=Cp,
        verbose=verbose,
    )
    theta_v = get_virtual_potential_temperature(
        QV=QV,
        theta=theta,
        verbose=verbose,
    )
    theta_v_tilde = get_theta_v_tilde(
        dim_z=dim_z,
        rho=rho,
        theta_v=theta_v,
        zmax=zmax_hmix,
        zgrid_position=zgrid_position,
        verbose=verbose,
    )
    hmix = get_hmix(
        dim_z=dim_z,
        theta_v=theta_v,
        theta_v_tilde=theta_v_tilde,
        threshold_hmix=threshold_hmix,
        zmax=zmax_hmix,
        interpolate=interpolate,
        verbose=verbose,
    )
    Umix, Vmix = get_UV_mix(
        dim_z=dim_z,
        U=U_for_mix,
        V=V,
        rho=rho,
        hmix=hmix,
        interpolate=interpolate,
        zgrid_position=zgrid_position,
        verbose=verbose,
    )
    U_at_hmix, V_at_hmix = get_UV_at_hmix(
        dim_z=dim_z,
        hmix=hmix,
        U=U_for_mix,
        V=V,
        interpolate=interpolate,
        verbose=verbose,
    )
    theta_v_mix = get_theta_v_mix(
        dim_z=dim_z,
        hmix=hmix,
        theta_v_tilde=theta_v_tilde,
        interpolate=interpolate,
        verbose=verbose,
    )
    h_adv = get_hadv_thetavmix(
        dim_x=dim_x,
        dim_y=dim_y,
        Umix=Umix,
        Vmix=Vmix,
        theta_v_mix=theta_v_mix,
        periodic=periodic,
        grid_staggered=grid_staggered,
        test=False,
        verbose=verbose,
    )
    divUV, divUV_mix = get_divUV_mix(
        dim_x=dim_x,
        dim_y=dim_y,
        dim_z=dim_z,
        U=U,
        V=V,
        rho=rho,
        hmix=hmix,
        interpolate=interpolate,
        periodic=periodic,
        grid_staggered=grid_staggered,
        zgrid_position=zgrid_position,
        verbose=verbose,
    )
    (GUST, nGUST, dGUST, sGUSTtot, sGUSTavg, sGUSTstd) = get_GUST(
        dim_x=dim_x,
        dim_y=dim_y,
        hadv_thetavmix=h_adv,
        hadv_thetavmix_threshold=hadv_thetavmix_threshold,
        merge=merge,
        periodic=periodic,
        xgrid_position=xgrid_position,
        ygrid_position=ygrid_position,
        verbose=verbose,
        plot=plot,
    )
    ENV = get_ENV(
        dim_x=dim_x,
        dim_y=dim_y,
        GUST=GUST,
        theta_v_mix=theta_v_mix,
        gust_percentile=gust_percentile,
        verbose=verbose,
    )
    (COLD, nCOLD, dCOLD, sCOLDtot, sCOLDavg, sCOLDstd) = get_COLD(
        dim_x=dim_x,
        dim_y=dim_y,
        GUST=GUST,
        theta_v_mix=theta_v_mix,
        gust_percentile=gust_percentile,
        periodic=periodic,
        xgrid_position=xgrid_position,
        ygrid_position=ygrid_position,
        verbose=verbose,
    )
    COLD_byhmix = get_COLD_byhmix(
        dim_x=dim_x,
        dim_y=dim_y,
        hmix=hmix,
        hmix_threshold=cp_hmix_threshold,
        periodic=periodic,
        verbose=verbose,
    )
    hcp = get_hcp(
        dim_x=dim_x,
        dim_y=dim_y,
        dim_z=dim_z,
        hmix=hmix,
        theta_v=theta_v,
        theta_v_mix=theta_v_mix,
        ENV=ENV,
        COLD=COLD,
        zmax=zmax_hcp,
        interpolate=interpolate,
        verbose=verbose,
    )
    dens_res = get_DENS(
        dim_x=dim_x,
        dim_y=dim_y,
        GUST=GUST,
        COLD=COLD,
        hmix=hmix,
        hcp=hcp,
        filter_hcp=filter_hcp,
        periodic=periodic,
        xgrid_position=xgrid_position,
        ygrid_position=ygrid_position,
        verbose=verbose,
    )
    if filter_hcp:
        (DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd, DENS_filtered) = dens_res
    else:
        (DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd) = dens_res
        DENS_filtered = None
    OUT = get_OUT(
        dim_x=dim_x,
        dim_y=dim_y,
        GUST=GUST,
        theta_v_mix=theta_v_mix,
        verbose=verbose,
    )

    if isinstance(hcp, xr.DataArray) and isinstance(hmix, xr.DataArray):
        dstrat = (hcp - hmix).rename("dstrat").assign_attrs({
            "long_name": "Stratified layer depth",
            "units": "m",
        })
    else:
        dstrat = None

    vars_to_merge = [
        rho, theta, theta_v, theta_v_tilde, hmix, Umix, Vmix,
        U_at_hmix, V_at_hmix, theta_v_mix, h_adv, divUV, divUV_mix,
        GUST, nGUST, dGUST, sGUSTtot, sGUSTavg, sGUSTstd,
        ENV, COLD, COLD_byhmix, nCOLD, dCOLD, sCOLDtot, sCOLDavg, sCOLDstd,
        hcp, dstrat, OUT, DENS, DENS_filtered, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd,
    ]
    dataset = xr.merge(
        [v for v in vars_to_merge if isinstance(v, (xr.DataArray, xr.Dataset))],
        join="outer",
    )

    if show_timer:
        end_time = timeit.time()
        print(f"Total time: ({end_time - start_time:.2f}s)")

    return dataset


def launch_algorithm_2D(
    dim_x: str,
    dim_y: str,
    theta_v_mix: xr.DataArray,
    Umix: xr.DataArray,
    Vmix: xr.DataArray,
    hmix: xr.DataArray,
    hcp: xr.DataArray | None = None,
    hadv_thetavmix_threshold: float = 1e-3,
    gust_percentile: float = 0.25,
    cp_hmix_threshold: float = 400,
    merge: bool = True,
    periodic: bool = False,
    grid_staggered: bool = True,
    xgrid_position: str = "edge",
    ygrid_position: str = "edge",
    filter_hcp: bool = True,
    verbose: bool = True,
    plot: bool = False,
    persist_inputs: bool = False,
    ):
    """
    Cold Pool algorithm using precomputed mixed-layer 2D or N-D fields
    (e.g. ``(y, x)`` or ``(time, y, x)``, eager or Dask).

    Computes horizontal advection of virtual potential temperature from ``Umix``,
    ``Vmix``, and ``theta_v_mix``, then detects cold pools, gust fronts, and
    density currents without requiring 3D atmospheric columns.

    Parameters
    ----------
    dim_x : str
        Name of the x dimension.

    dim_y : str
        Name of the y dimension.

    theta_v_mix : xr.DataArray, shape (..., y, x)
        Virtual potential temperature in the mixed layer [K].

    Umix : xr.DataArray, shape (..., y, x)
        Mixed-layer zonal wind component [m/s].

    Vmix : xr.DataArray, shape (..., y, x)
        Mixed-layer meridional wind component [m/s].

    hmix : xr.DataArray, shape (..., y, x)
        Mixed-layer height [m], used to detect COLD_byhmix (and filter DENS when ``hcp`` is given).

    hcp : xr.DataArray, shape (..., y, x), optional
        Cold pool height [m]. If provided with ``filter_hcp=True``, ``DENS_filtered`` is
        also returned with objects filtered where object-mean ``(hcp - hmix) <= mean(hmix)``.

    hadv_thetavmix_threshold : float, default = 1e-3
        Threshold to detect gusts as ``h_adv > hadv_thetavmix_threshold`` [K/s].

    gust_percentile : float, default = 0.25
        Quantile on ``theta_v_mix`` inside GUST used to detect cold pools.

    cp_hmix_threshold : float, default = 400
        Threshold on hmix to detect ``COLD_byhmix`` [m].

    merge : bool, default = True
        Set to True to merge adjacent gust front objects.

    periodic : bool, default = False
        Set to True if horizontal domain is periodic.

    grid_staggered : bool, default = True
        Set to True if winds are staggered on cell interfaces (C-grid).

    xgrid_position : str, default = "edge"
        Grid position for x ('edge' or 'midpoint').

    ygrid_position : str, default = "edge"
        Grid position for y ('edge' or 'midpoint').

    filter_hcp : bool, default = True
        Set to True to also compute and include ``DENS_filtered`` by ``dstrat > hmix`` when ``hcp`` is provided.

    verbose : bool, default = True
        If True print details.

    plot : bool, default = False
        If True and inputs are 2D eager arrays, plot gust detection diagnostics.

    persist_inputs : bool, default = False
        If True and inputs are Dask-backed, persist raw inputs once before running.

    Returns
    -------
    ds : xr.Dataset
        Dataset containing all 2D/N-D cold pool diagnostic variables.
    """
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"))
    util.check_dataarray(theta_v_mix, "theta_v_mix", required_dims=[dim_y, dim_x])
    util.check_dataarray(Umix, "Umix", required_dims=[dim_y, dim_x])
    util.check_dataarray(Vmix, "Vmix", required_dims=[dim_y, dim_x])
    util.check_dataarray(hmix, "hmix", required_dims=[dim_y, dim_x])
    if hcp is not None:
        util.check_dataarray(hcp, "hcp", required_dims=[dim_y, dim_x])
    util.check_type(hadv_thetavmix_threshold, (int, float), "hadv_thetavmix_threshold")
    util.check_range(gust_percentile, "gust_percentile", 0.0, 1.0)
    util.check_positive(cp_hmix_threshold=cp_hmix_threshold)
    util.check_option(xgrid_position, ["edge", "midpoint"], "xgrid_position")
    util.check_option(ygrid_position, ["edge", "midpoint"], "ygrid_position")
    util.check_type(merge, bool, "merge")
    util.check_type(periodic, bool, "periodic")
    util.check_type(grid_staggered, bool, "grid_staggered")
    util.check_type(filter_hcp, bool, "filter_hcp")
    util.check_type(verbose, bool, "verbose")
    util.check_type(plot, bool, "plot")
    util.check_type(persist_inputs, bool, "persist_inputs")

    if isinstance(hmix, xr.DataArray) and hmix.name is None:
        hmix = hmix.rename("hmix")
    if isinstance(theta_v_mix, xr.DataArray) and theta_v_mix.name is None:
        theta_v_mix = theta_v_mix.rename("theta_v_mix")
    if isinstance(Umix, xr.DataArray) and Umix.name is None:
        Umix = Umix.rename("Umix")
    if isinstance(Vmix, xr.DataArray) and Vmix.name is None:
        Vmix = Vmix.rename("Vmix")
    if isinstance(hcp, xr.DataArray) and hcp.name is None:
        hcp = hcp.rename("hcp")

    show_timer = util.should_log_time(verbose, theta_v_mix, Umix, Vmix, hmix, hcp)
    if show_timer:
        start_time = timeit.time()

    if persist_inputs:
        to_persist = [
            a for a in (theta_v_mix, Umix, Vmix, hmix, hcp)
            if isinstance(a, xr.DataArray) and util.is_dask(a)
        ]
        if to_persist:
            persisted = dict(zip(map(id, to_persist), dask.persist(*to_persist)))
            theta_v_mix = persisted.get(id(theta_v_mix), theta_v_mix)
            Umix = persisted.get(id(Umix), Umix)
            Vmix = persisted.get(id(Vmix), Vmix)
            hmix = persisted.get(id(hmix), hmix)
            if hcp is not None:
                hcp = persisted.get(id(hcp), hcp)

    h_adv = get_hadv_thetavmix(
        dim_x=dim_x,
        dim_y=dim_y,
        Umix=Umix,
        Vmix=Vmix,
        theta_v_mix=theta_v_mix,
        periodic=periodic,
        grid_staggered=grid_staggered,
        test=False,
        verbose=verbose,
    )
    (GUST, nGUST, dGUST, sGUSTtot, sGUSTavg, sGUSTstd) = get_GUST(
        dim_x=dim_x,
        dim_y=dim_y,
        hadv_thetavmix=h_adv,
        hadv_thetavmix_threshold=hadv_thetavmix_threshold,
        merge=merge,
        periodic=periodic,
        xgrid_position=xgrid_position,
        ygrid_position=ygrid_position,
        verbose=verbose,
        plot=plot,
    )
    ENV = get_ENV(
        dim_x=dim_x,
        dim_y=dim_y,
        GUST=GUST,
        theta_v_mix=theta_v_mix,
        gust_percentile=gust_percentile,
        verbose=verbose,
    )
    (COLD, nCOLD, dCOLD, sCOLDtot, sCOLDavg, sCOLDstd) = get_COLD(
        dim_x=dim_x,
        dim_y=dim_y,
        GUST=GUST,
        theta_v_mix=theta_v_mix,
        gust_percentile=gust_percentile,
        periodic=periodic,
        xgrid_position=xgrid_position,
        ygrid_position=ygrid_position,
        verbose=verbose,
    )
    COLD_byhmix = get_COLD_byhmix(
        dim_x=dim_x,
        dim_y=dim_y,
        hmix=hmix,
        hmix_threshold=cp_hmix_threshold,
        periodic=periodic,
        verbose=verbose,
    )

    should_filter_hcp = filter_hcp and (hcp is not None)
    dens_res = get_DENS(
        dim_x=dim_x,
        dim_y=dim_y,
        GUST=GUST,
        COLD=COLD,
        hmix=hmix,
        hcp=hcp,
        filter_hcp=should_filter_hcp,
        periodic=periodic,
        xgrid_position=xgrid_position,
        ygrid_position=ygrid_position,
        verbose=verbose,
    )
    if should_filter_hcp:
        (DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd, DENS_filtered) = dens_res
    else:
        (DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd) = dens_res
        DENS_filtered = None

    if isinstance(hcp, xr.DataArray):
        dstrat = (hcp - hmix).rename("dstrat").assign_attrs({
            "long_name": "Stratified layer depth",
            "units": "m",
        })
    else:
        dstrat = None

    OUT = get_OUT(
        dim_x=dim_x,
        dim_y=dim_y,
        GUST=GUST,
        theta_v_mix=theta_v_mix,
        verbose=verbose,
    )

    vars_to_merge = [
        hmix, Umix, Vmix, theta_v_mix, h_adv,
        GUST, nGUST, dGUST, sGUSTtot, sGUSTavg, sGUSTstd,
        ENV, COLD, COLD_byhmix, nCOLD, dCOLD, sCOLDtot, sCOLDavg, sCOLDstd,
        hcp, dstrat, OUT, DENS, DENS_filtered, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd,
    ]
    dataset = xr.merge(
        [v for v in vars_to_merge if isinstance(v, (xr.DataArray, xr.Dataset))],
        join="outer",
    )

    if show_timer:
        end_time = timeit.time()
        print(f"Total time: ({end_time - start_time:.2f}s)")

    return dataset


def get_fields(
    dim_x: str,
    dim_y: str,
    dim_z: str,
    P: xr.DataArray,
    U: xr.DataArray,
    V: xr.DataArray,
    W: xr.DataArray,
    theta_v: xr.DataArray,
    hcp: xr.DataArray,
    GUST: xr.DataArray,
    DENS: xr.DataArray,
    g: float = 9.81,
    Pmin_steer: float = 60000,
    Pmax_steer: float = 90000,
    zmax_vort: float = 2000,
    interpolate: bool = True,
    zgrid_position: str = "midpoint",
    grid_staggered: bool = True,
    periodic: bool = True,
    verbose: bool = True,
    ):
    """
    Compute secondary fields linked to cold pool detection across 3D (z, y, x)
    or N-D (e.g. time, z, y, x) eager or Dask-backed datasets.

    Parameters
    ----------
    dim_x : str
        Name of the x dimension.

    dim_y : str
        Name of the y dimension.

    dim_z : str
        Name of the z dimension.

    P : xr.DataArray, shape (..., z) or (..., z, y, x)
        Pressure [Pa].

    U : xr.DataArray, shape (..., z, y, x)
        X wind component [m/s].

    V : xr.DataArray, shape (..., z, y, x)
        Y wind component [m/s].

    W : xr.DataArray, shape (..., z, y, x)
        Z wind component [m/s].

    theta_v : xr.DataArray, shape (..., z, y, x)
        Virtual potential temperature [K].

    hcp : xr.DataArray or 0, shape (..., y, x)
        Cold pool height [m].

    GUST : xr.DataArray or 0, shape (..., y, x)
        Gust front mask.

    DENS : xr.DataArray or 0, shape (..., y, x)
        Density current mask.

    g : float, default = 9.81
        Gravitational acceleration [m/s2].

    Pmin_steer : float, default 60000
        Steering level upper pressure boundary [Pa].

    Pmax_steer : float, default 90000
        Steering level lower pressure boundary [Pa].

    zmax_vort : float, default 2000
        Maximum altitude [m] up to which vorticity is computed.

    interpolate : bool, default = True
        Set to True to interpolate vertical profiles.

    zgrid_position : str, default "midpoint"
        Vertical grid position ('midpoint' or 'edge').

    grid_staggered : bool, default True
        Set to True if winds are staggered on cell interfaces (C-grid).

    periodic : bool, default True
        Set to True if horizontal domain is periodic.

    verbose : bool, default True
        If True print details.

    Returns
    -------
    ds : xr.Dataset
        Dataset containing derived cold pool variables.
    """
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"))
    util.check_dataarray(P, "P", required_dims=[dim_z])
    util.check_dataarray(U, "U", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(V, "V", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(W, "W", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(theta_v, "theta_v", required_dims=[dim_z, dim_y, dim_x])
    if not (isinstance(hcp, (int, float)) and hcp == 0):
        util.check_dataarray(hcp, "hcp", required_dims=[dim_y, dim_x])
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST", required_dims=[dim_y, dim_x])
    if not (isinstance(DENS, (int, float)) and DENS == 0):
        util.check_dataarray(DENS, "DENS", required_dims=[dim_y, dim_x])
    util.check_positive(g=g, zmax_vort=zmax_vort)
    util.check_positive(Pmin_steer=Pmin_steer, Pmax_steer=Pmax_steer)
    if Pmin_steer >= Pmax_steer:
        raise ValueError(f"Pmin_steer ({Pmin_steer}) must be less than Pmax_steer ({Pmax_steer}).")
    util.check_type(interpolate, bool, "interpolate")
    util.check_option(zgrid_position, "zgrid_position", ["edge", "midpoint"])
    util.check_type(grid_staggered, bool, "grid_staggered")
    util.check_type(periodic, bool, "periodic")
    util.check_type(verbose, bool, "verbose")

    show_timer = util.should_log_time(verbose, P, U, V, W, theta_v, hcp, GUST, DENS)
    if show_timer:
        start_time = timeit.time()

    if isinstance(hcp, xr.DataArray) and not (isinstance(DENS, (int, float)) and DENS == 0):
        hcp_wape = hcp.where(DENS != 0).mean(dim=[dim_y, dim_x])
    elif isinstance(DENS, (int, float)) and DENS == 0:
        hcp_wape = 0
    else:
        hcp_wape = hcp

    WAPE_val = get_WAPE(
        dim_x=dim_x,
        dim_y=dim_y,
        dim_z=dim_z,
        theta_v=theta_v,
        DENS=DENS,
        hcp=hcp_wape,
        g=g,
        interpolate=interpolate,
        zgrid_position=zgrid_position,
        verbose=verbose,
    )
    Cstar_val = get_Cstar(
        WAPE=WAPE_val,
        verbose=verbose,
    )
    CGUST = get_CGUST(
        U=U.isel({dim_z: 0}),
        V=V.isel({dim_z: 0}),
        DENS=DENS,
        GUST=GUST,
        dim_x=dim_x,
        dim_y=dim_y,
        verbose=verbose,
    )
    Uscl, Vscl = get_UVscl(
        dim_x=dim_x,
        dim_y=dim_y,
        dim_z=dim_z,
        U=U,
        V=V,
        hcp=hcp,
        DENS=DENS,
        zgrid_position=zgrid_position,
        verbose=verbose,
    )
    Usteer, Vsteer = get_UVsteer(
        dim_x=dim_x,
        dim_y=dim_y,
        dim_z=dim_z,
        P=P,
        U=U,
        V=V,
        Pmin=Pmin_steer,
        Pmax=Pmax_steer,
        zgrid_position=zgrid_position,
        verbose=verbose,
    )
    WGUSTmean, WGUSTmax = get_WGUST(
        dim_z=dim_z,
        W=W,
        hcp=hcp,
        DENS=DENS,
        GUST=GUST,
        verbose=verbose,
    )
    dgust = get_gust_width(
        dim_x=dim_x,
        dim_y=dim_y,
        GUST=GUST,
        verbose=verbose,
    )
    vortx, vorty, vortz = get_vorticity(
        dim_x=dim_x,
        dim_y=dim_y,
        dim_z=dim_z,
        U=U,
        V=V,
        W=W,
        zmax=zmax_vort,
        grid_staggered=grid_staggered,
        periodic=periodic,
        verbose=verbose,
    )
    vars_to_merge = [
        WAPE_val, Cstar_val, CGUST, Uscl, Vscl,
        Usteer, Vsteer,
        WGUSTmean, WGUSTmax, dgust,
        vortx, vorty, vortz,
    ]
    dataset = xr.merge(
        [v for v in vars_to_merge if isinstance(v, (xr.DataArray, xr.Dataset))],
        join="outer",
    )

    if show_timer:
        end_time = timeit.time()
        print(f"Total time: ({end_time - start_time:.2f}s)")

    return dataset
