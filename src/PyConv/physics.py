import time
import traceback
from math import gamma
import numpy as np
import xarray as xr
import numba as nb
from PyConv import util


def density(T: xr.DataArray, 
            P: xr.DataArray,
            Rd = 287,
            verbose=True):
    """
    Computes volumic mass [kg/m3] as a function of Pressure [Pa] and Temperature [K] 
    for dry air (ideal gas)
    
    Parameters
    ----------
    T : xr.DataArray
    Temperature [K].
    
    P : xr.DataArray
        Pressure [Pa].
    
    Rd : float
        Dry air specific constant [J/K/kg]
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    rho : xr.DataArray
        Density [kg/m3]
    """
    util.check_dataarray(T, "T")
    util.check_dataarray(P, "P")
    util.check_positive(Rd, "Rd")
    try:
        show_timer = util.should_log_time(verbose, T, P)
        if show_timer:
            start_time = time.time()
            print("Density...", end="\r")
        
        rho = P / (Rd * T)
        rho.attrs = {
            "long_name": "Dry air volumic mass",
            "units": "kg/m3",
        }
        rho = rho.rename("rho")
        if show_timer:
            end_time = time.time()
            print("Density... Done"+
                  f"\t({end_time - start_time:.2f}s)")
        
        return rho
    except Exception:
        print(f"density failed\n{traceback.format_exc()}")
        return
        

def precipitable_water(dim_z: str | None = None,
                       QV: xr.DataArray = None,
                       rho: xr.DataArray = None,
                       zgrid_position: str = "midpoint",
                       verbose = True,
                       z: xr.DataArray | str | None = None):
    """
    Computes PW [kg/m2 or mm] at each location based on the variable "QV" [kg water/kg air]
    and air density [kg/m3] (Source : SAM).
    
    Parameters
    ----------
    dim_z : str, optional
        Name of the z dimension. Can be inferred from z if z is provided.
    
    QV : xr.DataArray
        Water Vapor mixing ratio [kg/kg].

    rho : xr.DataArray
        Density [kg/m3].

    zgrid_position : str, default "midpoint"
        "midpoint" if z represents cell centers; "edge" if z represents cell interfaces.

    verbose : bool, optional
        If True print details.

    z : xr.DataArray or str, optional
        Coordinate DataArray or dimension name for z.
    
    Returns
    -------
    PW : xr.DataArray
        Precipitable water.
    """
    if dim_z is None:
        if z is not None:
            if isinstance(z, xr.DataArray):
                dim_z = z.dims[0] if len(z.dims) > 0 else (z.name or "z")
            else:
                dim_z = str(z)
        else:
            dim_z = "z"

    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(QV, "QV", required_dims=[dim_z])
    util.check_dataarray(rho, "rho", required_dims=[dim_z])
    util.check_option(zgrid_position, ("midpoint", "edge"), "zgrid_position")
    try:
        show_timer = util.should_log_time(verbose, QV, rho, z)
        if show_timer:
            start_time = time.time()
            print(f"Precipitable Water...", end="\r")
        
        # Get dz, rho & mixed ratio of interest
        if isinstance(z, xr.DataArray):
            z_coord = z
        elif dim_z in QV.coords or dim_z in QV.dims:
            z_coord = QV[dim_z]
        else:
            raise ValueError(f"Coordinate '{dim_z}' not found in QV coordinates.")
        dz = util.dz(z_coord, zgrid_position=zgrid_position)
        # sum through colomn "z" = integral through "z"
        PW = (QV * rho * dz).sum(dim=dim_z)
        
        PW.attrs = {
            "long_name" : "Precipitable Water",
            "units" : "kg/m2 or mm",
            }
        PW = PW.rename("PW")
        
        if show_timer:
            end_time = time.time()
            print(f"Precipitable Water... Done \t({end_time - start_time:.2f}s)")
        
        return PW
    except Exception:
        print(f"precipitable_water failed\n{traceback.format_exc()}")
        return


def sigma_PW(PW: xr.DataArray,
              dim_x: str,
              dim_y: str,
              verbose = True):
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"))
    util.check_dataarray(PW, "PW", required_dims=[dim_x, dim_y])
    try:
        show_timer = util.should_log_time(verbose, PW)
        if show_timer:
            start_time = time.time()
            print(f"Precipitable Water Standard Deviation...", end="\r")
        
        sigma = PW.std(dim=[dim_x, dim_y])

        sigma.attrs = {
                "long_name" : "Precipitable Water Standard Deviation",
                "units" : "kg/m2 or mm",
                }
        sigma = sigma.rename("sigma_PW")

        if show_timer:
            end_time = time.time()
            print(f"Precipitable Water Standard Deviation... Done \t({end_time - start_time:.2f}s)")

        return sigma
    except Exception:
        print(f"sigma_PW failed\n{traceback.format_exc()}")
        return


def liquid_water_path(dim_z: str,
                      QC: xr.DataArray,
                      rho: xr.DataArray, 
                      zgrid_position: str = "midpoint",
                      verbose = True):
    """
    Computes LWP [kg/m2 or mm] at each location based on the variable "QC" [kg water/kg air]
    and air density [kg/m3].
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.
    
    QC : xr.DataArray
        Cloud Water mixing ratio [kg/kg].
    
    rho : xr.DataArray
        Density [kg/m3].

    zgrid_position : str, default "midpoint"
        "midpoint" if z represents cell centers; "edge" if z represents cell interfaces.

    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    LWP : xr.DataArray
        Liquid water path.
    """
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(QC, "QC", required_dims=[dim_z])
    util.check_dataarray(rho, "rho", required_dims=[dim_z])
    util.check_option(zgrid_position, ("midpoint", "edge"), "zgrid_position")
    try:
        show_timer = util.should_log_time(verbose, QC, rho)
        if show_timer:
            start_time = time.time()
            print(f"Liquid Water Path...", end="\r")
        
        # Get dz, rho & mixed ratio of interest
        z = QC[dim_z]
        dz = util.dz(z, zgrid_position=zgrid_position)
        # sum through colomn "z" = integral through "z"
        LWP = (QC * rho * dz).sum(dim=dim_z)
        
        LWP.attrs = {
            "long_name" : "Liquid Water Path",
            "units" : "kg/m2 or mm",
            }
        LWP = LWP.rename("LWP")
        if show_timer:
            end_time = time.time()
            print(f"Liquid Water Path... Done \t({end_time - start_time:.2f}s)")
        
        return LWP
    except Exception:
        print(f"liquid_water_path failed\n{traceback.format_exc()}")
        return


def ice_water_path(dim_z: str,
                    QI: xr.DataArray, 
                    rho: xr.DataArray,
                    zgrid_position: str = "midpoint",
                    verbose = True):
    """
    Computes IWP [kg/m2 or mm] at each location based on the variable "QI" [kg water/kg air]
    and air density [kg/m3].
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.
        
    QI : xr.DataArray
        Cloud Ice Water mixing ratio [kg/kg].
    
    rho : xr.DataArray
        Density [kg/m3]

    zgrid_position : str, default "midpoint"
        "midpoint" if z represents cell centers; "edge" if z represents cell interfaces.

    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    IWP : xr.DataArray
        Ice water path.
    """
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(QI, "QI", required_dims=[dim_z])
    util.check_dataarray(rho, "rho", required_dims=[dim_z])
    util.check_option(zgrid_position, ("midpoint", "edge"), "zgrid_position")
    try:
        show_timer = util.should_log_time(verbose, QI, rho)
        if show_timer:
            start_time = time.time()
            print(f"Ice Water Path...", end="\r")
        
        # Get dz, rho & mixed ratio of interest
        z = QI[dim_z]
        dz = util.dz(z, zgrid_position=zgrid_position)
        # sum through colomn "z" = integral through "z"
        IWP = (QI * rho * dz).sum(dim=dim_z)
        
        IWP.attrs = {
            "long_name" : "Ice Water Path",
            "units" : "kg/m2 or mm",
            }
        IWP = IWP.rename("IWP")
        
        if show_timer:
            end_time = time.time()
            print(f"Ice Water Path... Done \t({end_time - start_time:.2f}s)")
        
        return IWP
    except Exception:
        print(f"ice_water_path failed\n{traceback.format_exc()}")
        return

        
def precipitation(QR: xr.DataArray,
                  rho: xr.DataArray,
                  verbose=True,
                  z: xr.DataArray | None = None):
    """
    Returns an estimate of the precipitation [mm] at each location based
    on rain mass mixed ratio "QR" [kg water/kg air].
    Source : SAM
    
    Parameters
    ----------
    QR : xr.DataArray
        Rain Water mixing ratio [kg/kg].
    
    rho : xr.DataArray
        Density [kg/m3].
    verbose : bool, optional
        If True print details.
    z : xr.DataArray, optional
        Vertical coordinate (optional, accepted for caller compatibility).
    
    Returns
    -------
    Precipitation : xr.DataArray
        Precipitation field [mm/h].
    """
    util.check_dataarray(QR, "QR")
    util.check_dataarray(rho, "rho")
    try:
        show_timer = util.should_log_time(verbose, QR, rho, z)
        if show_timer:
            start_time = time.time()
            print("Precipitation...", end="\r")
        
        # Useful constants:
        ar = 842
        br = 0.8
        N0r = 8000000
        rhor = 1000
        rho0 = 1.29
        coeff = (ar*gamma(4+br)/6) / ((3.14159*rhor*N0r)**(br/4))
        
        # (Optimisation) This constant is computed before (in mm/h):
        constant = (1000 * 3600 / rhor) * coeff * np.sqrt(rho0)
        
        rho_times_QR = (rho * QR)**(1+br/4)
        
        Precipitation = constant * (rho_times_QR / np.sqrt(rho))
        
        Precipitation.attrs = {
            'long_name' : 'Precipitation',
            'units' : 'mm/h',
            }
        Precipitation = Precipitation.rename("PREC")
        
        if show_timer:
            end_time = time.time()
            print("Precipitation... Done"+
                  f"\t({end_time - start_time:.2f}s)")
        
        return Precipitation
    except Exception:
        print(f"precipitation failed\n{traceback.format_exc()}")
        return


def condensation(dim_z: str,
                  W: xr.DataArray,
                  QV: xr.DataArray,
                  rho: xr.DataArray,
                  return_3D: bool = False,
                  verbose: bool = True):
    """
    Computes condensation rate [kg/m2/s] based on vertical velocity "W" [m/s],
    water vapor mixing ratio "QV" [kg/kg], and air density "rho" [kg/m3].
    Formula: int(rho * W * (-dq_v))
    Source: SAM / Abramian et al. (2022)

    Parameters
    ----------
    dim_z : str
        Name of the vertical (z) dimension.
    W : xr.DataArray
        Vertical velocity [m/s].
    QV : xr.DataArray
        Water Vapor mixing ratio [kg/kg].
    rho : xr.DataArray
        Air density [kg/m3].
    return_3D : bool, optional
        If True, return the 3D layer condensation rate without vertical integration.
        If False, return the vertically integrated (column) condensation rate. Default is False.
    verbose : bool, optional
        If True print details.

    Returns
    -------
    CR : xr.DataArray
        Condensation rate [kg/m2/s].
    """
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(W, "W", required_dims=[dim_z])
    util.check_dataarray(QV, "QV", required_dims=[dim_z])
    util.check_dataarray(rho, "rho")
    util.check_type(return_3D, bool, "return_3D")
    try:
        show_timer = util.should_log_time(verbose, W, QV, rho)
        if show_timer:
            start_time = time.time()
            print("Condensation...", end="\r")

        if dim_z not in QV.dims:
            raise ValueError(f"'{dim_z}' dimension not found in QV (dimensions: {list(QV.dims)})")
        if dim_z not in W.dims:
            raise ValueError(f"'{dim_z}' dimension not found in W (dimensions: {list(W.dims)})")

        # Vertical moisture gradient: -dq_v
        dQV = -QV.diff(dim=dim_z)
        
        # Upper vertical levels for vertical velocity
        w_upper = W.isel({dim_z: slice(1, None)})

        # Mid-layer density average between adjacent vertical levels
        if isinstance(rho, xr.DataArray) and dim_z in rho.dims:
            rho_upper = rho.isel({dim_z: slice(1, None)})
            rho_lower = rho.isel({dim_z: slice(None, -1)}).assign_coords({dim_z: rho_upper[dim_z]})
            rho_mid = 0.5 * (rho_upper + rho_lower)
        else:
            rho_mid = rho

        # Layer-resolved condensation rate: rho * w * (-dq)
        CR_layers = w_upper * dQV * rho_mid

        if return_3D:
            CR = CR_layers
            CR.attrs = {
                "long_name": "3D Condensation Rate",
                "units": "kg/m2/s",
            }
            CR = CR.rename("CR_3D")
        else:
            CR = CR_layers.sum(dim=dim_z)
            CR.attrs = {
                "long_name": "Condensation Rate",
                "units": "kg/m2/s",
            }
            CR = CR.rename("CR")

        if show_timer:
            end_time = time.time()
            print(f"Condensation... Done\t({end_time - start_time:.2f}s)")

        return CR
    except Exception:
        print(f"condensation failed\n{traceback.format_exc()}")
        return


# =============================================================================
# High-Performance Thermodynamic Solvers (Numba Accelerated)
# =============================================================================
# Physical Constants
_RD = 287.058      # Specific gas constant for dry air [J/kg.K]
_CPD = 1005.7      # Specific heat of dry air at constant pressure [J/kg.K]
_EPSILON = 0.622   # Ratio of gas constants of dry air to water vapor (_RD / _RV) [dimensionless]

@nb.njit(fastmath=True)
def sat_vapor_pressure(T):
    """Saturation vapor pressure [Pa] via Bolton (1980)."""
    # Bolton (1980) empirical constants
    es0 = 611.2       # Reference saturation vapor pressure at 0 °C [Pa]
    T0 = 273.15       # Reference temperature (0 °C) in Kelvin [K]
    A = 17.67         # Empirical constant for vapor pressure over liquid water
    B = 29.65         # Empirical temperature offset [K]
    
    return es0 * np.exp(A * (T - T0) / (T - B))

@nb.njit(fastmath=True)
def sat_mixing_ratio(P, T):
    """Saturation mixing ratio [kg/kg]."""
    es = sat_vapor_pressure(T)
    # Prevent unphysical values where vapor pressure exceeds atmospheric pressure
    p_limit = 0.99
    if es >= P:
        es = P * p_limit
    return _EPSILON * es / (P - es)

@nb.njit(fastmath=True)
def calc_lcl(P0, T0, Td0):
    """Lifting Condensation Level (P_lcl [Pa], T_lcl [K]) via Bolton (1980)."""
    if Td0 >= T0:
        return P0, T0
        
    # Bolton (1980) empirical constants for LCL temperature approximation
    T_offset = 56.0   # Temperature offset [K]
    log_coeff = 800.0 # Empirical coefficient for the log ratio
    
    T_lcl = 1.0 / (1.0 / (Td0 - T_offset) + np.log(T0 / Td0) / log_coeff) + T_offset
    P_lcl = P0 * (T_lcl / T0) ** (_CPD / _RD)
    return P_lcl, T_lcl

@nb.njit(fastmath=True)
def dlnT_dlnP(P, T):
    """Moist adiabatic lapse rate dlnT / dlnP."""
    # Latent heat of vaporization empirical constants
    Lv0 = 2.501e6     # Latent heat of vaporization at 0 degC [J/kg]
    dLv_dT = 2370.0   # Temperature dependence of latent heat [J/kg/K]
    T0 = 273.15       # Zero degrees Celsius in Kelvin [K]
    
    Lv = Lv0 - dLv_dT * (T - T0)
    ws = sat_mixing_ratio(P, T)
    
    # Numerator and denominator for the pseudo-adiabatic lapse rate
    num = 1.0 + (Lv * ws) / (_RD * T)
    denom = 1.0 + (Lv * Lv * ws * _EPSILON) / (_CPD * _RD * T * T)
    
    return (_RD / _CPD) * (num / denom)

@nb.njit(fastmath=True)
def single_column_parcel_profile(p_col, t_col, td_col):
    """Computes parcel temperature [K] and mixing ratio [kg/kg] along pseudo-adiabat."""
    nz = len(p_col)
    if nz == 0:
        return np.empty(0), np.empty(0)

    p0 = p_col[0]
    t0 = t_col[0]
    td0 = td_col[0]

    p_lcl, t_lcl = calc_lcl(p0, t0, td0)
    w0 = sat_mixing_ratio(p0, td0)
    P_ref = 100000.0  # Reference pressure for potential temperature [Pa]
    theta0 = t0 * (P_ref / p0) ** (_RD / _CPD)

    t_parcel = np.empty(nz)
    w_parcel = np.empty(nz)

    p_curr = p0
    t_curr = t0
    is_saturated = False

    for k in range(nz):
        p_k = p_col[k]
        if p_k >= p_lcl:
            t_parcel[k] = theta0 * (p_k / P_ref) ** (_RD / _CPD)
            w_parcel[k] = w0
            p_curr = p_k
            t_curr = t_parcel[k]
        else:
            if not is_saturated:
                p_curr = p_lcl
                t_curr = t_lcl
                is_saturated = True

            n_sub = 5
            dlnp = np.log(p_k / p_curr) / n_sub
            for _ in range(n_sub):
                k1 = dlnT_dlnP(p_curr, t_curr) * t_curr
                p_half = p_curr * np.exp(0.5 * dlnp)
                t_half1 = t_curr + 0.5 * dlnp * k1
                k2 = dlnT_dlnP(p_half, t_half1) * t_half1
                t_half2 = t_curr + 0.5 * dlnp * k2
                k3 = dlnT_dlnP(p_half, t_half2) * t_half2
                p_next = p_curr * np.exp(dlnp)
                t_end = t_curr + dlnp * k3
                k4 = dlnT_dlnP(p_next, t_end) * t_end
                t_curr += (dlnp / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                p_curr = p_next

            t_parcel[k] = t_curr
            w_parcel[k] = sat_mixing_ratio(p_k, t_curr)

    return t_parcel, w_parcel

@nb.njit(parallel=True, fastmath=True)
def parallel_parcel_profile(P_flat, T_flat, Td_flat):
    n_cols = P_flat.shape[0]
    nz = P_flat.shape[1]
    t_parcel_out = np.empty((n_cols, nz))
    for i in nb.prange(n_cols):
        p_c = P_flat[i]
        t_c = T_flat[i]
        td_c = Td_flat[i]
        valid = np.isfinite(p_c) & np.isfinite(t_c) & np.isfinite(td_c)
        if not np.any(valid):
            t_parcel_out[i, :] = np.nan
            continue
        p_v = p_c[valid]
        t_v = t_c[valid]
        td_v = td_c[valid]
        reversed_prof = False
        if p_v[0] < p_v[-1]:
            p_v = p_v[::-1]
            t_v = t_v[::-1]
            td_v = td_v[::-1]
            reversed_prof = True
        t_p, _ = single_column_parcel_profile(p_v, t_v, td_v)
        if reversed_prof:
            t_p = t_p[::-1]
        idx = 0
        for k in range(nz):
            if valid[k]:
                t_parcel_out[i, k] = t_p[idx]
                idx += 1
            else:
                t_parcel_out[i, k] = np.nan
    return t_parcel_out

@nb.njit(fastmath=True)
def single_column_cape_cin(p_col, t_col, td_col):
    """Computes surface-based CAPE & CIN for a single vertical column."""
    nz = len(p_col)
    if nz < 3:
        return 0.0, 0.0

    # Parcel ascent profiles
    t_parcel, w_parcel = single_column_parcel_profile(p_col, t_col, td_col)

    # Virtual temperature differences: y = Tv_parcel - Tv_env
    y = np.empty(nz)
    for k in range(nz):
        # Tv = T * (1 + 0.608 * w), where 0.608 = (1 - epsilon) / epsilon
        tv_coeff = 0.608
        tv_p = t_parcel[k] * (1.0 + tv_coeff * w_parcel[k])
        w_e = sat_mixing_ratio(p_col[k], td_col[k])
        tv_e = t_col[k] * (1.0 + tv_coeff * w_e)
        y[k] = tv_p - tv_e

    # Include zero crossings for exact trapezoidal integration
    x_new = np.empty(2 * nz)
    y_new = np.empty(2 * nz)

    x_new[0] = p_col[0]
    y_new[0] = y[0]
    idx_new = 1

    for k in range(nz - 1):
        p1, p2 = p_col[k], p_col[k + 1]
        y1, y2 = y[k], y[k + 1]

        if (y1 > 0.0 and y2 < 0.0) or (y1 < 0.0 and y2 > 0.0):
            frac = -y1 / (y2 - y1)
            ln_p = np.log(p1) + frac * (np.log(p2) - np.log(p1))
            x_new[idx_new] = np.exp(ln_p)
            y_new[idx_new] = 0.0
            idx_new += 1

        x_new[idx_new] = p2
        y_new[idx_new] = y2
        idx_new += 1

    n_pts = idx_new

    # 1. Find EL pressure: highest level where parcel remains buoyant
    p_el = -1.0
    el_idx = -1
    for i in range(n_pts - 1, -1, -1):
        if y_new[i] >= 0.0:
            p_el = x_new[i]
            el_idx = i
            break
            
    if el_idx == -1:
        return 0.0, 0.0

    # Log-pressure trapezoidal integration
    cape = 0.0
    cin = 0.0

    for i in range(n_pts - 1):
        p_bot, p_top = x_new[i], x_new[i + 1]
        y_bot, y_top = y_new[i], y_new[i + 1]

        dlnp = np.log(p_bot / p_top)
        layer_val = _RD * 0.5 * (y_bot + y_top) * dlnp
        
        # Only integrate below the Equilibrium Level (EL)
        if p_top >= p_el:
            if layer_val > 0.0:
                cape += layer_val
            elif layer_val < 0.0:
                cin += layer_val

    if cin > 0.0:
        cin = 0.0

    return cape, cin

@nb.njit(parallel=True, fastmath=True)
def parallel_cape_cin(P_flat, T_flat, Td_flat):
    """Parallel loop over all sounding columns using all available CPU cores."""
    n_cols = P_flat.shape[0]
    cape_out = np.empty(n_cols)
    cin_out = np.empty(n_cols)

    for i in nb.prange(n_cols):
        p_c = P_flat[i]
        t_c = T_flat[i]
        td_c = Td_flat[i]

        valid = np.isfinite(p_c) & np.isfinite(t_c) & np.isfinite(td_c)
        if not np.any(valid):
            cape_out[i] = np.nan
            cin_out[i] = np.nan
            continue

        p_v = p_c[valid]
        t_v = t_c[valid]
        td_v = td_c[valid]

        if p_v[0] < p_v[-1]:
            p_v = p_v[::-1]
            t_v = t_v[::-1]
            td_v = td_v[::-1]

        c, cin = single_column_cape_cin(p_v, t_v, td_v)
        cape_out[i] = c
        cin_out[i] = cin

    return cape_out, cin_out

@nb.njit(fastmath=True)
def single_column_lfc(p_col, t_col, td_col, z_col, t_parcel_col, interpolate):
    """Computes LFC pressure [Pa], temperature [K], and altitude [m] for a single vertical column."""
    nz = len(p_col)
    if nz < 3:
        return np.nan, np.nan, np.nan

    # 1. Parcel temperature profile along pseudo-adiabat
    if len(t_parcel_col) == 0:
        t_parcel, _ = single_column_parcel_profile(p_col, t_col, td_col)
    else:
        t_parcel = t_parcel_col

    # Thermal buoyancy difference: T_parcel - T_env
    diff = t_parcel - t_col

    # 2. Lifting Condensation Level (LCL)
    # A lifted parcel must reach saturation (LCL) before free moist convection can begin.
    p_lcl, t_lcl = calc_lcl(p_col[0], t_col[0], td_col[0])

    # Find the first discrete level at or above LCL (p_col decreases monotonically from surface upward)
    k_lcl = 0
    for k in range(nz):
        if p_col[k] <= p_lcl:
            k_lcl = k
            break

    # Calculate LCL altitude and environmental temperature at LCL
    if k_lcl == 0:
        z_lcl = z_col[0]
        t_env_lcl = t_col[0]
    else:
        k_low = k_lcl - 1
        k_up = k_lcl
        if p_col[k_low] > 0.0 and p_col[k_up] > 0.0 and p_col[k_low] != p_col[k_up]:
            frac_lcl = (np.log(p_lcl) - np.log(p_col[k_low])) / (np.log(p_col[k_up]) - np.log(p_col[k_low]))
        else:
            frac_lcl = (p_lcl - p_col[k_low]) / (p_col[k_up] - p_col[k_low])
        z_lcl = z_col[k_low] + frac_lcl * (z_col[k_up] - z_col[k_low])
        t_env_lcl = t_col[k_low] + frac_lcl * (t_col[k_up] - t_col[k_low])

    diff_lcl = t_lcl - t_env_lcl

    # 3. Check whether any positive buoyancy (CAPE) exists at or above LCL
    has_buoyancy = False
    if diff_lcl > 0.0:
        has_buoyancy = True
    else:
        for k in range(k_lcl, nz):
            if diff[k] > 0.0:
                has_buoyancy = True
                break

    if not has_buoyancy:
        # No buoyant layer exists above LCL -> parcel cannot freely convect
        return np.nan, np.nan, np.nan

    # 4. Check if parcel is already buoyant at LCL (or below LCL)
    # Meteorological convention (USAF 1990, AMS Glossary, MetPy):
    # If the parcel becomes buoyant at or below LCL, free convection begins immediately at LCL.
    if diff_lcl >= 0.0:
        if not interpolate and k_lcl > 0:
            return p_col[k_lcl], t_col[k_lcl], z_col[k_lcl]
        return p_lcl, t_lcl, z_lcl

    # 5. Check if the zero-buoyancy crossing occurs in the layer between LCL and k_lcl
    if diff[k_lcl] > 0.0:
        if not interpolate:
            return p_col[k_lcl], t_col[k_lcl], z_col[k_lcl]
        d_low = diff_lcl
        d_up = diff[k_lcl]
        denom = d_up - d_low
        frac = -d_low / denom if abs(denom) > 1e-12 else 0.0
        z_lfc = z_lcl + frac * (z_col[k_lcl] - z_lcl)
        if p_lcl > 0.0 and p_col[k_lcl] > 0.0:
            p_lfc = np.exp(np.log(p_lcl) + frac * (np.log(p_col[k_lcl]) - np.log(p_lcl)))
        else:
            p_lfc = p_lcl + frac * (p_col[k_lcl] - p_lcl)
        t_lfc = t_lcl + frac * (t_col[k_lcl] - t_lcl)
        return p_lfc, t_lfc, z_lfc

    # 6. Bottom-up search: find the FIRST crossing from <= 0 to > 0 as parcel rises above LCL.
    # Searching bottom-up prevents picking spurious tropopause ripples or upper-level inversions (~14 km).
    lfc_k = -1
    for k in range(k_lcl, nz - 1):
        if diff[k] <= 0.0 and diff[k + 1] > 0.0:
            lfc_k = k
            break

    if lfc_k == -1:
        return np.nan, np.nan, np.nan

    k_lower = lfc_k
    k_upper = lfc_k + 1

    if not interpolate:
        # Return discrete grid level immediately where parcel becomes buoyant
        return p_col[k_upper], t_col[k_upper], z_col[k_upper]

    # 7. Linear/log-P interpolation at the zero-buoyancy crossing
    d_low = diff[k_lower]
    d_up = diff[k_upper]
    denom = d_up - d_low
    frac = -d_low / denom if abs(denom) > 1e-12 else 0.0

    z_lfc = z_col[k_lower] + frac * (z_col[k_upper] - z_col[k_lower])
    if p_col[k_lower] > 0.0 and p_col[k_upper] > 0.0:
        p_lfc = np.exp(np.log(p_col[k_lower]) + frac * (np.log(p_col[k_upper]) - np.log(p_col[k_lower])))
    else:
        p_lfc = p_col[k_lower] + frac * (p_col[k_upper] - p_col[k_lower])
    t_lfc = t_col[k_lower] + frac * (t_col[k_upper] - t_col[k_lower])

    return p_lfc, t_lfc, z_lfc

@nb.njit(parallel=True, fastmath=True)
def parallel_lfc(P_flat, T_flat, Td_flat, z_flat, T_parcel_flat, interpolate):
    """Parallel loop over all sounding columns using all available CPU cores."""
    n_cols = P_flat.shape[0]
    p_lfc_out = np.empty(n_cols)
    t_lfc_out = np.empty(n_cols)
    z_lfc_out = np.empty(n_cols)

    has_tp = len(T_parcel_flat) > 0

    for i in nb.prange(n_cols):
        p_c = P_flat[i]
        t_c = T_flat[i]
        td_c = Td_flat[i]
        z_c = z_flat[i]

        valid = np.isfinite(p_c) & np.isfinite(t_c) & np.isfinite(td_c) & np.isfinite(z_c)
        if not np.any(valid):
            p_lfc_out[i] = np.nan
            t_lfc_out[i] = np.nan
            z_lfc_out[i] = np.nan
            continue

        p_v = p_c[valid]
        t_v = t_c[valid]
        td_v = td_c[valid]
        z_v = z_c[valid]

        if has_tp:
            tp_v = T_parcel_flat[i][valid]
        else:
            tp_v = np.empty(0, dtype=np.float64)

        if p_v[0] < p_v[-1]:
            p_v = p_v[::-1]
            t_v = t_v[::-1]
            td_v = td_v[::-1]
            z_v = z_v[::-1]
            if has_tp:
                tp_v = tp_v[::-1]

        p_res, t_res, z_res = single_column_lfc(p_v, t_v, td_v, z_v, tp_v, interpolate)
        p_lfc_out[i] = p_res
        t_lfc_out[i] = t_res
        z_lfc_out[i] = z_res

    return p_lfc_out, t_lfc_out, z_lfc_out


@nb.njit(fastmath=True)
def serial_parcel_profile(P_flat, T_flat, Td_flat):
    """Single-threaded column loop for use inside Dask worker threads."""
    n_cols = P_flat.shape[0]
    nz = P_flat.shape[1]
    t_parcel_out = np.empty((n_cols, nz))
    for i in range(n_cols):
        p_c = P_flat[i]
        t_c = T_flat[i]
        td_c = Td_flat[i]
        valid = np.isfinite(p_c) & np.isfinite(t_c) & np.isfinite(td_c)
        if not np.any(valid):
            t_parcel_out[i, :] = np.nan
            continue
        p_v = p_c[valid]
        t_v = t_c[valid]
        td_v = td_c[valid]
        reversed_prof = False
        if p_v[0] < p_v[-1]:
            p_v = p_v[::-1]
            t_v = t_v[::-1]
            td_v = td_v[::-1]
            reversed_prof = True
        t_p, _ = single_column_parcel_profile(p_v, t_v, td_v)
        if reversed_prof:
            t_p = t_p[::-1]
        idx = 0
        for k in range(nz):
            if valid[k]:
                t_parcel_out[i, k] = t_p[idx]
                idx += 1
            else:
                t_parcel_out[i, k] = np.nan
    return t_parcel_out


@nb.njit(fastmath=True)
def serial_cape_cin(P_flat, T_flat, Td_flat):
    """Single-threaded CAPE/CIN loop for use inside Dask worker threads."""
    n_cols = P_flat.shape[0]
    cape_out = np.empty(n_cols)
    cin_out = np.empty(n_cols)
    for i in range(n_cols):
        p_c = P_flat[i]
        t_c = T_flat[i]
        td_c = Td_flat[i]
        valid = np.isfinite(p_c) & np.isfinite(t_c) & np.isfinite(td_c)
        if not np.any(valid):
            cape_out[i] = np.nan
            cin_out[i] = np.nan
            continue
        p_v = p_c[valid]
        t_v = t_c[valid]
        td_v = td_c[valid]
        if p_v[0] < p_v[-1]:
            p_v = p_v[::-1]
            t_v = t_v[::-1]
            td_v = td_v[::-1]
        c, cin = single_column_cape_cin(p_v, t_v, td_v)
        cape_out[i] = c
        cin_out[i] = cin
    return cape_out, cin_out


@nb.njit(fastmath=True)
def serial_lfc(P_flat, T_flat, Td_flat, z_flat, T_parcel_flat, interpolate):
    """Single-threaded LFC loop for use inside Dask worker threads."""
    n_cols = P_flat.shape[0]
    p_lfc_out = np.empty(n_cols)
    t_lfc_out = np.empty(n_cols)
    z_lfc_out = np.empty(n_cols)
    has_tp = len(T_parcel_flat) > 0
    for i in range(n_cols):
        p_c = P_flat[i]
        t_c = T_flat[i]
        td_c = Td_flat[i]
        z_c = z_flat[i]
        valid = np.isfinite(p_c) & np.isfinite(t_c) & np.isfinite(td_c) & np.isfinite(z_c)
        if not np.any(valid):
            p_lfc_out[i] = np.nan
            t_lfc_out[i] = np.nan
            z_lfc_out[i] = np.nan
            continue
        p_v = p_c[valid]
        t_v = t_c[valid]
        td_v = td_c[valid]
        z_v = z_c[valid]
        tp_v = T_parcel_flat[i][valid] if has_tp else np.empty(0, dtype=np.float64)
        if p_v[0] < p_v[-1]:
            p_v = p_v[::-1]
            t_v = t_v[::-1]
            td_v = td_v[::-1]
            z_v = z_v[::-1]
            if has_tp:
                tp_v = tp_v[::-1]
        p_res, t_res, z_res = single_column_lfc(p_v, t_v, td_v, z_v, tp_v, interpolate)
        p_lfc_out[i] = p_res
        t_lfc_out[i] = t_res
        z_lfc_out[i] = z_res
    return p_lfc_out, t_lfc_out, z_lfc_out


def _parcel_profile_block(p_arr: np.ndarray, t_arr: np.ndarray, td_arr: np.ndarray, use_parallel: bool = False) -> np.ndarray:
    """Block kernel for ``xr.apply_ufunc``: lifts columns along the last axis."""
    p_arr, t_arr, td_arr = np.broadcast_arrays(p_arr, t_arr, td_arr)
    nz = t_arr.shape[-1]
    target_shape = t_arr.shape[:-1]
    p_flat = np.ascontiguousarray(p_arr.reshape(-1, nz), dtype=np.float64)
    t_flat = np.ascontiguousarray(t_arr.reshape(-1, nz), dtype=np.float64)
    td_flat = np.ascontiguousarray(td_arr.reshape(-1, nz), dtype=np.float64)
    kernel = parallel_parcel_profile if use_parallel else serial_parcel_profile
    t_parcel_flat = kernel(p_flat, t_flat, td_flat)
    return t_parcel_flat.reshape(target_shape + (nz,))


def parcel_profile(dim_z: str,
                    P: xr.DataArray,
                    T: xr.DataArray,
                    Td: xr.DataArray,
                    verbose: bool = True):
    """
    Computes the temperature of an idealized parcel lifted from the surface.
    Returns the parcel temperature [K] for the entire 2D/3D/4D domain.
    Supports both NumPy-backed and lazy Dask-backed ``xr.DataArray`` inputs.
    """
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(T, "T", required_dims=[dim_z])
    util.check_dataarray(P, "P")
    util.check_dataarray(Td, "Td")
    try:
        show_timer = util.should_log_time(verbose, P, T, Td)
        if show_timer:
            start_time = time.time()
            print("Parcel Profile...", end="\r")
        dims = list(T.dims)
        if dim_z not in dims:
            raise ValueError(f"'{dim_z}' dimension not found in T")

        # Ensure vertical core dimension is unchunked; avoid 4D P broadcast before chunking
        P_b = util.ensure_core_dim_unchunked(P, [dim_z])
        T_c = util.ensure_core_dim_unchunked(T, [dim_z])
        Td_b = util.ensure_core_dim_unchunked(Td, [dim_z])

        use_parallel = not util.is_dask(T_c)
        T_PARCEL = xr.apply_ufunc(
            _parcel_profile_block,
            P_b,
            T_c,
            Td_b,
            input_core_dims=[[dim_z], [dim_z], [dim_z]],
            output_core_dims=[[dim_z]],
            dask="parallelized",
            dask_gufunc_kwargs={"allow_rechunk": True},
            kwargs={"use_parallel": use_parallel},
            output_dtypes=[np.float64],
        ).transpose(*dims)

        T_PARCEL.attrs = {"long_name": "Parcel Temperature", "units": "K"}
        T_PARCEL = T_PARCEL.rename("T_PARCEL")
        if show_timer:
            end_time = time.time()
            print(f"Parcel Profile... Done\t({end_time - start_time:.2f}s)")
        return T_PARCEL
    except Exception:
        print(f"parcel_profile failed\n{traceback.format_exc()}")
        return


def dewpoint_temperature(P: xr.DataArray,
                          QV: xr.DataArray,
                          verbose: bool = True):
    """
    Computes Dewpoint Temperature [K] based on Pressure [Pa] and 
    Water Vapor mixing ratio [kg/kg] (Bolton 1980 / Tetens formula).
    
    Parameters
    ----------
    P : xr.DataArray
        Pressure [Pa].
    QV : xr.DataArray
        Water Vapor mixing ratio [kg/kg].
    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    Td : xr.DataArray
        Dewpoint Temperature [K].
    """
    util.check_dataarray(P, "P")
    util.check_dataarray(QV, "QV")
    try:
        show_timer = util.should_log_time(verbose, P, QV)
        if show_timer:
            start_time = time.time()
            print("Dewpoint Temperature...", end="\r")
        
        # Vapor pressure e [Pa] from mixing ratio QV [kg/kg]
        e = (P * QV) / (0.622 + QV)
        
        # Bolton (1980) / Tetens inverse
        ln_e = np.log(e / 611.2)
        Td = 243.5 * ln_e / (17.67 - ln_e) + 273.15
        Td = Td.transpose(*QV.dims)
        
        Td.attrs = {
            "long_name": "Dewpoint Temperature",
            "units": "K",
        }
        Td = Td.rename("Td")
        
        if show_timer:
            end_time = time.time()
            print(f"Dewpoint Temperature... Done\t({end_time - start_time:.2f}s)")
        
        return Td
    except Exception:
        print(f"dewpoint_temperature failed\n{traceback.format_exc()}")
        return


def lcl(P: xr.DataArray,
         T: xr.DataArray,
         Td: xr.DataArray,
         z: xr.DataArray,
         dim_z: str = "z",
         interpolate: bool = True,
         verbose: bool = True):
    """
    Computes Lifting Condensation Level (LCL) Pressure [Pa], Temperature [K], and Altitude [m].
    
    Parameters
    ----------
    P : xr.DataArray
        Full 3D pressure profile [Pa].
    T : xr.DataArray
        Full 3D temperature profile [K].
    Td : xr.DataArray
        Full 3D dewpoint temperature profile [K].
    z : xr.DataArray
        Vertical altitude profile [m].
    dim_z : str, default="z"
        Name of the vertical dimension.
    interpolate : bool, default=True
        If True, linearly interpolates LCL altitude between discrete pressure levels.
        If False, uses the discrete grid level where P <= P_lcl.
    verbose : bool, default=True
        If True print details.
        
    Returns
    -------
    P_LCL : xr.DataArray
    T_LCL : xr.DataArray
    z_LCL : xr.DataArray
    """
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(P, "P", required_dims=[dim_z])
    util.check_dataarray(T, "T", required_dims=[dim_z])
    util.check_dataarray(Td, "Td", required_dims=[dim_z])
    util.check_dataarray(z, "z", required_dims=[dim_z])
    util.check_type(interpolate, bool, "interpolate")
    try:
        show_timer = util.should_log_time(verbose, P, T, Td, z)
        if show_timer:
            start_time = time.time()
            print("LCL...", end="\r")
            
        # Extract surface parcel 
        P0 = P.isel({dim_z: 0})
        T0 = T.isel({dim_z: 0})
        Td0 = Td.isel({dim_z: 0})
        
        # Vectorized Bolton (1980)
        T_lcl = 1.0 / (1.0 / (Td0 - 56.0) + np.log(T0 / Td0) / 800.0) + 56.0
        P_lcl = P0 * (T_lcl / T0) ** (1005.7 / 287.058)
        
        # Where Td >= T, LCL is just the starting level
        T_lcl = xr.where(Td0 >= T0, T0, T_lcl)
        P_lcl = xr.where(Td0 >= T0, P0, P_lcl)
        
        T_lcl.attrs = {"long_name": "Lifting Condensation Level Temperature", "units": "K"}
        P_lcl.attrs = {"long_name": "Lifting Condensation Level Pressure", "units": "Pa"}
        T_lcl = T_lcl.rename("T_LCL")
        P_lcl = P_lcl.rename("P_LCL")
        
        # Determine LCL Altitude using lazy-safe xarray level indexing
        k_idx = xr.DataArray(np.arange(P.sizes[dim_z]), dims=[dim_z], coords={dim_z: P[dim_z]})
        idx_above = (P <= P_lcl).argmax(dim=dim_z)
        idx_lower = (idx_above - 1).clip(min=0)
        z_upper = z.where(k_idx == idx_above).max(dim=dim_z)
        z_lower = z.where(k_idx == idx_lower).max(dim=dim_z)
        P_upper = P.where(k_idx == idx_above).max(dim=dim_z)
        P_lower = P.where(k_idx == idx_lower).max(dim=dim_z)
        
        if interpolate:
            # Linear interpolation of altitude where P == P_lcl (safe when idx_above == 0)
            dP = P_upper - P_lower
            dP_safe = xr.where(dP != 0, dP, 1.0)
            z_lcl = xr.where(dP != 0, z_lower + (P_lcl - P_lower) * (z_upper - z_lower) / dP_safe, z_upper)
        else:
            z_lcl = z_upper
        
        # Where Td >= T, z_lcl is just the surface altitude (z=0)
        z_lcl = xr.where(Td0 >= T0, z.isel({dim_z: 0}), z_lcl)
        
        z_lcl.attrs = {"long_name": "Lifting Condensation Level Altitude", "units": "m"}
        z_lcl = z_lcl.rename("z_LCL")
        
        if show_timer:
            end_time = time.time()
            print(f"LCL... Done\t({end_time - start_time:.2f}s)")
            
        return P_lcl, T_lcl, z_lcl
    except Exception:
        print(f"lcl failed\n{traceback.format_exc()}")
        return None, None, None


def _lfc_block(p_arr: np.ndarray, t_arr: np.ndarray, td_arr: np.ndarray,
               z_arr: np.ndarray, t_parcel_arr: np.ndarray | None,
               interpolate: bool, use_parallel: bool = False):
    """Block kernel for ``xr.apply_ufunc``: computes LFC (P, T, z) per column."""
    if t_parcel_arr is not None:
        p_arr, t_arr, td_arr, z_arr, t_parcel_arr = np.broadcast_arrays(
            p_arr, t_arr, td_arr, z_arr, t_parcel_arr
        )
        t_parcel_flat = np.ascontiguousarray(t_parcel_arr.reshape(-1, t_arr.shape[-1]), dtype=np.float64)
    else:
        p_arr, t_arr, td_arr, z_arr = np.broadcast_arrays(p_arr, t_arr, td_arr, z_arr)
        t_parcel_flat = np.empty((0, 0), dtype=np.float64)
    nz = t_arr.shape[-1]
    target_shape = t_arr.shape[:-1]
    p_flat = np.ascontiguousarray(p_arr.reshape(-1, nz), dtype=np.float64)
    t_flat = np.ascontiguousarray(t_arr.reshape(-1, nz), dtype=np.float64)
    td_flat = np.ascontiguousarray(td_arr.reshape(-1, nz), dtype=np.float64)
    z_flat = np.ascontiguousarray(z_arr.reshape(-1, nz), dtype=np.float64)

    kernel = parallel_lfc if use_parallel else serial_lfc
    p_lfc_flat, t_lfc_flat, z_lfc_flat = kernel(
        p_flat, t_flat, td_flat, z_flat, t_parcel_flat, interpolate
    )
    if len(target_shape) == 0:
        return p_lfc_flat[0], t_lfc_flat[0], z_lfc_flat[0]
    return (
        p_lfc_flat.reshape(target_shape),
        t_lfc_flat.reshape(target_shape),
        z_lfc_flat.reshape(target_shape),
    )


def lfc(P: xr.DataArray,
         T: xr.DataArray,
         Td: xr.DataArray,
         z: xr.DataArray,
         dim_z: str = "z",
         interpolate: bool = True,
         T_parcel: xr.DataArray = None,
         verbose: bool = True):
    """
    Computes Level of Free Convection (LFC) Pressure [Pa], Temperature [K], and Altitude [m].
    
    Accelerated with multi-core parallel Numba compilation across 1D soundings,
    2D maps, and 3D/4D datasets. Supports lazy Dask-backed ``xr.DataArray`` inputs.
    """
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(P, "P")
    util.check_dataarray(T, "T", required_dims=[dim_z])
    util.check_dataarray(Td, "Td")
    util.check_type(z, (xr.DataArray, np.ndarray, list, tuple), "z")
    util.check_type(interpolate, bool, "interpolate")
    util.check_dataarray(T_parcel, "T_parcel", allow_none=True)
    try:
        show_timer = util.should_log_time(verbose, P, T, Td, z, T_parcel)
        if show_timer:
            start_time = time.time()
            print("LFC...", end="\r")

        dims = list(T.dims)
        if dim_z not in dims:
            raise ValueError(f"'{dim_z}' dimension not found in T (dimensions: {dims})")

        z_da = z if isinstance(z, xr.DataArray) else xr.DataArray(
            z, dims=[dim_z], coords={dim_z: T.coords[dim_z]} if dim_z in T.coords else None
        )

        # Ensure vertical core dimension is unchunked without forcing 4D broadcasts
        P_b = util.ensure_core_dim_unchunked(P, [dim_z])
        T_c = util.ensure_core_dim_unchunked(T, [dim_z])
        Td_b = util.ensure_core_dim_unchunked(Td, [dim_z])
        z_b = util.ensure_core_dim_unchunked(z_da, [dim_z])

        use_parallel = not util.is_dask(T_c)
        if T_parcel is not None:
            T_parcel_b = util.ensure_core_dim_unchunked(T_parcel, [dim_z])
            P_LFC, T_LFC, z_LFC = xr.apply_ufunc(
                lambda p_, t_, td_, z_, tp_: _lfc_block(p_, t_, td_, z_, tp_, interpolate, use_parallel),
                P_b, T_c, Td_b, z_b, T_parcel_b,
                input_core_dims=[[dim_z], [dim_z], [dim_z], [dim_z], [dim_z]],
                output_core_dims=[[], [], []],
                dask="parallelized",
                dask_gufunc_kwargs={"allow_rechunk": True},
                output_dtypes=[np.float64, np.float64, np.float64],
            )
        else:
            P_LFC, T_LFC, z_LFC = xr.apply_ufunc(
                lambda p_, t_, td_, z_: _lfc_block(p_, t_, td_, z_, None, interpolate, use_parallel),
                P_b, T_c, Td_b, z_b,
                input_core_dims=[[dim_z], [dim_z], [dim_z], [dim_z]],
                output_core_dims=[[], [], []],
                dask="parallelized",
                dask_gufunc_kwargs={"allow_rechunk": True},
                output_dtypes=[np.float64, np.float64, np.float64],
            )

        P_LFC.attrs = {"long_name": "Level of Free Convection Pressure", "units": "Pa"}
        T_LFC.attrs = {"long_name": "Level of Free Convection Temperature", "units": "K"}
        z_LFC.attrs = {"long_name": "Level of Free Convection Altitude", "units": "m"}

        P_LFC = P_LFC.rename("P_LFC")
        T_LFC = T_LFC.rename("T_LFC")
        z_LFC = z_LFC.rename("z_LFC")

        if show_timer:
            end_time = time.time()
            print(f"LFC... Done\t({end_time - start_time:.2f}s)")

        return P_LFC, T_LFC, z_LFC
    except Exception:
        print(f"lfc failed\n{traceback.format_exc()}")
        return None, None, None


def _cape_cin_block(p_arr: np.ndarray, t_arr: np.ndarray, td_arr: np.ndarray, use_parallel: bool = False):
    """Block kernel for ``xr.apply_ufunc``: computes CAPE and CIN per column."""
    p_arr, t_arr, td_arr = np.broadcast_arrays(p_arr, t_arr, td_arr)
    nz = t_arr.shape[-1]
    target_shape = t_arr.shape[:-1]
    p_flat = np.ascontiguousarray(p_arr.reshape(-1, nz), dtype=np.float64)
    t_flat = np.ascontiguousarray(t_arr.reshape(-1, nz), dtype=np.float64)
    td_flat = np.ascontiguousarray(td_arr.reshape(-1, nz), dtype=np.float64)
    kernel = parallel_cape_cin if use_parallel else serial_cape_cin
    cape_flat, cin_flat = kernel(p_flat, t_flat, td_flat)
    if len(target_shape) == 0:
        return cape_flat[0], cin_flat[0]
    return cape_flat.reshape(target_shape), cin_flat.reshape(target_shape)


def cape_cin(dim_z: str,
              P: xr.DataArray,
              T: xr.DataArray,
              Td: xr.DataArray,
              verbose: bool = True):
    """
    Computes Convective Available Potential Energy (CAPE) [J/kg]
    and Convective Inhibition (CIN) [J/kg] based on vertical profiles
    of Pressure [Pa], Temperature [K], and Dewpoint Temperature [K].

    Accelerated with multi-core parallel Numba compilation and lazy Dask execution
    across 2D maps, 3D cross-sections, and 4D datasets.
    """
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(T, "T", required_dims=[dim_z])
    util.check_dataarray(P, "P")
    util.check_dataarray(Td, "Td")
    try:
        show_timer = util.should_log_time(verbose, P, T, Td)
        if show_timer:
            start_time = time.time()
            print("CAPE & CIN...", end="\r")

        dims = list(T.dims)
        if dim_z not in dims:
            raise ValueError(f"'{dim_z}' dimension not found in T (dimensions: {dims})")

        # Ensure vertical core dimension is unchunked without forcing 4D broadcasts
        P_b = util.ensure_core_dim_unchunked(P, [dim_z])
        T_c = util.ensure_core_dim_unchunked(T, [dim_z])
        Td_b = util.ensure_core_dim_unchunked(Td, [dim_z])

        use_parallel = not util.is_dask(T_c)
        CAPE, CIN = xr.apply_ufunc(
            _cape_cin_block,
            P_b,
            T_c,
            Td_b,
            input_core_dims=[[dim_z], [dim_z], [dim_z]],
            output_core_dims=[[], []],
            dask="parallelized",
            dask_gufunc_kwargs={"allow_rechunk": True},
            kwargs={"use_parallel": use_parallel},
            output_dtypes=[np.float64, np.float64],
        )

        CAPE.attrs = {
            "long_name": "Convective Available Potential Energy",
            "units": "J/kg",
        }
        CIN.attrs = {
            "long_name": "Convective Inhibition",
            "units": "J/kg",
        }
        CAPE = CAPE.rename("CAPE")
        CIN = CIN.rename("CIN")

        if show_timer:
            end_time = time.time()
            print(f"CAPE & CIN... Done\t({end_time - start_time:.2f}s)")
        return CAPE, CIN
    except Exception:
        print(f"cape_cin failed\n{traceback.format_exc()}")
        return None, None
