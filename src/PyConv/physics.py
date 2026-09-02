import xarray as xr
import numpy as np
import time
import traceback
from math import gamma
from PyConv import util


def _density(T: xr.DataArray, 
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
    try:
        if verbose:
            start_time = time.time()
            print("Density...", end="\r")
        
        rho = (1 / T) * P / Rd
        rho.attrs = {
            "long_name": "Dry air volumic mass",
            "units": "kg/m3",
        }
        rho = rho.rename("rho")
        if verbose:
            end_time = time.time()
            print("Density... Done"+
                  f"\t({end_time - start_time:.2f}s)")
        
        return rho.round(3)
    except Exception:
        print(f"_density failed\n{traceback.format_exc()}")
        return
        

def _precipitable_water(dim_z: str,
                        QV: xr.DataArray,
                        rho: xr.DataArray,
                        verbose = True):
    """
    Computes PW [kg/m2 or mm] at each location based on the variable "QV" [kg water/kg air]
    and air density [kg/m3] (Source : SAM).
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.
    
    QV : xr.DataArray
        Water Vapor mixing ratio [kg/kg].
    rho : xr.DataArray
        Density [kg/m3].
    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    PW : xr.DataArray
        Precipitable water.
    """
    try:
        if verbose:
            start_time = time.time()
            print(f"Precipitable Water...", end="\r")
        
        # Get dz, rho & mixed ratio of interest
        z = QV[dim_z]
        dz = util._dz(z)
        QV_rho = QV * rho
        QV_rho_dz = QV_rho * dz
        # sum through colomn "z" = integral through "z"
        PW = QV_rho_dz.sum(dim=dim_z)
        
        PW.attrs = {
            "long_name" : "Precipitable Water",
            "units" : "kg/m2 or mm",
            }
        PW = PW.rename("PW")
        
        if verbose:
            end_time = time.time()
            print(f"Precipitable Water... Done \t({end_time - start_time:.2f}s)")
        
        return PW.round(3)
    except Exception:
        print(f"_precipitable_water failed\n{traceback.format_exc()}")
        return


def _sigma_PW(PW: xr.DataArray,
              dim_x: str,
              dim_y: str,
              verbose = True):
    try:
        if verbose:
            start_time = time.time()
            print(f"Precipitable Water Standard Deviation...", end="\r")
        
        sigma = PW.std(dim=[dim_x, dim_y])

        sigma.attrs = {
                "long_name" : "Precipitable Water Standard Deviation",
                "units" : "kg/m2 or mm",
                }
        sigma = sigma.rename("sigma_PW")

        if verbose:
            end_time = time.time()
            print(f"Precipitable Water Standard Deviation... Done \t({end_time - start_time:.2f}s)")

        return sigma.round(3)
    except Exception:
        print(f"_sigma_PW failed\n{traceback.format_exc()}")
        return


def _liquid_water_path(dim_z: str,
                      QC: xr.DataArray,
                      rho: xr.DataArray, 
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
    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    LWP : xr.DataArray
        Liquid water path.
    """
    try:
        if verbose:
            start_time = time.time()
            print(f"Liquid Water Path...", end="\r")
        
        # Get dz, rho & mixed ratio of interest
        z = QC[dim_z]
        dz = util._dz(z)
        QC_rho = QC * rho
        QC_rho_dz = QC_rho * dz
        # sum through colomn "z" = integral through "z"
        LWP = QC_rho_dz.sum(dim=dim_z)
        
        LWP.attrs = {
            "long_name" : "Liquid Water Path",
            "units" : "kg/m2 or mm",
            }
        LWP = LWP.rename("LWP")
        if verbose:
            end_time = time.time()
            print(f"Liquid Water Path... Done \t({end_time - start_time:.2f}s)")
        
        return LWP.round(3)
    except Exception:
        print(f"_liquid_water_path failed\n{traceback.format_exc()}")
        return


def _ice_water_path(dim_z: str,
                    QI: xr.DataArray, 
                    rho: xr.DataArray,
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
    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    IWP : xr.DataArray
        Ice water path.
    """
    try:
        if verbose:
            start_time = time.time()
            print(f"Ice Water Path...", end="\r")
        
        # Get dz, rho & mixed ratio of interest
        z = QI[dim_z]
        dz = util._dz(z)
        QI_rho = QI * rho
        QI_rho_dz = QI_rho * dz
        # sum through colomn "z" = integral through "z"
        IWP = QI_rho_dz.sum(dim=dim_z)
        
        IWP.attrs = {
            "long_name" : "Ice Water Path",
            "units" : "kg/m2 or mm",
            }
        IWP = IWP.rename("IWP")
        
        if verbose:
            end_time = time.time()
            print(f"Ice Water Path... Done \t({end_time - start_time:.2f}s)")
        
        return IWP.round(3)
    except Exception:
        print(f"_ice_water_path failed\n{traceback.format_exc()}")
        return

        
def _precipitation(QR: xr.DataArray,
                   rho: xr.DataArray,
                   verbose=True):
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
    
    Returns
    -------
    Precipitation : xr.DataArray
        Precipitation field [mm/h].
    """
    try:
        if verbose:
            start_time = time.time()
            print("Precipitation...", end="\r")
        
        # Useful constants:
        ar = 842
        br = 0.8
        N0r = 8000000
        rhor = 1000
        rho0 = 1.29
        rho1 = rho
        coeff = (ar*gamma(4+br)/6) / ((3.14159*rhor*N0r)**(br/4))
        
        # (Optimisation) This constant is computed before:
        constant = (1000*24*3600/rhor)*coeff*np.sqrt(rho0)
        
        rho_times_QR = (rho1 * QR)**(1+br/4)
        
        Precipitation = constant * (rho_times_QR * 1 / np.sqrt(rho1))
        
        Precipitation.attrs = {
            'long_name' : 'Precipitation',
            'units' : 'mm/h',
            }
        Precipitation = Precipitation.rename("PREC")
        
        if verbose:
            end_time = time.time()
            print("Precipitation... Done"+
                  f"\t({end_time - start_time:.2f}s)")
        
        return Precipitation/24
    except Exception:
        print(f"_precipitation failed\n{traceback.format_exc()}")
        return
    

# =============================================================================
# High-Performance Thermodynamic Solvers (Numba Accelerated)
# =============================================================================
import numba as nb
# Physical Constants
_RD = 287.058      # Specific gas constant for dry air [J/kg.K]
_CPD = 1005.7      # Specific heat of dry air at constant pressure [J/kg.K]
_EPSILON = 0.622   # Ratio of gas constants of dry air to water vapor (_RD / _RV) [dimensionless]

@nb.njit(fastmath=True)
def _sat_vapor_pressure(T):
    """Saturation vapor pressure [Pa] via Bolton (1980)."""
    # Bolton (1980) empirical constants
    es0 = 611.2       # Reference saturation vapor pressure at 0 °C [Pa]
    T0 = 273.15       # Reference temperature (0 °C) in Kelvin [K]
    A = 17.67         # Empirical constant for vapor pressure over liquid water
    B = 29.65         # Empirical temperature offset [K]
    
    return es0 * np.exp(A * (T - T0) / (T - B))

@nb.njit(fastmath=True)
def _sat_mixing_ratio(P, T):
    """Saturation mixing ratio [kg/kg]."""
    es = _sat_vapor_pressure(T)
    # Prevent unphysical values where vapor pressure exceeds atmospheric pressure
    p_limit = 0.99
    if es >= P:
        es = P * p_limit
    return _EPSILON * es / (P - es)

@nb.njit(fastmath=True)
def _calc_lcl(P0, T0, Td0):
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
def _dlnT_dlnP(P, T):
    """Moist adiabatic lapse rate dlnT / dlnP."""
    # Latent heat of vaporization empirical constants
    Lv0 = 2.501e6     # Latent heat of vaporization at 0 degC [J/kg]
    dLv_dT = 2370.0   # Temperature dependence of latent heat [J/kg/K]
    T0 = 273.15       # Zero degrees Celsius in Kelvin [K]
    
    Lv = Lv0 - dLv_dT * (T - T0)
    ws = _sat_mixing_ratio(P, T)
    
    # Numerator and denominator for the pseudo-adiabatic lapse rate
    num = 1.0 + (Lv * ws) / (_RD * T)
    denom = 1.0 + (Lv * Lv * ws * _EPSILON) / (_CPD * _RD * T * T)
    
    return (_RD / _CPD) * (num / denom)

@nb.njit(fastmath=True)
def _moist_lapse_rate_dz(P, T):
    """
    Moist adiabatic lapse rate Gamma_s = -dT/dz [K/m].
    This is equivalent to the traditional school formula:
    Gamma_s = Gamma_d * (1 + (Lv*rs)/(Rd*T)) / (1 + (Lv^2*rs*eps)/(Cp*Rd*T^2))
    """
    g = 9.80665
    gamma_d = g / _CPD
    
    # We can reuse the dlnT_dlnP logic, because Gamma_s = Gamma_d * (num / denom)
    # where dlnT_dlnP = (Rd/Cp) * (num / denom)
    # Therefore, Gamma_s = (g / Rd) * dlnT_dlnP
    return (g / _RD) * _dlnT_dlnP(P, T)

@nb.njit(fastmath=True)
def _single_column_cape_cin(p_col, t_col, td_col):
    """Computes surface-based CAPE & CIN for a single vertical column."""
    nz = len(p_col)
    if nz < 3:
        return 0.0, 0.0

    p0 = p_col[0]
    t0 = t_col[0]
    td0 = td_col[0]

    p_lcl, t_lcl = _calc_lcl(p0, t0, td0)
    w0 = _sat_mixing_ratio(p0, td0)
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
                k1 = _dlnT_dlnP(p_curr, t_curr) * t_curr
                p_half = p_curr * np.exp(0.5 * dlnp)
                t_half1 = t_curr + 0.5 * dlnp * k1
                k2 = _dlnT_dlnP(p_half, t_half1) * t_half1
                t_half2 = t_curr + 0.5 * dlnp * k2
                k3 = _dlnT_dlnP(p_half, t_half2) * t_half2
                p_next = p_curr * np.exp(dlnp)
                t_end = t_curr + dlnp * k3
                k4 = _dlnT_dlnP(p_next, t_end) * t_end
                t_curr += (dlnp / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                p_curr = p_next

            t_parcel[k] = t_curr
            w_parcel[k] = _sat_mixing_ratio(p_k, t_curr)

    # Virtual temperature differences: y = Tv_parcel - Tv_env
    y = np.empty(nz)
    for k in range(nz):
        # Tv = T * (1 + 0.608 * w), where 0.608 = (1 - epsilon) / epsilon
        tv_coeff = 0.608
        tv_p = t_parcel[k] * (1.0 + tv_coeff * w_parcel[k])
        w_e = _sat_mixing_ratio(p_col[k], td_col[k])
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
        
    # 2. Find LFC pressure: working backwards from EL, find the last negative buoyancy
    p_lfc = x_new[0]
    for i in range(el_idx, -1, -1):
        if y_new[i] < 0.0:
            p_lfc = x_new[i + 1]
            break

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
def _parallel_cape_cin(P_flat, T_flat, Td_flat):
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

        c, cin = _single_column_cape_cin(p_v, t_v, td_v)
        cape_out[i] = c
        cin_out[i] = cin

    return cape_out, cin_out


@nb.njit(fastmath=True)
def _single_column_parcel_profile(p_col, t_col, td_col):
    nz = len(p_col)
    if nz == 0:
        return np.empty(0)
    p0 = p_col[0]
    t0 = t_col[0]
    td0 = td_col[0]
    p_lcl, t_lcl = _calc_lcl(p0, t0, td0)
    w0 = _sat_mixing_ratio(p0, td0)
    P_ref = 100000.0  # Reference pressure for potential temperature [Pa]
    theta0 = t0 * (P_ref / p0) ** (_RD / _CPD)
    t_parcel = np.empty(nz)
    p_curr = p0
    t_curr = t0
    is_saturated = False
    for k in range(nz):
        p_k = p_col[k]
        if p_k >= p_lcl:
            t_parcel[k] = theta0 * (p_k / P_ref) ** (_RD / _CPD)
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
                k1 = _dlnT_dlnP(p_curr, t_curr) * t_curr
                p_half = p_curr * np.exp(0.5 * dlnp)
                t_half1 = t_curr + 0.5 * dlnp * k1
                k2 = _dlnT_dlnP(p_half, t_half1) * t_half1
                t_half2 = t_curr + 0.5 * dlnp * k2
                k3 = _dlnT_dlnP(p_half, t_half2) * t_half2
                p_next = p_curr * np.exp(dlnp)
                t_end = t_curr + dlnp * k3
                k4 = _dlnT_dlnP(p_next, t_end) * t_end
                t_curr += (dlnp / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                p_curr = p_next
            t_parcel[k] = t_curr
    return t_parcel

@nb.njit(parallel=True, fastmath=True)
def _parallel_parcel_profile(P_flat, T_flat, Td_flat):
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
        t_p = _single_column_parcel_profile(p_v, t_v, td_v)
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


def _parcel_profile(dim_z: str, P: xr.DataArray, T: xr.DataArray, Td: xr.DataArray, verbose: bool = True):
    """
    Computes the temperature of an idealized parcel lifted from the surface.
    Returns the parcel temperature [K] for the entire 2D/3D/4D domain.
    """
    try:
        if verbose:
            import time
            start_time = time.time()
            print("Parcel Profile...", end="\r")
        dims = list(T.dims)
        if dim_z not in dims:
            raise ValueError(f"'{dim_z}' dimension not found in T")
        P_b = P.broadcast_like(T)
        Td_b = Td.broadcast_like(T)
        other_dims = [d for d in dims if d != dim_z]
        transposed_dims = other_dims + [dim_z]
        T_trans = T.transpose(*transposed_dims).values
        P_trans = P_b.transpose(*transposed_dims).values
        Td_trans = Td_b.transpose(*transposed_dims).values
        if np.nanmax(P_trans) < 2000.0:
            P_trans = P_trans * 100.0
        target_shape = T_trans.shape[:-1]
        nz = T_trans.shape[-1]
        n_cols = int(np.prod(target_shape)) if len(target_shape) > 0 else 1
        T_flat = np.ascontiguousarray(T_trans.reshape(n_cols, nz), dtype=np.float64)
        P_flat = np.ascontiguousarray(P_trans.reshape(n_cols, nz), dtype=np.float64)
        Td_flat = np.ascontiguousarray(Td_trans.reshape(n_cols, nz), dtype=np.float64)
        t_parcel_flat = _parallel_parcel_profile(P_flat, T_flat, Td_flat)
        if len(target_shape) == 0:
            T_PARCEL = xr.DataArray(t_parcel_flat[0, :], coords={dim_z: T.coords[dim_z]}, dims=[dim_z])
        else:
            coords = {d: T.coords[d] for d in transposed_dims if d in T.coords}
            T_PARCEL = xr.DataArray(t_parcel_flat.reshape(target_shape + (nz,)), coords=coords, dims=transposed_dims)
            T_PARCEL = T_PARCEL.transpose(*dims) # restore original dim order
        T_PARCEL.attrs = {"long_name": "Parcel Temperature", "units": "K"}
        T_PARCEL = T_PARCEL.rename("T_PARCEL")
        if verbose:
            end_time = time.time()
            print(f"Parcel Profile... Done\t({end_time - start_time:.2f}s)")
        return T_PARCEL.round(3)
    except Exception:
        import traceback
        print(f"_parcel_profile failed\n{traceback.format_exc()}")
        return


def _dewpoint_temperature(P: xr.DataArray,
                          QV: xr.DataArray,
                          verbose: bool = True):
    """
    Computes Dewpoint Temperature [K] based on Pressure [Pa] and 
    Water Vapor mixing ratio [kg/kg] using high-performance vectorized formulation.
    
    Parameters
    ----------
    P : xr.DataArray
        Pressure [Pa] (or [hPa/mb], automatically converted).
    QV : xr.DataArray
        Water Vapor mixing ratio [kg/kg] (or [g/kg], automatically converted).
    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    Td : xr.DataArray
        Dewpoint Temperature [K].
    """
    try:
        if verbose:
            start_time = time.time()
            print("Dewpoint Temperature...", end="\r")
        
        # 1. Match dimensions (broadcast 1D pressure profile if QV is 2D/3D/4D)
        P_broadcast = P.broadcast_like(QV)
        p_vals = np.asarray(P_broadcast.values, dtype=float).copy()
        qv_vals = np.asarray(QV.values, dtype=float).copy()
        
        # Unit safeguards
        if np.nanmax(p_vals) < 2000.0:
            p_vals *= 100.0  # hPa/mb to Pa
        if np.nanmax(qv_vals) > 0.5:
            qv_vals /= 1000.0  # g/kg to kg/kg
        
        # 2. Specific humidity: q = QV / (1 + QV)
        q = qv_vals / (1.0 + qv_vals)
        
        # 3. Vectorized vapor pressure e [Pa] and Bolton / Tetens inverse
        eps = 0.622
        e = (p_vals * q) / (eps + q * (1.0 - eps))
        e = np.clip(e, 1e-4, p_vals * 0.99)
        
        ln_e = np.log(e / 611.2)
        td_vals = 243.5 * ln_e / (17.67 - ln_e) + 273.15
        
        # 4. Wrap output back into xarray.DataArray preserving coordinates and dimensions
        Td = xr.DataArray(
            td_vals,
            coords=QV.coords,
            dims=QV.dims
        )
        Td.attrs = {
            "long_name": "Dewpoint Temperature",
            "units": "K",
        }
        Td = Td.rename("Td")
        
        if verbose:
            end_time = time.time()
            print(f"Dewpoint Temperature... Done\t({end_time - start_time:.2f}s)")
        
        return Td.round(3)
    except Exception:
        print(f"_dewpoint_temperature failed\n{traceback.format_exc()}")
        return


def _lcl(P: xr.DataArray,
         T: xr.DataArray,
         Td: xr.DataArray,
         verbose: bool = True):
    """
    Computes Lifting Condensation Level (LCL) Pressure [Pa] and Temperature [K]
    based on starting Pressure [Pa], Temperature [K], and Dewpoint Temperature [K].
    """
    try:
        if verbose:
            start_time = time.time()
            print("LCL...", end="\r")
        
        # Vectorized Bolton (1980)
        T_lcl = 1.0 / (1.0 / (Td - 56.0) + np.log(T / Td) / 800.0) + 56.0
        P_lcl = P * (T_lcl / T) ** (1005.7 / 287.058)
        
        # Where Td >= T, LCL is just the starting level
        T_lcl = xr.where(Td >= T, T, T_lcl)
        P_lcl = xr.where(Td >= T, P, P_lcl)
        
        P_lcl.attrs = {"long_name": "Lifting Condensation Level Pressure", "units": "Pa"}
        T_lcl.attrs = {"long_name": "Lifting Condensation Level Temperature", "units": "K"}
        
        P_lcl = P_lcl.rename("P_LCL")
        T_lcl = T_lcl.rename("T_LCL")
        
        if verbose:
            end_time = time.time()
            print(f"LCL... Done\t({end_time - start_time:.2f}s)")
            
        return P_lcl.round(3), T_lcl.round(3)
    except Exception:
        print(f"_lcl failed\n{traceback.format_exc()}")
        return


def _cape_cin(dim_z: str,
              P: xr.DataArray,
              T: xr.DataArray,
              Td: xr.DataArray,
              verbose: bool = True):
    """
    Computes Convective Available Potential Energy (CAPE) [J/kg]
    and Convective Inhibition (CIN) [J/kg] based on vertical profiles
    of Pressure [Pa], Temperature [K], and Dewpoint Temperature [K].
    
    Accelerated with multi-core parallel Numba compilation for blazing-fast
    execution across 2D maps, 3D cross-sections, and 4D datasets.
    
    Parameters
    ----------
    dim_z : str
        Name of the vertical (z/level) dimension.
    P : xr.DataArray
        Pressure [Pa] (or [hPa/mb], automatically converted).
    T : xr.DataArray
        Temperature [K].
    Td : xr.DataArray
        Dewpoint Temperature [K].
    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    CAPE : xr.DataArray
        Convective Available Potential Energy [J/kg].
    CIN : xr.DataArray
        Convective Inhibition [J/kg].
    """
    try:
        if verbose:
            start_time = time.time()
            print("CAPE & CIN...", end="\r")
        
        # ---------------------------------------------------------------------
        # 1. Dimension validation and broadcasting
        # ---------------------------------------------------------------------
        dims = list(T.dims)
        if dim_z not in dims:
            raise ValueError(f"'{dim_z}' dimension not found in T (dimensions: {dims})")
        
        P_b = P.broadcast_like(T)
        Td_b = Td.broadcast_like(T)
        
        # ---------------------------------------------------------------------
        # 2. Reshape into 1D vertical columns
        # ---------------------------------------------------------------------
        other_dims = [d for d in dims if d != dim_z]
        transposed_dims = other_dims + [dim_z]
        
        T_trans = T.transpose(*transposed_dims).values
        P_trans = P_b.transpose(*transposed_dims).values
        Td_trans = Td_b.transpose(*transposed_dims).values
        
        # Automatic unit check: ensure pressure is in Pa
        if np.nanmax(P_trans) < 2000.0:
            P_trans = P_trans * 100.0
            
        target_shape = T_trans.shape[:-1]
        nz = T_trans.shape[-1]
        n_cols = int(np.prod(target_shape)) if len(target_shape) > 0 else 1
        
        # Flatten into 2D arrays: (N_columns, N_levels)
        T_flat = np.ascontiguousarray(T_trans.reshape(n_cols, nz), dtype=np.float64)
        P_flat = np.ascontiguousarray(P_trans.reshape(n_cols, nz), dtype=np.float64)
        Td_flat = np.ascontiguousarray(Td_trans.reshape(n_cols, nz), dtype=np.float64)
        
        # ---------------------------------------------------------------------
        # 3. High-Speed Parallel Computation (Numba or MetPy Fallback)
        # ---------------------------------------------------------------------
        cape_flat, cin_flat = _parallel_cape_cin(P_flat, T_flat, Td_flat)
                
        # ---------------------------------------------------------------------
        # 4. Reconstruct output into xarray.DataArray
        # ---------------------------------------------------------------------
        if len(target_shape) == 0:
            CAPE = xr.DataArray(cape_flat[0])
            CIN = xr.DataArray(cin_flat[0])
        else:
            coords = {d: T.coords[d] for d in other_dims if d in T.coords}
            CAPE = xr.DataArray(cape_flat.reshape(target_shape), coords=coords, dims=other_dims)
            CIN = xr.DataArray(cin_flat.reshape(target_shape), coords=coords, dims=other_dims)
            
        CAPE.attrs = {
            "long_name": "Convective Available Potential Energy",
            "units": "J/kg",
        }
        CAPE = CAPE.rename("CAPE")
        
        CIN.attrs = {
            "long_name": "Convective Inhibition",
            "units": "J/kg",
        }
        CIN = CIN.rename("CIN")
        
        if verbose:
            end_time = time.time()
            print(f"CAPE & CIN... Done\t({end_time - start_time:.2f}s)")
        
        return CAPE.round(3), CIN.round(3)
    except Exception:
        print(f"_cape_cin failed\n{traceback.format_exc()}")
        return
