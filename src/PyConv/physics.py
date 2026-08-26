import xarray as xr
import numpy as np
import time
import traceback
from math import gamma
import metpy.calc as mpcalc
from metpy.units import units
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
    

def _dewpoint_temperature(P: xr.DataArray,
                          QV: xr.DataArray,
                          verbose: bool = True):
    """
    Computes Dewpoint Temperature [K] based on Pressure [Pa] and 
    Water Vapor mixing ratio [kg/kg] using MetPy.
    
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
    try:
        if verbose:
            start_time = time.time()
            print("Dewpoint Temperature...", end="\r")
        
        # Broadcast P to match QV dimensions if needed
        P_broadcast = P.broadcast_like(QV)
        
        # Specific humidity: q = QV / (1 + QV)
        spfh = QV / (1 + QV)
        
        td_vals = mpcalc.dewpoint_from_specific_humidity(
            P_broadcast.values * units.Pa,
            spfh.values * units("kg/kg")
        ).to("kelvin")
        
        Td = xr.DataArray(
            td_vals.magnitude,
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


def _calc_column_cape_cin(P: xr.DataArray,
                          T: xr.DataArray,
                          Td: xr.DataArray,
                          dim_z: str,
                          func=mpcalc.surface_based_cape_cin):
    """
    Internal helper to compute vertical column-based CAPE and CIN across
    arbitrary input dimensions (1D profile, 2D time-height, 3D/4D fields).
    """
    dims = list(T.dims)
    if dim_z not in dims:
        raise ValueError(f"'{dim_z}' dimension not found in T (dimensions: {dims})")
    
    P_b = P.broadcast_like(T)
    Td_b = Td.broadcast_like(T)
    
    other_dims = [d for d in dims if d != dim_z]
    transposed_dims = other_dims + [dim_z]
    
    T_trans = T.transpose(*transposed_dims).values
    P_trans = P_b.transpose(*transposed_dims).values
    Td_trans = Td_b.transpose(*transposed_dims).values
    
    target_shape = T_trans.shape[:-1]
    nz = T_trans.shape[-1]
    n_cols = int(np.prod(target_shape)) if len(target_shape) > 0 else 1
    
    T_flat = T_trans.reshape(n_cols, nz)
    P_flat = P_trans.reshape(n_cols, nz)
    Td_flat = Td_trans.reshape(n_cols, nz)
    
    cape_flat = np.full(n_cols, np.nan)
    cin_flat = np.full(n_cols, np.nan)
    
    for i in range(n_cols):
        p_col = P_flat[i]
        t_col = T_flat[i]
        td_col = Td_flat[i]
        
        valid = np.isfinite(p_col) & np.isfinite(t_col) & np.isfinite(td_col)
        if not np.any(valid):
            continue
        
        p_v = p_col[valid]
        t_v = t_col[valid]
        td_v = td_col[valid]
        
        # MetPy expects pressure strictly decreasing (surface to TOA)
        if p_v[0] < p_v[-1]:
            p_v, t_v, td_v = p_v[::-1], t_v[::-1], td_v[::-1]
            
        try:
            cape_val, cin_val = func(
                p_v * units.Pa,
                t_v * units.kelvin,
                td_v * units.kelvin
            )
            cape_flat[i] = float(cape_val.magnitude)
            cin_flat[i] = float(cin_val.magnitude)
        except Exception:
            pass
            
    if len(target_shape) == 0:
        return xr.DataArray(cape_flat[0]), xr.DataArray(cin_flat[0])
    
    coords = {d: T.coords[d] for d in other_dims if d in T.coords}
    cape_da = xr.DataArray(cape_flat.reshape(target_shape), coords=coords, dims=other_dims)
    cin_da = xr.DataArray(cin_flat.reshape(target_shape), coords=coords, dims=other_dims)
    return cape_da, cin_da


def _surface_cape_cin(dim_z: str,
                      P: xr.DataArray,
                      T: xr.DataArray,
                      Td: xr.DataArray,
                      verbose: bool = True):
    """
    Computes Surface-Based Convective Available Potential Energy (CAPE) [J/kg]
    and Convective Inhibition (CIN) [J/kg] using MetPy.
    
    Parameters
    ----------
    dim_z : str
        Name of the vertical (z/level) dimension.
    P : xr.DataArray
        Pressure [Pa].
    T : xr.DataArray
        Temperature [K].
    Td : xr.DataArray
        Dewpoint Temperature [K].
    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    CAPE : xr.DataArray
        Surface-based CAPE [J/kg].
    CIN : xr.DataArray
        Surface-based CIN [J/kg].
    """
    try:
        if verbose:
            start_time = time.time()
            print("Surface CAPE & CIN...", end="\r")
        
        cape, cin = _calc_column_cape_cin(P=P, T=T, Td=Td, dim_z=dim_z, func=mpcalc.surface_based_cape_cin)
        
        cape.attrs = {
            "long_name": "Surface-based Convective Available Potential Energy",
            "units": "J/kg",
        }
        cape = cape.rename("CAPE")
        
        cin.attrs = {
            "long_name": "Surface-based Convective Inhibition",
            "units": "J/kg",
        }
        cin = cin.rename("CIN")
        
        if verbose:
            end_time = time.time()
            print(f"Surface CAPE & CIN... Done\t({end_time - start_time:.2f}s)")
        
        return cape.round(3), cin.round(3)
    except Exception:
        print(f"_surface_cape_cin failed\n{traceback.format_exc()}")
        return


def _surface_cin(dim_z: str,
                 P: xr.DataArray,
                 T: xr.DataArray,
                 Td: xr.DataArray,
                 verbose: bool = True):
    """
    Computes Surface-Based Convective Inhibition (CIN) [J/kg] using MetPy.
    
    Parameters
    ----------
    dim_z : str
        Name of the vertical (z/level) dimension.
    P : xr.DataArray
        Pressure [Pa].
    T : xr.DataArray
        Temperature [K].
    Td : xr.DataArray
        Dewpoint Temperature [K].
    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    CIN : xr.DataArray
        Surface-based Convective Inhibition [J/kg].
    """
    try:
        if verbose:
            start_time = time.time()
            print("Surface CIN...", end="\r")
        
        _, cin = _calc_column_cape_cin(P=P, T=T, Td=Td, dim_z=dim_z, func=mpcalc.surface_based_cape_cin)
        
        cin.attrs = {
            "long_name": "Surface-based Convective Inhibition",
            "units": "J/kg",
        }
        cin = cin.rename("CIN")
        
        if verbose:
            end_time = time.time()
            print(f"Surface CIN... Done\t({end_time - start_time:.2f}s)")
        
        return cin.round(3)
    except Exception:
        print(f"_surface_cin failed\n{traceback.format_exc()}")
        return


def _surface_cape(dim_z: str,
                  P: xr.DataArray,
                  T: xr.DataArray,
                  Td: xr.DataArray,
                  verbose: bool = True):
    """
    Computes Surface-Based Convective Available Potential Energy (CAPE) [J/kg] using MetPy.
    
    Parameters
    ----------
    dim_z : str
        Name of the vertical (z/level) dimension.
    P : xr.DataArray
        Pressure [Pa].
    T : xr.DataArray
        Temperature [K].
    Td : xr.DataArray
        Dewpoint Temperature [K].
    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    CAPE : xr.DataArray
        Surface-based Convective Available Potential Energy [J/kg].
    """
    try:
        if verbose:
            start_time = time.time()
            print("Surface CAPE...", end="\r")
        
        cape, _ = _calc_column_cape_cin(P=P, T=T, Td=Td, dim_z=dim_z, func=mpcalc.surface_based_cape_cin)
        
        cape.attrs = {
            "long_name": "Surface-based Convective Available Potential Energy",
            "units": "J/kg",
        }
        cape = cape.rename("CAPE")
        
        if verbose:
            end_time = time.time()
            print(f"Surface CAPE... Done\t({end_time - start_time:.2f}s)")
        
        return cape.round(3)
    except Exception:
        print(f"_surface_cape failed\n{traceback.format_exc()}")
        return


def _most_unstable_cape_cin(dim_z: str,
                            P: xr.DataArray,
                            T: xr.DataArray,
                            Td: xr.DataArray,
                            verbose: bool = True):
    """
    Computes Most Unstable Convective Available Potential Energy (MUCAPE) [J/kg]
    and Most Unstable Convective Inhibition (MUCIN) [J/kg] using MetPy.
    
    Parameters
    ----------
    dim_z : str
        Name of the vertical (z/level) dimension.
    P : xr.DataArray
        Pressure [Pa].
    T : xr.DataArray
        Temperature [K].
    Td : xr.DataArray
        Dewpoint Temperature [K].
    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    MUCAPE : xr.DataArray
        Most Unstable CAPE [J/kg].
    MUCIN : xr.DataArray
        Most Unstable CIN [J/kg].
    """
    try:
        if verbose:
            start_time = time.time()
            print("Most Unstable CAPE & CIN...", end="\r")
        
        cape, cin = _calc_column_cape_cin(P=P, T=T, Td=Td, dim_z=dim_z, func=mpcalc.most_unstable_cape_cin)
        
        cape.attrs = {
            "long_name": "Most Unstable Convective Available Potential Energy",
            "units": "J/kg",
        }
        cape = cape.rename("MUCAPE")
        
        cin.attrs = {
            "long_name": "Most Unstable Convective Inhibition",
            "units": "J/kg",
        }
        cin = cin.rename("MUCIN")
        
        if verbose:
            end_time = time.time()
            print(f"Most Unstable CAPE & CIN... Done\t({end_time - start_time:.2f}s)")
        
        return cape.round(3), cin.round(3)
    except Exception:
        print(f"_most_unstable_cape_cin failed\n{traceback.format_exc()}")
        return


def _most_unstable_cin(dim_z: str,
                       P: xr.DataArray,
                       T: xr.DataArray,
                       Td: xr.DataArray,
                       verbose: bool = True):
    """
    Computes Most Unstable Convective Inhibition (MUCIN) [J/kg] using MetPy.
    
    Parameters
    ----------
    dim_z : str
        Name of the vertical (z/level) dimension.
    P : xr.DataArray
        Pressure [Pa].
    T : xr.DataArray
        Temperature [K].
    Td : xr.DataArray
        Dewpoint Temperature [K].
    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    MUCIN : xr.DataArray
        Most Unstable Convective Inhibition [J/kg].
    """
    try:
        if verbose:
            start_time = time.time()
            print("Most Unstable CIN...", end="\r")
        
        _, cin = _calc_column_cape_cin(P=P, T=T, Td=Td, dim_z=dim_z, func=mpcalc.most_unstable_cape_cin)
        
        cin.attrs = {
            "long_name": "Most Unstable Convective Inhibition",
            "units": "J/kg",
        }
        cin = cin.rename("MUCIN")
        
        if verbose:
            end_time = time.time()
            print(f"Most Unstable CIN... Done\t({end_time - start_time:.2f}s)")
        
        return cin.round(3)
    except Exception:
        print(f"_most_unstable_cin failed\n{traceback.format_exc()}")
        return


def _most_unstable_cape(dim_z: str,
                        P: xr.DataArray,
                        T: xr.DataArray,
                        Td: xr.DataArray,
                        verbose: bool = True):
    """
    Computes Most Unstable Convective Available Potential Energy (MUCAPE) [J/kg] using MetPy.
    
    Parameters
    ----------
    dim_z : str
        Name of the vertical (z/level) dimension.
    P : xr.DataArray
        Pressure [Pa].
    T : xr.DataArray
        Temperature [K].
    Td : xr.DataArray
        Dewpoint Temperature [K].
    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    MUCAPE : xr.DataArray
        Most Unstable Convective Available Potential Energy [J/kg].
    """
    try:
        if verbose:
            start_time = time.time()
            print("Most Unstable CAPE...", end="\r")
        
        cape, _ = _calc_column_cape_cin(P=P, T=T, Td=Td, dim_z=dim_z, func=mpcalc.most_unstable_cape_cin)
        
        cape.attrs = {
            "long_name": "Most Unstable Convective Available Potential Energy",
            "units": "J/kg",
        }
        cape = cape.rename("MUCAPE")
        
        if verbose:
            end_time = time.time()
            print(f"Most Unstable CAPE... Done\t({end_time - start_time:.2f}s)")
        
        return cape.round(3)
    except Exception:
        print(f"_most_unstable_cape failed\n{traceback.format_exc()}")
        return


def _mixed_layer_cape_cin(dim_z: str,
                          P: xr.DataArray,
                          T: xr.DataArray,
                          Td: xr.DataArray,
                          depth: float = 5000,
                          verbose: bool = True):
    """
    Computes Mixed-Layer Convective Available Potential Energy (MLCAPE) [J/kg]
    and Mixed-Layer Convective Inhibition (MLCIN) [J/kg] using MetPy.
    
    Parameters
    ----------
    dim_z : str
        Name of the vertical (z/level) dimension.
    P : xr.DataArray
        Pressure [Pa].
    T : xr.DataArray
        Temperature [K].
    Td : xr.DataArray
        Dewpoint Temperature [K].
    depth : float or pint.Quantity, default 5000
        Pressure depth of the mixed layer [Pa] (e.g. 5000 Pa = 50 hPa).
    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    MLCAPE : xr.DataArray
        Mixed-Layer CAPE [J/kg].
    MLCIN : xr.DataArray
        Mixed-Layer CIN [J/kg].
    """
    try:
        if verbose:
            start_time = time.time()
            print("Mixed-Layer CAPE & CIN...", end="\r")
        
        depth_q = depth if hasattr(depth, "units") else depth * units.Pa
        func = lambda p, t, td: mpcalc.mixed_layer_cape_cin(p, t, td, depth=depth_q)
        cape, cin = _calc_column_cape_cin(P=P, T=T, Td=Td, dim_z=dim_z, func=func)
        
        cape.attrs = {
            "long_name": "Mixed-Layer Convective Available Potential Energy",
            "units": "J/kg",
        }
        cape = cape.rename("MLCAPE")
        
        cin.attrs = {
            "long_name": "Mixed-Layer Convective Inhibition",
            "units": "J/kg",
        }
        cin = cin.rename("MLCIN")
        
        if verbose:
            end_time = time.time()
            print(f"Mixed-Layer CAPE & CIN... Done\t({end_time - start_time:.2f}s)")
        
        return cape.round(3), cin.round(3)
    except Exception:
        print(f"_mixed_layer_cape_cin failed\n{traceback.format_exc()}")
        return


def _mixed_layer_cin(dim_z: str,
                     P: xr.DataArray,
                     T: xr.DataArray,
                     Td: xr.DataArray,
                     depth: float = 5000,
                     verbose: bool = True):
    """
    Computes Mixed-Layer Convective Inhibition (MLCIN) [J/kg] using MetPy.
    
    Parameters
    ----------
    dim_z : str
        Name of the vertical (z/level) dimension.
    P : xr.DataArray
        Pressure [Pa].
    T : xr.DataArray
        Temperature [K].
    Td : xr.DataArray
        Dewpoint Temperature [K].
    depth : float or pint.Quantity, default 5000
        Pressure depth of the mixed layer [Pa] (e.g. 5000 Pa = 50 hPa).
    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    MLCIN : xr.DataArray
        Mixed-Layer Convective Inhibition [J/kg].
    """
    try:
        if verbose:
            start_time = time.time()
            print("Mixed-Layer CIN...", end="\r")
        
        depth_q = depth if hasattr(depth, "units") else depth * units.Pa
        func = lambda p, t, td: mpcalc.mixed_layer_cape_cin(p, t, td, depth=depth_q)
        _, cin = _calc_column_cape_cin(P=P, T=T, Td=Td, dim_z=dim_z, func=func)
        
        cin.attrs = {
            "long_name": "Mixed-Layer Convective Inhibition",
            "units": "J/kg",
        }
        cin = cin.rename("MLCIN")
        
        if verbose:
            end_time = time.time()
            print(f"Mixed-Layer CIN... Done\t({end_time - start_time:.2f}s)")
        
        return cin.round(3)
    except Exception:
        print(f"_mixed_layer_cin failed\n{traceback.format_exc()}")
        return


def _mixed_layer_cape(dim_z: str,
                      P: xr.DataArray,
                      T: xr.DataArray,
                      Td: xr.DataArray,
                      depth: float = 5000,
                      verbose: bool = True):
    """
    Computes Mixed-Layer Convective Available Potential Energy (MLCAPE) [J/kg] using MetPy.
    
    Parameters
    ----------
    dim_z : str
        Name of the vertical (z/level) dimension.
    P : xr.DataArray
        Pressure [Pa].
    T : xr.DataArray
        Temperature [K].
    Td : xr.DataArray
        Dewpoint Temperature [K].
    depth : float or pint.Quantity, default 5000
        Pressure depth of the mixed layer [Pa] (e.g. 5000 Pa = 50 hPa).
    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    MLCAPE : xr.DataArray
        Mixed-Layer Convective Available Potential Energy [J/kg].
    """
    try:
        if verbose:
            start_time = time.time()
            print("Mixed-Layer CAPE...", end="\r")
        
        depth_q = depth if hasattr(depth, "units") else depth * units.Pa
        func = lambda p, t, td: mpcalc.mixed_layer_cape_cin(p, t, td, depth=depth_q)
        cape, _ = _calc_column_cape_cin(P=P, T=T, Td=Td, dim_z=dim_z, func=func)
        
        cape.attrs = {
            "long_name": "Mixed-Layer Convective Available Potential Energy",
            "units": "J/kg",
        }
        cape = cape.rename("MLCAPE")
        
        if verbose:
            end_time = time.time()
            print(f"Mixed-Layer CAPE... Done\t({end_time - start_time:.2f}s)")
        
        return cape.round(3)
    except Exception:
        print(f"_mixed_layer_cape failed\n{traceback.format_exc()}")
        return