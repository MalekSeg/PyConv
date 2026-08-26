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
        
        # 1. Match dimensions (broadcast 1D pressure profile if QV is 2D/3D/4D)
        P_broadcast = P.broadcast_like(QV)
        
        # 2. Convert mixing ratio [kg/kg] to specific humidity [kg/kg]: q = QV / (1 + QV)
        spfh = QV / (1 + QV)
        
        # 3. MetPy dewpoint calculation (requires Pint units) converted to Kelvin
        td_vals = mpcalc.dewpoint_from_specific_humidity(
            P_broadcast.values * units.Pa,
            spfh.values * units("kg/kg")
        ).to("kelvin")
        
        # 4. Wrap output back into xarray.DataArray preserving coordinates and dimensions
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


def _cape_cin(dim_z: str,
              P: xr.DataArray,
              T: xr.DataArray,
              Td: xr.DataArray,
              verbose: bool = True):
    """
    Computes Convective Available Potential Energy (CAPE) [J/kg]
    and Convective Inhibition (CIN) [J/kg] based on vertical profiles
    of Pressure [Pa], Temperature [K], and Dewpoint Temperature [K] using MetPy.
    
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
        
        # Align shapes if P or Td has fewer dimensions (e.g., 1D P with 2D/4D T)
        P_b = P.broadcast_like(T)
        Td_b = Td.broadcast_like(T)
        
        # ---------------------------------------------------------------------
        # 2. Reshape into 1D vertical columns
        #    Move the vertical dimension (dim_z) to the last axis and flatten
        #    all other dimensions (e.g. time, y, x) into a list of N columns.
        # ---------------------------------------------------------------------
        other_dims = [d for d in dims if d != dim_z]
        transposed_dims = other_dims + [dim_z]
        
        T_trans = T.transpose(*transposed_dims).values
        P_trans = P_b.transpose(*transposed_dims).values
        Td_trans = Td_b.transpose(*transposed_dims).values
        
        target_shape = T_trans.shape[:-1]  # Shape of non-vertical dimensions (e.g. time, y, x)
        nz = T_trans.shape[-1]             # Number of vertical levels
        n_cols = int(np.prod(target_shape)) if len(target_shape) > 0 else 1
        
        # Flatten into 2D arrays: (N_columns, N_levels)
        T_flat = T_trans.reshape(n_cols, nz)
        P_flat = P_trans.reshape(n_cols, nz)
        Td_flat = Td_trans.reshape(n_cols, nz)
        
        cape_flat = np.full(n_cols, np.nan)
        cin_flat = np.full(n_cols, np.nan)
        
        # ---------------------------------------------------------------------
        # 3. Compute CAPE & CIN for each vertical column using MetPy
        # ---------------------------------------------------------------------
        for i in range(n_cols):
            p_col = P_flat[i]
            t_col = T_flat[i]
            td_col = Td_flat[i]
            
            # Skip invalid columns containing only NaNs
            valid = np.isfinite(p_col) & np.isfinite(t_col) & np.isfinite(td_col)
            if not np.any(valid):
                continue
            
            p_v = p_col[valid]
            t_v = t_col[valid]
            td_v = td_col[valid]
            
            # MetPy requires pressure to decrease monotonically from surface (bottom) to TOA (top)
            # If array is ordered top-to-bottom (increasing P), reverse it:
            if p_v[0] < p_v[-1]:
                p_v, t_v, td_v = p_v[::-1], t_v[::-1], td_v[::-1]
                
            try:
                # MetPy computes both CAPE and CIN simultaneously in a single pass
                cape_val, cin_val = mpcalc.surface_based_cape_cin(
                    p_v * units.Pa,
                    t_v * units.kelvin,
                    td_v * units.kelvin
                )
                cape_flat[i] = float(cape_val.magnitude)
                cin_flat[i] = float(cin_val.magnitude)
            except Exception:
                pass
                
        # ---------------------------------------------------------------------
        # 4. Reconstruct output into xarray.DataArray
        #    Reshape flat arrays back to original dimensions and restore coords.
        # ---------------------------------------------------------------------
        if len(target_shape) == 0:
            # Case of a single 1D input profile: returns 0D scalar DataArray
            CAPE = xr.DataArray(cape_flat[0])
            CIN = xr.DataArray(cin_flat[0])
        else:
            # Case of multi-dimensional input (e.g. time series, 2D map, 3D field)
            coords = {d: T.coords[d] for d in other_dims if d in T.coords}
            CAPE = xr.DataArray(cape_flat.reshape(target_shape), coords=coords, dims=other_dims)
            CIN = xr.DataArray(cin_flat.reshape(target_shape), coords=coords, dims=other_dims)
            
        # Attach physical attributes and standard names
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