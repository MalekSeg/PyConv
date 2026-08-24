#%%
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
    
    