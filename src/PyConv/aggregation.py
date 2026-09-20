import xarray as xr
import numpy as np
import time as timeit
from tqdm import tqdm
import traceback
import cloudmetrics
from scipy.ndimage import label
from PyConv import organization_indices, util

# Compatibility shim for numpy >= 2.0 where np.trapz was renamed to np.trapezoid
if not hasattr(np, "trapz"):
    np.trapz = getattr(np, "trapezoid", None)


def iorg(
        mask: xr.DataArray, 
        periodic=False
):
    """
    Computes the organization index (Tompkins et al. 2017) using cloudmetrics Python package.
    
    Parameters
    ----------
    mask : xr.DataArray or np.ndarray, shape (y,x)
        Mask or labeled mask identifying objects which the spatial distribution will be compared
        to a Poisson law. (for example Updrafts objects)
    
    periodic : bool
        True if periodic array.
    
    Returns
    -------
    Iorg : float
        Aggregation index, also called organization index.
    """
    util.check_type(mask, (xr.DataArray, np.ndarray), "mask")
    util.check_type(periodic, bool, "periodic")
    try:
        # Compare mask objects distribution to a Poisson law
        iorg = cloudmetrics.mask.iorg_objects(mask=mask, periodic_domain=periodic)
        
        return iorg
    except Exception:
        print("iorg failed")
        traceback.print_exc()
        return


def iorg_alltimes(
        mask: xr.DataArray,
        dim_time: str,
        periodic = False, 
        verbose = True,
        progress_bar = True
):
    """
    Computes the organization index (Tompkins et al., 2017) for each time step 
    using various detection methods.
    We use 'cloudmetrics' package to process the NNCDF and compare it to a
    Poisson's law.
    
    Parameters
    ----------
    mask : xr.DataArray, shape (time, y, x)
        3D Array of identified 2D objects (labeled or True/False mask).
    
    dim_time : str
        Name of the time dimension.
    
    periodic : bool, default False
        True if periodic array.
    
    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.
    
    Returns
    -------
    iorg : xr.DataArray, shape(t)
        Aggregation index (also called Organization index)
    """
    util.check_dim_names((dim_time, "dim_time"))
    util.check_dataarray(mask, "mask", required_dims=[dim_time])
    util.check_type(periodic, bool, "periodic")
    try:
        time = mask[dim_time]

        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, desc="Iorg")
            else:
                start_time = timeit.time()
                print(f"Iorg ...", end="\r")
        
        Iorg = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "Iorg",
            attrs = {"long_name": "Organization index", 
                     "units":""}
            )
        
        for t in range(len(time)):
            Iorg[{dim_time: t}] = iorg(mask=mask.isel({dim_time: t}), periodic=periodic)
            
            if verbose and progress_bar:
                    pbar.update(1)

        Iorg.name = "Iorg"
        Iorg.attrs = {"long_name": f"Organization index", "units": ""}
        
        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print("Iorg... Done "+
                    f"\t({end_time - start_time:.2f}s)")
            
        return Iorg
    except Exception:
        print("iorg_alltimes failed")
        traceback.print_exc()
        return


def Lorg(
        dxy: np.ndarray, 
        mask: np.ndarray, 
        rmax: float, 
        bins: np.ndarray, 
        periodic_BCs, 
        periodic_zonal=False,
        clustering_algo=False,
        binomial_continuous=False,
        binomial_discrete=True
):
    """
    Computes the organization index 
    (Tompkins et Semie 2017, Biagioli et Tompkins 2023).
    
    Parameters
    ----------
    mask : xr.DataArray
        True/False 3D Array of identified 2D objects.
    
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    dim_time : str
        Name of the time dimension.

    periodic_BCs : bool, default False
        Set to True if double periodic domain.

    periodic_zonal : bool, default False
        Set to True if only zonal periodic domain.
        Must also set periodic_BCs to True.
    
    clustering_algo : bool, default False
        Set to True to consider adjacent objects as one.
    
    Returns
    -------
    Lorg : float
        Organization index (Biagioli et Tompkins 2023).

    Iorg : float
        Organization index (Tompkins et Semie 2017).
    """
    util.check_type(mask, (xr.DataArray, np.ndarray), "mask")
    util.check_positive(rmax, "rmax")
    util.check_type(periodic_BCs, bool, "periodic_BCs")
    try:
        if bool((mask == 0).all()):
            print("no objects, cannot compute (Lorg,Iorg), returns (0,0)")
            return 0, 0
        
        labeled, nobj = label(mask)

        if nobj < 2:
            print("less than 2 objects, cannot compute (Lorg,Iorg), returns (0,0)")
            return 0, 0
        
        i_dict = organization_indices.compute_organization(
            dxy = dxy, # Resolution
            cnv_idx = mask, # mask (np.ndarray) : bool
            rmax = rmax if periodic_BCs else rmax*2, # domain size | *2 if open
            bins = bins if periodic_BCs else bins*2, # domain grid | *2 if open
            periodic_BCs = periodic_BCs, # True if periodic
            periodic_zonal = periodic_zonal, # True if only periodic zonal (periodicBCs must be True)
            clustering_algo = clustering_algo, # True = merge adjacent objects
            binomial_continuous = binomial_continuous, # Pas touche
            binomial_discrete = binomial_discrete,  # Pas touche
            edge_mode="none" if periodic_BCs else "besag"
            )
        
        I_org = i_dict["I_org"]
        RI_org= i_dict["RI_org"]
        L_org = i_dict["L_org"]
        NNCDF_theor = i_dict["NNCDF_theor"]
        NNCDF_obs = i_dict["NNCDF_obs"]
        Besag_theor = i_dict["Besag_theor"]
        Besag_obs = i_dict["Besag_obs"]
        
        return L_org, I_org
    except Exception:
        print(f"Lorg failed:\n{traceback.format_exc()}")
        return 0, 0


def Lorg_alltimes(
        mask: xr.DataArray,
        dim_x: str,
        dim_time: str,
        periodic_BCs = False,
        periodic_zonal = False,
        clustering_algo = False,
        verbose = True,
        progress_bar = True,
        dim_y: str | None = None
):
    """
    Computes the organization index 
    (Tompkins et al. 2017, Biagioli et Tompkins 2023) 
    for each time step.
    
    Parameters
    ----------
    mask : xr.DataArray
        True/False 3D Array of identified 2D objects.
    
    dim_x : str
        Name of the x dimension.

    dim_time : str
        Name of the time dimension.

    periodic_BCs : bool, default False
        Set to True if double periodic domain.

    periodic_zonal : bool, default False
        Set to True if only zonal periodic domain.
        Must also set periodic_BCs to True.
    
    clustering_algo : bool, default False
        Set to True to consider adjacent objects as one.

    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.

    dim_y : str, optional
        Name of the y dimension.

    Returns
    -------
    Lorg : xr.DataArray
        Organization index (Biagioli et Tompkins 2023).
    
    Iorg : xr.DataArray
        Organization index (Tompkins et Semie 2017).
    """
    req_dims = [dim_x, dim_time]
    if dim_y is not None:
        util.check_dim_names((dim_y, "dim_y"))
        req_dims.append(dim_y)
    util.check_dim_names((dim_x, "dim_x"), (dim_time, "dim_time"))
    util.check_dataarray(mask, "mask", required_dims=req_dims)
    util.check_type(periodic_BCs, bool, "periodic_BCs")
    try:
        x = mask[dim_x]
        time = mask[dim_time]

        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, desc="Lorg")
            else:
                start_time = timeit.time()
                print(f"Lorg ...", end="\r")

        # dxy = x.diff(dim=dim_x)[0].values
        dxy = float(x.diff(dim=dim_x).mean().values)
        rmax = float(x.max().values)
        bins = x.values

        Iorg = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "Iorg",
            attrs = {"long_name": "Organization index (Tompkins et Semie 2017)", 
                     "units":""}
            )
        Lorg_da = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "Lorg",
            attrs = {"long_name": "Organization index (Biagioli et Tompkins 2023)", 
                     "units":""}
            )
        
        for t in range(len(time)):
            (Lorg_da[{dim_time: t}],
            Iorg[{dim_time: t}]) = Lorg(dxy=dxy, mask=mask.isel({dim_time: t}).values,
                                         rmax=rmax, bins=bins,
                                         periodic_BCs=periodic_BCs,
                                         periodic_zonal=periodic_zonal,
                                         clustering_algo=clustering_algo,
                                         binomial_continuous=False,
                                         binomial_discrete=True)
            
            if verbose and progress_bar:
                    pbar.update(1)
    
        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"Lorg... Done "+
                      f"\t({end_time - start_time:.2f}s)")
            
        return Lorg_da, Iorg
    except Exception:
        print(f"Lorg_alltimes failed:\n{traceback.format_exc()}")
        return None, None


def squallorg(
        var: float,
        Lorg: float,
        thresh_org: float,
        thresh_var: float,
        verbose = True
):
    """
    Squall line organisation index and status.
    
    Parameters
    ----------
    var : float
        Variable to quantify alignment e.g.:
        - eccentricy
        - autocorrelation alignment with gaussian convolution

    Lorg : float
        Organization index (Biagioli et Tompkins 2023).

    thresh_org : float
        Threshold between aggregated and non aggregated.

    thresh_var : float
        Threshold between aligned and non aligned.
    
    verbose : bool, default True
        If True prints details.
    
    Returns
    -------
    squallstate: str
        Organization description.

    squallorg : float
        Squall line organization index.
    """
    util.check_type(var, (int, float, np.number, xr.DataArray), "var")
    util.check_type(Lorg, (int, float, np.number, xr.DataArray), "Lorg")
    util.check_type(thresh_org, (int, float, np.number), "thresh_org")
    util.check_type(thresh_var, (int, float, np.number), "thresh_var")
    try:
        if verbose:
            start_time = timeit.time()
            print(f"squallorg...", end="\r")

        C1 = False
        if Lorg > thresh_org:
            C1 = True
            state1 = "aggregated"
        else:
            state1 = "disaggregated"

        C2 = False
        if var > thresh_var:
            C2 = True
            state2 = "aligned"
        else:
            state2 = "unaligned"
        
        if C1 and C2:
            squallstate = "squall"
        else:
            squallstate = f"{state1} {state2}"
        
        squallorg = Lorg + var
        
        if verbose:
            end_time = timeit.time()
            print(f"squallorg... Done "+
                f"\t({end_time - start_time:.2f}s)")

        return squallstate, squallorg
    except Exception:
        print(f"squallorg failed:\n{traceback.format_exc()}")
        return None, None
    

def squallorg_alltimes(
        dim_time: str,
        var: xr.DataArray,
        Lorg: xr.DataArray,
        thresh_org: float,
        thresh_var: float,
        verbose = True,
        progress_bar = True
):
    """
    Squall line organization index and status for each timestep.
    
    Parameters
    ----------
    dim_time: str
        Name of time dimension.

    var : xr.DataArray, shape (time)
        Variable to quantify alignment e.g.:
        - eccentricy
        - autocorrelation alignment with gaussian convolution

    Lorg : xr.DataArray, shape (time)
        Organization index (Biagioli et Tompkins 2023).
    
    thresh_org : float
        Threshold between aggregated and non aggregated.

    thresh_var : float
        Threshold between aligned and non aligned.

    verbose : bool, default True
        If True prints details.

    Returns
    -------
    squallorg : xr.DataArray, shape (time)
        Squall line organization index.
    """
    util.check_dim_names((dim_time, "dim_time"))
    util.check_dataarray(var, "var", required_dims=[dim_time])
    util.check_dataarray(Lorg, "Lorg", required_dims=[dim_time])
    util.check_type(thresh_org, (int, float, np.number), "thresh_org")
    util.check_type(thresh_var, (int, float, np.number), "thresh_var")
    try:
        time = Lorg[dim_time]
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, desc="squallorg")
            else:
                start_time = timeit.time()
                print(f"squallorg...", end="\r")

        squallstate = xr.DataArray(
            data = np.full(len(time), None, dtype=object),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "squallstate",
            attrs = {"long_name": "Organization state", 
                     "units":""}
            )
        squallorg_da = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "squallorg",
            attrs = {"long_name": "Squall line organization index", 
                     "units":""}
            )
        
        for t in range(len(time)):
            (squallstate[{dim_time: t}],
             squallorg_da[{dim_time: t}]) = squallorg(
                var = var[{dim_time: t}],
                Lorg = Lorg[{dim_time: t}],
                thresh_org = thresh_org,
                thresh_var = thresh_var,
                verbose = False,
            )
            if verbose and progress_bar:
                    pbar.update(1)
    
        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
        return squallstate, squallorg_da
    except Exception:
        print(f"squallorg_alltimes failed:\n{traceback.format_exc()}")
        return None, None




