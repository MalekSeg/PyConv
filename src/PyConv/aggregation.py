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
        mask: xr.DataArray,
        dim_x: str,
        periodic_BCs: bool = False,
        periodic_zonal: bool = False,
        clustering_algo: bool = False,
        binomial_continuous: bool = False,
        binomial_discrete: bool = True,
        verbose: bool = True,
        dim_y: str | None = None,
):
    """
    Computes the organization indices Lorg and Iorg for a single 2D field
    (Tompkins et Semie 2017, Biagioli et Tompkins 2023).
    
    Parameters
    ----------
    mask : xr.DataArray
        True/False 2D DataArray of identified objects, shape (y, x).
    
    dim_x : str
        Name of the x dimension.
    
    periodic_BCs : bool, default False
        Set to True if doubly periodic domain.
    
    periodic_zonal : bool, default False
        Set to True if only zonally periodic domain (periodic_BCs must be False).
    
    clustering_algo : bool, default False
        Set to True to consider adjacent objects as one.
    
    binomial_continuous : bool, default False
        Set to True to use the continuous binomial reference distribution.
    
    binomial_discrete : bool, default True
        Set to True to use the discrete binomial reference distribution.
    
    verbose : bool, default True
        If True, print warning messages when fewer than 2 objects are present.
    
    dim_y : str, optional
        Name of the y dimension.
    
    Returns
    -------
    Lorg : float
        Organization index (Biagioli et Tompkins 2023).
    
    Iorg : float
        Organization index (Tompkins et Semie 2017).
    """
    req_dims = [dim_x]
    if dim_y is not None:
        util.check_dim_names((dim_y, "dim_y"))
        req_dims.append(dim_y)
    util.check_dim_names((dim_x, "dim_x"))
    util.check_dataarray(mask, "mask", required_dims=req_dims)
    util.check_type(periodic_BCs, bool, "periodic_BCs")
    util.check_type(periodic_zonal, bool, "periodic_zonal")
    util.check_type(clustering_algo, bool, "clustering_algo")
    util.check_type(binomial_continuous, bool, "binomial_continuous")
    util.check_type(binomial_discrete, bool, "binomial_discrete")
    util.check_type(verbose, bool, "verbose")
    try:
        x = mask[dim_x]
        dxy = float(np.abs(x.diff(dim=dim_x).mean().values))
        bins = np.sort(x.values - float(x.min().values))
        rmax = float(bins.max())

        mask_vals = mask.values
        if bool((mask_vals == 0).all()):
            if verbose:
                print("no objects, cannot compute (Lorg,Iorg), returns (0,0)")
            return 0, 0
        
        labeled, nobj = label(mask_vals)

        if nobj < 2:
            if verbose:
                print("less than 2 objects, cannot compute (Lorg,Iorg), returns (0,0)")
            return 0, 0
        
        i_dict = organization_indices.compute_organization(
            dxy = dxy, # Resolution
            cnv_idx = mask_vals, # mask (np.ndarray) : bool
            rmax = rmax if periodic_BCs else rmax*2, # domain size | *2 if open
            bins = bins if periodic_BCs else bins*2, # domain grid | *2 if open
            periodic_BCs = periodic_BCs, # True if doubly periodic
            periodic_zonal = periodic_zonal, # True if only periodic zonal (periodic_BCs must be False)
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
        periodic_BCs: bool = False,
        periodic_zonal: bool = False,
        clustering_algo: bool = False,
        binomial_continuous: bool = False,
        binomial_discrete: bool = True,
        verbose: bool = True,
        progress_bar: bool = True,
        dim_y: str | None = None
):
    """
    Computes the organization indices Lorg and Iorg
    (Tompkins et al. 2017, Biagioli et Tompkins 2023) 
    for each time step.
    
    Parameters
    ----------
    mask : xr.DataArray
        True/False 3D DataArray of identified 2D objects, shape (time, y, x).
    
    dim_x : str
        Name of the x dimension.

    dim_time : str
        Name of the time dimension.

    periodic_BCs : bool, default False
        Set to True if doubly periodic domain.

    periodic_zonal : bool, default False
        Set to True if only zonally periodic domain (periodic_BCs must be False).
    
    clustering_algo : bool, default False
        Set to True to consider adjacent objects as one.

    binomial_continuous : bool, default False
        Set to True to use the continuous binomial reference distribution.

    binomial_discrete : bool, default True
        Set to True to use the discrete binomial reference distribution.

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
    util.check_type(periodic_zonal, bool, "periodic_zonal")
    util.check_type(clustering_algo, bool, "clustering_algo")
    util.check_type(binomial_continuous, bool, "binomial_continuous")
    util.check_type(binomial_discrete, bool, "binomial_discrete")
    try:
        time = mask[dim_time]

        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, desc="Lorg")
            else:
                start_time = timeit.time()
                print(f"Lorg ...", end="\r")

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
            Iorg[{dim_time: t}]) = Lorg(
                mask                = mask.isel({dim_time: t}),
                dim_x               = dim_x,
                periodic_BCs        = periodic_BCs,
                periodic_zonal      = periodic_zonal,
                clustering_algo     = clustering_algo,
                binomial_continuous = binomial_continuous,
                binomial_discrete   = binomial_discrete,
                verbose             = verbose,
                dim_y               = dim_y
            )
            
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
