#%% 
import xarray as xr
import numpy as np
import time as timeit
from tqdm import tqdm
import traceback
import cloudmetrics
from scipy.ndimage import label
from . import organization_indices
# import organization_indices # Only if testing


def _iorg(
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
    try:
        # Compare mask objects distribution to a Poisson law
        iorg = cloudmetrics.mask.iorg_objects(mask=mask, periodic_domain=periodic)
        
        return iorg
    except Exception:
        print("_iorg failed")
        traceback.print_exc()
        return


def _iorg_alltimes(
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
            Iorg[{dim_time: t}] = _iorg(mask=mask.isel({dim_time: t}), periodic=periodic)
            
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
        print("_iorg_alltimes failed")
        traceback.print_exc()
        return


def _Lorg(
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
    try:
        if bool((mask == 0).all()):
            print("no objects, cannot compute (Lorg,Iorg), returns (0,0)")
            return 0, 0
        
        labeled, nobj = label(mask)

        if nobj < 2:
            print("less than 2 objects, cannot compute (Lorg,Iorg), returns (0,0)")
            return 0, 0
        
        i_dict = organization_indices._compute_organization(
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
        print(f"_Lorg failed:\n{traceback.format_exc()}")
        return 0, 0


def _Lorg_alltimes(
        mask: xr.DataArray,
        dim_x: str,
        dim_time: str,
        periodic_BCs = False,
        periodic_zonal = False,
        clustering_algo = False,
        verbose = True,
        progress_bar = True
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

    Returns
    -------
    Lorg : xr.DataArray
        Organization index (Biagioli et Tompkins 2023).
    
    Iorg : xr.DataArray
        Organization index (Tompkins et Semie 2017).
    """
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
        dxy = x.diff(dim=dim_x).mean().values
        rmax = x.max().values
        bins = x.values

        Iorg = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "Iorg",
            attrs = {"long_name": "Organization index (Tompkins et Semie 2017)", 
                     "units":""}
            )
        Lorg = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "Lorg",
            attrs = {"long_name": "Organization index (Biagioli et Tompkins 2023)", 
                     "units":""}
            )
        
        for t in range(len(time)):
            (Lorg[{dim_time: t}],
            Iorg[{dim_time: t}]) = _Lorg(dxy=dxy, mask=mask.isel({dim_time: t}).values,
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
            
        return Lorg, Iorg
    except Exception:
        print(f"_Lorg_alltimes failed:\n{traceback.print_exc()}")
        return


def _squallorg(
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
        print(f"_squallorg failed:\n{traceback.format_exc()}")
        return
    

def _squallorg_alltimes(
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
        squallorg = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "squallorg",
            attrs = {"long_name": "Squall line organization index", 
                     "units":""}
            )
        
        for t in range(len(time)):
            (squallstate[{dim_time: t}],
             squallorg[{dim_time: t}]) = _squallorg(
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
                print(f"squallorg... Done "+
                      f"\t({end_time - start_time:.2f}s)")
            
        return squallstate, squallorg
    except Exception:
        print(f"_squallorg_alltimes failed:\n{traceback.print_exc()}")
        return



#%% Tests ------------------------------------------------------------------------
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from . import netcdf
    from . import physics
    from . import updraft
    from . import plots
    rule ="(.*).nc"
    path = "../work/data/for_malek"

    ds, filename = netcdf._open(path=path, rule=rule)
    ds = netcdf._standardize_units(ds, units = {
        'p': {'factor': 100, 'to': 'Pa'},
        'QV': {'factor': 1/1000, 'to': 'kg/kg'},
        'QR': {'factor': 1/1000, 'to': 'kg/kg'},
        'QC': {'factor': 1/1000, 'to': 'kg/kg'},
        'QI': {'factor': 1/1000, 'to': 'kg/kg'}
        })
    #%%     updraft density precip
    UP, nUP, dUP = updraft._updraft_alltimes(method='Tompkins',
                                            dim_x = "x",
                                            dim_y = "y",
                                            dim_z = "z",
                                            dim_time = "time",
                                            P = ds.p+ds.PP,
                                            W = ds.W,
                                            merge = False,
                                            periodic = True)
    # rho = physics._density(T=ds.TABS, P=ds.p+ds.PP, verbose=True)
    # precip = physics._precipitation(QR=ds.QR, rho=rho, verbose=True)
        #%%     iorg Lorg Iorg
    t = 0
    mask = (UP.isel(time=t)>0).values
    data = ds.TABS.isel(time=t, z=0)
    iorg = _iorg(mask=mask, periodic=True)
    
    dxy = ds.x.diff(dim="x").mean().values
    rmax = ds.x.max().values
    bins = ds.x.values
    Lorg, Iorg = _Lorg(dxy=dxy, mask=mask,
                       rmax=rmax, bins=bins,
                       periodic_BCs=True, periodic_zonal=False,
                       clustering_algo=True)
    fig, ax = plt.subplots(1,1, figsize=(5,4))
    sc = ax.pcolor(data.values, cmap="coolwarm")
    cbar = fig.colorbar(sc, ax=ax, label=data.units.strip())
    ax.contour(mask, colors="black")
    ax.set_title(f"{data.name.strip()} - nUP {nUP.isel(time=t).values}\n"+
                 f"iorg : {iorg:.4f} - "+
                 f"Iorg : {Iorg:.4f} - "+
                 f"Lorg : {Lorg:.4f}")
    fig.tight_layout()
    fig.show()
    #%%     iorg Lorg Iorg alltimes
    periodic = True
    merge = False

    rho = physics._density(T=ds.TABS, P=ds.p+ds.PP)
    
    PW = physics._precipitable_water(z=ds.z, QV=ds.QV, rho=rho)
    maskPW = PW > np.percentile(PW, 99)
    
    precip = physics._precipitation(z=ds.z, QR=ds.QR, rho=rho)
    maskPrecip = precip.isel(z=0) > np.percentile(precip.isel(z=0), 95)

    fig, ax = plt.subplots(1,1, figsize=(6,4))
    ax.pcolor(ds.TABS.isel(time=0, z=0), cmap="coolwarm")
    ax.contour(maskPrecip.isel(time=0))
    fig.show()
    
    upBeck, nBeck, dBeck = updraft._updraft_alltimes(
        method='Becker',
        dim_x = "x",
        dim_y = "y",
        dim_z = "z",
        dim_time = "time",
        P = ds.p+ds.PP,
        W = ds.W,
        QC = ds.QC,
        QI = ds.QI,
        periodic = periodic,
        merge = merge
        )
    upTomp, nTomp, dTomp = updraft._updraft_alltimes(
        method='Tompkins',
        dim_x = "x",
        dim_y = "y",
        dim_z = "z",
        dim_time = "time",
        P = ds.p+ds.PP,
        W = ds.W,
        periodic = periodic,
        merge = merge
        )
    upW, nW, dW = updraft._updraft_alltimes(
        method='W',
        dim_x = "x",
        dim_y = "y",
        dim_z = "z",
        dim_time = "time",
        P = ds.p+ds.PP,
        W = ds.W,
        periodic = periodic,
        merge = merge
        )
    
    iorgPW = _iorg_alltimes(mask=maskPW, dim_x="x", dim_y="y", dim_time="time", periodic=periodic)
    iorgPrecip = _iorg_alltimes(mask=maskPrecip, dim_x="x", dim_y="y", dim_time="time", periodic=periodic)
    iorgTomp = _iorg_alltimes(mask=upTomp, dim_x="x", dim_y="y", dim_time="time", periodic=periodic)
    iorgBeck = _iorg_alltimes(mask=upBeck, dim_x="x", dim_y="y", dim_time="time", periodic=periodic)
    iorgW = _iorg_alltimes(mask=upW, dim_x="x", dim_y="y", dim_time="time", periodic=periodic)
    Lorg, Iorg = _Lorg_alltimes(mask=maskPrecip, dim_x="x", dim_y="y", dim_time="time",
                                periodic_BCs=True, periodic_zonal=False, 
                                clustering_algo=False, verbose=True)
    
    x = np.arange(0,len(ds.time.values))
    fig, ax = plt.subplots(1,1, figsize=(6,4))
    ax.plot(x, iorgPW, label="PW", marker="o", alpha=0.7)
    ax.plot(x, iorgPrecip, label="Precipitation", marker="o", alpha=0.7)
    ax.plot(x, iorgW, label="W", marker="x", alpha=0.7)
    ax.plot(x, iorgTomp, label="Tompkins", marker="x", alpha=0.7)
    ax.plot(x, iorgBeck, label="Becker", marker="+", alpha=0.7)
    ax.plot(x, Lorg, label="Lorg", marker="+", alpha=0.7)
    ax.set_ylabel("Iorg")
    ax.set_xlabel("time")
    ax.set_ylim(0,1)
    ax.set_title(f"Test des différents Iorg\n{filename}")
    ax.legend()
    fig.show()
