#%%
import xarray as xr
import numpy as np
from tqdm import tqdm
from scipy.ndimage import label, binary_dilation
import traceback
import time as timeit
from . import util


def compute_cell_area(x, y, edge):
    """
    Compute 2D cell area array for a non-uniform grid.
    
    Parameters
    ----------
    x : 1D array of cell centers or edges in x [m]
    
    y : 1D array of cell centers or edges in y [m]
    
    edge : str
        False if x/y are cell centers (edges inferred by midpoints)
        True  if x/y are cell edges (no approximation)
    
    Returns
    -------
    cell_area : 2D array (ny, nx) [m²]
    """
    if edge:
        x_edges = x
        y_edges = y
    else:
        x_edges = np.concatenate([[x[0] - (x[1]-x[0])/2],
                                (x[1:] + x[:-1]) / 2,
                                [x[-1] + (x[-1]-x[-2])/2]])
        y_edges = np.concatenate([[y[0] - (y[1]-y[0])/2],
                                (y[1:] + y[:-1]) / 2,
                                [y[-1] + (y[-1]-y[-2])/2]])
    
    dx = np.diff(x_edges)  # (nx,)
    dy = np.diff(y_edges)  # (ny,)
    
    cell_area = dy[:, np.newaxis] * dx[np.newaxis, :]  # (ny, nx)
    return cell_area


def _updraft(
        mask_updraft: np.ndarray,
        x: np.ndarray | None=None,
        y: np.ndarray | None=None,
        merge: bool = False,
        periodic: bool = False,
        edge: bool = False,
    ):
    """
    Convert updraft mask into labeled objects in a periodic (x,y) domain.
    Return a updrafts "contour" 2D array and the number of updrafts.
    
    Parameters
    ----------
    mask_updraft : np.ndarray
    
    x : np.ndarray
        1D array of cell centers or edges in x [m].
        If None, areas are returned in pixels.

    y : np.ndarray
        1D array of cell centers or edges in y [m].
        If None, areas are returned in pixels.

    merge : bool, default False
        Set to True to merge adjacent objects.

    periodic : bool, default False
        Set to True if periodic array.
    
    edge : bool, default False
        False if x/y are cell centers (edges inferred by midpoints)
        True  if x/y are cell edges (no approximation)

    Returns
    ------- 
    UP : np.ndarray (2D)
        Labeled updrafts contours
    
    nUP : int
        Total detected updrafts
    
    sUPtot : float
        Total updrafts area [m² or px]
    
    sUPavg : float
        Mean area / updraft [m² or px]
    
    sUPstd : float
        Std of area / updraft [m² or px]
    """
    try:
        # =========================
        #          Objects
        # =========================
        # Identify & count updrafts
        updraft_labeled, _ = label(mask_updraft)
        
        # Merge adjacent objects
        if merge:
            UP = util._merge_labels(updraft_labeled)
            if periodic:
                UP = util._merge_labels_periodic(UP)
        else:
            UP = updraft_labeled
        
        # Exclude background label 0
        labels = np.unique(UP)
        labels = labels[labels != 0]
        nUP = len(labels)
        
        # =========================
        #           Area
        # =========================
        if x is not None and y is not None:
            dy = abs(y[-1] - y[0])
            dx = abs(x[-1] - x[0])
            domain_area = float((dx * dy).item())
            
            dUP = nUP / domain_area
            cell_area = compute_cell_area(x, y, edge)
            sUP = np.array([cell_area[UP == lbl].sum() for lbl in labels])
        else:
            domain_area = float(mask_updraft.size)  # total pixels
            dUP = nUP / domain_area                 # [/px]
            
            sUP = np.array([np.sum(UP == lbl) for lbl in labels])

        sUPtot = float(sUP.sum()) if nUP > 0 else 0.0
        sUPavg = float(sUP.mean()) if nUP > 0 else 0.0
        sUPstd = float(sUP.std()) if nUP > 0 else 0.0

        return UP, nUP, dUP, sUPtot, sUPavg, sUPstd
    except Exception:
        print(f"_updraft failed\n{traceback.format_exc()}")
        return 0, 0, 0, 0, 0, 0


def _updraft_alltimes(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        P: xr.DataArray,
        W: xr.DataArray,
        method: str = 'Tompkins',
        QC: xr.DataArray | None = None,
        QI: xr.DataArray | None = None,
        periodic: bool = False,
        merge: bool = False,
        edge: bool = False,
        verbose: bool = True,
        progress_bar: bool = True, 
        test: bool = False):
    """
    Detects updrafts by different thresholds for every time step
    depending on the chosen method:
        - "W"                                   :(2000m)        W > 1 m/s
        - "Becker" (Becker et al. 2018)         :(900-600 hPa)  W > 1 m/s   &   QC+QI > 0.01 g/kg
        - "Tompkins" (Tompkins et Semie 2017)   :(730 hPa)      W > 1 m/s
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    dim_z : str
        Name of the z dimension.
    
    dim_time : str
        Name of the time dimension.

    P : xr.DataArray, shape (time, z, y, x) or (time, z)
        Pressure [Pa].
    
    W : xr.DataArray, shape (time, z, y, x)
        Vertical (x) wind speed [m/s].
    
    method : str, optionnal
        Method of detection {Tompkins, Becker}
    
    T : xr.DataArray
        Temperature [K].
    
    QC : xr.DataArray
        Cloud Water mixing ratio [kg/kg].
    
    QI : xr.DataArray
        Cloud Ice mixing ratio [kg/kg].
    
    QR : xr.DataArray
        Rain Water mixing ratio [kg/kg].
    
    periodic : bool
        Set to True if periodic array.
    
    merge : bool
        Set to True to merge adjacent objects.
    
    edge : bool
        False if x/y are cell centers (edges inferred by midpoints)
        True  if x/y are cell edges (no approximation)
        
    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar. 
    
    test : bool, optionnal
        If True returns variable for testing
    
    Returns
    -------
    UP : xr.DataArray, shape (t,y,x)
        Labeled updrafts contours 
    
    nUP : xr.DataArray, shape (t)
        Number of updrafts
    
    dUP : xr.DataArray, shape (t)
        Updrafts spatial density (/km2)
    
    sUPtot : xr.DataArray, shape (t)
        Total updrafts area [m² or px]
    
    sUPavg : xr.DataArray, shape (t)
        Mean area / updraft [m² or px]
    
    sUPstd : xr.DataArray, shape (t)
        Std of area / updraft [m² or px]
    """
    try:
        x = W[dim_x]
        y = W[dim_y]
        z = W[dim_z]
        time = W[dim_time]

        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time)+1, position=0, leave=True, desc=f"Updrafts ({method})")
            else:
                start_time = timeit.time()
                print(f"Updrafts ({method})...", end="\r")
        
        # Create binary mask for updrafts
        if method == "Tompkins":
            pressure = 73000 # [Pa]
            z_index = np.abs(P - pressure).argmin(dim=dim_z)
            altitude = z.isel({dim_z: z_index})
            
            W = W.sel({dim_z: altitude}, method='nearest')
            mask_updraft = W > 1.0  # m/s
            if test:
                return mask_updraft
        elif method == "Becker":
            pressure = 70000 # [Pa] 90000-60000 hPa
            z_index = np.abs(P - pressure).argmin(dim="z")
            altitude = z.isel({dim_z: z_index})
            W = W.sel({dim_z: altitude}, method='nearest')
            QC = QC.sel({dim_z: altitude}, method='nearest')
            QI = QI.sel({dim_z: altitude}, method='nearest')
            mask_W = W > 1.0    # m/s
            mask_cloud = QC + QI > 1e-5     # kg/kg
            mask_updraft = mask_W & mask_cloud
            if test:
                return mask_W, mask_cloud, mask_updraft
        else:
            altitude = 2000
            mask_updraft = W.sel({dim_z: altitude}, method='nearest') >= 1.0
            method = "W at 2000m"
            if test:
                return mask_updraft
        
        UP = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=int),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "UP",
            attrs = {"long_name": f"Updrafts contours ({method}, mean altitude: {np.mean(altitude):.2f}m)", 
                     "units":""}
            )
        nUP = xr.DataArray(
            data = np.zeros((len(time)), dtype=int),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "nUP",
            attrs = {"long_name": f"Updrafts number ({method}, mean altitude: {np.mean(altitude):.2f}m)", 
                     "units": ""}
            )
        dUP = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "dUP",
            attrs = {"long_name": f"Updrafts spatial density ({method}, mean altitude: {np.mean(altitude):.2f}m)",
                     "units":"/m2"}
        )
        sUPtot = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "sUPtot",
            attrs = {"long_name": f"Total updrafts area ({method}, mean altitude: {np.mean(altitude):.2f}m)", 
                     "units": "m2"}
            )
        sUPavg = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "sUPavg",
            attrs = {"long_name": f"Mean area per updraft ({method}, mean altitude: {np.mean(altitude):.2f}m)", 
                     "units": "m2"}
            )
        sUPstd = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "sUPstd",
            attrs = {"long_name": f"Standard deviation of area per updraft ({method}, mean altitude: {np.mean(altitude):.2f}m)",
                     "units": "m2"}
            )
        
        if verbose:
            if progress_bar:
                pbar.set_description(f"Updrafts ({method}, mean altitude: {np.mean(altitude):.2f}m)")
                pbar.update(1)
            else:
                print(f"Updrafts ({method}, mean altitude: {np.mean(altitude):.2f}m)...", end="\r")

        for t in range(len(time)):
            (UP[{dim_time: t}],
             nUP[{dim_time: t}],
             dUP[{dim_time: t}],
             sUPtot[{dim_time: t}],
             sUPavg[{dim_time: t}],
             sUPstd[{dim_time: t}])= _updraft(
                 mask_updraft = mask_updraft.isel({dim_time: t}).values,
                 x = x.values,
                 y = y.values,
                 periodic = periodic, 
                 merge = merge,
                 edge = edge
                 )
            if verbose and progress_bar:
                    pbar.update(1)
        
        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"Updrafts ({method}, mean altitude: {np.mean(altitude):.2f}m)... Done "+
                    f"\t({end_time - start_time:.2f}s)")

        return UP, nUP, dUP, sUPtot, sUPavg, sUPstd
    except Exception:
        print(f"_updraft_alltimes failed\n{traceback.format_exc()}")
        return


def _Mb(updraft: xr.DataArray, rho: xr.DataArray, W: xr.DataArray):
    """
    Computes convective mass flux i.e. Mb(z,y,x) = rho * W * S
    with 'rho' and 'W' horizontally averaged in each deep convective column of surface 'S'
    detected by 'compute_updraf' method.
    
    Parameters
    ----------
    updraft : xr.DataArray, shape (y, x)
        Labeled updraft objects.
    
    rho : xr.DataArray, shape (z, y, x)
        Density.
    
    W : xr.DataArray, shape (z, y, x)
        Vertical wind speed component.
    
    Returns
    -------
    Mb : xr.DataArray , shape (z, y, x)
        Vertically averaged convective mass flux in updrafts.
    """
    try:
        Mb = xr.zeros_like(rho, dtype=np.float32)
        # Get object labels (exclude background = 0)
        object_ids = np.unique(UP.values)
        object_ids = object_ids[object_ids != 0]
        # Compute cell surface (assumes regular grid — optional to improve)
        dx = float(UP.coords["x"].diff("x").mean())
        dy = float(UP.coords["y"].diff("y").mean())
        S = dx * dy
        for obj_id in object_ids:
            # 2D mask of current object (y,x)
            mask2d = UP == obj_id
            if mask2d:
                # Extend to 3D mask (z,y,x)
                mask3d = mask2d.expand_dims(z=rho.coords["z"])
            else:
                mask3d = mask2d
            # Masked rho and W
            rho_obj = rho.where(mask3d)
            W_obj = W.where(mask3d)
            # Mb at each level averaged horizontally in current updraft
            Mb_obj = rho_obj * W_obj * S
            Mb_mean = Mb_obj.mean(dim=("y", "x"), skipna=True)
            # Inject values only where mask applies
            Mb = Mb.where(~mask3d, Mb_obj)
        
        return Mb
    except Exception:
        print("_Mb failed")
        traceback.print_exc()
        return


def _Mb_alltimes(x: xr.DataArray, y: xr.DataArray, z: xr.DataArray, time: xr.DataArray,
                 W: xr.DataArray, rho: xr.DataArray, updraft: xr.DataArray,verbose=True):
    """
    Uses 'compute_Mb' method for all timesteps.
    Computes convective mass flux i.e. Mb = rho * W * S
    with 'rho' and 'W' horizontally averaged in each deep convective column of surface 'S'
    detected by 'compute_updraf' method.
    
    Parameters
    ----------
    verbose : bool
        If True print details.
    
    Returns
    -------
    Mb : xr.DataArray , shape (time, z, y, x)
        Vertically averaged convective mass flux in updrafts.
    """
    try:
        if verbose:
            pbar = tqdm(total=len(time), position=0, leave=True, desc=f"Deep convective mass flux")
        
        zmin = rho.sel(z=0, method='nearest').z.values
        zmax = rho.sel(z=15000, method='nearest').z.values
        z = rho.sel(z=slice(zmin, zmax)).z.values
        
        # Initializing DataArray
        Mb = xr.DataArray(
            data=np.zeros((len(time), len(z), len(y), len(x)), dtype=np.float32),
            dims=["time", "z", "y", "x"],
            coords={"time": time, "z": z, "y": y, "x": x},
            name="Mb",
            attrs={"long_name": "Deep convective mass flux", "units": "kg/s"}
        )
        
        # Computing at each timestep
        for t in range(len(time)):
            Mb[dict(time=t)] = _Mb(updraft = updraft.isel(time=t), 
                                   rho = rho.sel(z=slice(zmin, zmax)).isel(time=t), 
                                   W = W.sel(z=slice(zmin, zmax)).isel(time=t))
            if verbose:
                pbar.update(1)
        
        if verbose:
            pbar.close()
        
        return Mb
    except Exception:
        print("_Mb_alltimes failed")
        traceback.print_exc()
        return


#%%Tests ------------------------------------------------------------------------------
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from . import netcdf
    from . import plots

    path = "../work/data/samrce/H1000"
    rule = "(.*).nc"
    ds, filename = netcdf._open(path=path, rule=rule)
    ds = ds.isel(time=slice(None,10))
    ds = netcdf._standardize_units(ds,
                            units = {
                                'p': {'factor': 100, 'to': 'Pa'},
                                'QV': {'factor': 1/1000, 'to': 'kg/kg'},
                                'QR': {'factor': 1/1000, 'to': 'kg/kg'},
                                'QC': {'factor': 1/1000, 'to': 'kg/kg'},
                                'QI': {'factor': 1/1000, 'to': 'kg/kg'}})
    #%% updraft
    mask = ds.W.sel(z=2600, method="nearest").isel(time=0) > 1.0
    (UP, nUP, dUP, sUPtot, sUPavg, sUPstd) = _updraft(
        mask_updraft = mask,
        x = ds.x.values,
        y = ds.y.values,
        merge = True,
        periodic = True,
        edge = False
    )
    print(f"dUP: {dUP} - sUPtot: {sUPtot} - sUPavg : {sUPavg} - sUPstd : {sUPstd}")
    fig, ax = plt.subplots(1,1, figsize=(15,13))
    sc = ax.pcolor(
        ds.W.sel(z=2600, method="nearest").isel(time=0),
        vmin=-4, vmax=4,
        cmap="seismic"
    )
    cbar = fig.colorbar(sc, ax=ax)
    ax.contour(UP>0, colors="green", linewidths=2)
    #%% updraft_alltimes
    (UPTomp, nUPTomp, dUPTomp, sUPtotTomp, sUPavgTomp, 
     sUPstdTomp) = _updraft_alltimes(
         method='Tompkins',
         dim_x = "x",
         dim_y = "y",
         dim_z = "z",
         dim_time = "time",
         P = ds.p+ds.PP,
         W = ds.W,
         merge=True,
         periodic = True,
         edge = False,
         verbose=True,
         progress_bar=True
    )
    # (UPW, nUPW, dUPW, sUPtotW, sUPavgW, 
    #  sUPstdW) = _updraft_alltimes(
    #      method='W',
    #      dim_x = "x",
    #      dim_y = "y",
    #      dim_z = "z",
    #      dim_time = "time",
    #      P = ds.p+ds.PP,
    #      W = ds.W,
    #      merge=True,
    #      periodic = True,
    #      edge = False,
    #      verbose=True,
    #      progress_bar=True
    # )
    ds = xr.merge([ds, UPTomp, nUPTomp, dUPTomp, 
                   sUPtotTomp, sUPavgTomp, sUPstdTomp,])
                #    UPW, nUPW, dUPW, 
                #    sUPtotW, sUPavgW, sUPstdW])
    plots._show_map_interactive_Jupyter(
        dim_x = "x",
        dim_y = "y",
        dim_z = "z",
        dim_time = "time",
        dataset = ds,
        xdata = ds.x/1e3,
        ydata = ds.y/1e3,
        xlabel = "x [km]",
        ylabel = "y [km]",
        figsize = (20, 15),
        dpi = 100,
        aspect = "equal",
        project = False,
        pcolor_kwargs = None,
        cbar_kwargs = None,
        cbarlabel_kwargs = {"weight":"bold"},
        title_kwargs = None,
        xlabel_kwargs = None,
        ylabel_kwargs = None,
        xticks_kwargs = None,
        yticks_kwargs = None,
        gridlabel_kwargs = None,
        path = "",
        check_if_exist = True,
    )
    #%% Test detect_updraft_alltimes ---------------------------------------------------
    periodic = True
    (UPTomp, nUPTomp, dUPTomp, sUPtotTomp, sUPavgTomp, 
     sUPstdTomp) = _updraft_alltimes(
         method='Tompkins',
         dim_x = "x",
         dim_y = "y",
         dim_z = "z",
         dim_time = "time",
         P = ds.p+ds.PP,
         W = ds.W,
         merge=True,
         periodic = True,
         edge = False,
         verbose=True,
         progress_bar=True
    )
    (UPW, nUPW, dUPW, sUPtotW, sUPavgW, 
     sUPstdW) = _updraft_alltimes(
         method='W',
         dim_x = "x",
         dim_y = "y",
         dim_z = "z",
         dim_time = "time",
         P = ds.p+ds.PP,
         W = ds.W,
         merge=True,
         periodic = True,
         edge = False,
         verbose=True,
         progress_bar=True
    )
    (UPBeck, nUPBeck, dUPBeck, sUPtotBeck, sUPavgBeck, 
     sUPstdBeck) = _updraft_alltimes(
         method='Becker',
         dim_x = "x",
         dim_y = "y",
         dim_z = "z",
         dim_time = "time",
         P = ds.p+ds.PP,
         W = ds.W,
         QC = ds.QC,
         QI = ds.QI,
         merge=True,
         periodic = True,
         edge = False,
         verbose=True,
         progress_bar=True
    )
    t = 0
    fig, ax = plt.subplots(1,3, figsize=(13,4))
    ax1,ax2,ax3 = ax

    ax1.pcolor(ds.TABS.isel(time=t, z=0), cmap="coolwarm")
    ax1.contour(UPTomp.isel(time=t)>0)
    ax2.pcolor(ds.TABS.isel(time=t, z=0), cmap="coolwarm")
    ax2.contour(UPBeck.isel(time=t)>0)
    ax3.pcolor(ds.TABS.isel(time=t, z=0), cmap="coolwarm")
    ax3.contour(UPW.isel(time=t)>0)
    ax1.set_title(f'Tompkins: {nUPTomp.isel(time=t).item()}')
    ax2.set_title(f'Becker: {nUPBeck.isel(time=t).item()}')
    ax3.set_title(f'W: {nUPW.isel(time=t).item()}')
    