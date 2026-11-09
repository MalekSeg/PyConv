import xarray as xr
import numpy as np
from tqdm import tqdm
from scipy.ndimage import label, binary_dilation
import traceback
import time as timeit
from PyConv import util





def updraft(
        mask_updraft: np.ndarray,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        merge: bool = False,
        periodic: bool = False,
        xgrid_position: str = "edge",
        ygrid_position: str = "edge",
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
    
    xgrid_position : str, default "edge"
        "midpoint" if x represents cell centers; "edge" if x represents cell interfaces.

    ygrid_position : str, default "edge"
        "midpoint" if y represents cell centers; "edge" if y represents cell interfaces.

    Returns
    ------- 
    UP : np.ndarray (2D)
        Labeled updrafts contours
    
    nUP : int
        Total detected updrafts
    
    dUP : float
        Total updrafts detected per m2.
    
    sUPtot : float
        Total updrafts area [m² or px]
    
    sUPavg : float
        Mean area / updraft [m² or px]
    
    sUPstd : float
        Std of area / updraft [m² or px]
    """
    util.check_type(mask_updraft, (np.ndarray, xr.DataArray, list), "mask_updraft")
    if x is not None:
        util.check_type(x, (xr.DataArray, np.ndarray, list, tuple), "x")
    if y is not None:
        util.check_type(y, (xr.DataArray, np.ndarray, list, tuple), "y")
    util.check_type(merge, bool, "merge")
    util.check_type(periodic, bool, "periodic")
    util.check_option(xgrid_position, ("edge", "midpoint"), "xgrid_position")
    util.check_option(ygrid_position, ("edge", "midpoint"), "ygrid_position")
    try:
        # =========================
        #          Objects
        # =========================
        # Identify & count updrafts
        updraft_labeled, _ = label(mask_updraft)
        
        # Merge adjacent objects
        if merge:
            UP = util.merge_labels(updraft_labeled)
            if periodic:
                UP = util.merge_labels_periodic(UP)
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
            domain_area = max(float((dx * dy).item()), 1e-12)
            
            dUP = nUP / domain_area
            cell_area = util.compute_cell_area(x, y, xgrid_position=xgrid_position, ygrid_position=ygrid_position)
            sUP = np.array([cell_area[UP == lbl].sum() for lbl in labels])
        else:
            domain_area = max(float(mask_updraft.size), 1e-12)  # total pixels
            dUP = nUP / domain_area                 # [/px]
            
            sUP = np.array([np.sum(UP == lbl) for lbl in labels])

        sUPtot = float(sUP.sum()) if nUP > 0 else 0.0
        sUPavg = float(sUP.mean()) if nUP > 0 else 0.0
        sUPstd = float(sUP.std()) if nUP > 0 else 0.0

        if isinstance(mask_updraft, xr.DataArray):
            UP = xr.DataArray(
                data=UP,
                dims=mask_updraft.dims,
                coords=mask_updraft.coords,
                name="UP",
                attrs={"long_name": "Updrafts contours", "units": ""},
            )

        return UP, nUP, dUP, sUPtot, sUPavg, sUPstd
    except Exception:
        print(f"updraft failed\n{traceback.format_exc()}")
        empty_mask = np.zeros_like(mask_updraft, dtype=int) if hasattr(mask_updraft, "shape") else 0
        return empty_mask, 0, 0.0, 0.0, 0.0, 0.0


def updraft_alltimes(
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
        xgrid_position: str = "edge",
        ygrid_position: str = "edge",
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
    
    method : str, optional
        Method of detection {"Tompkins", "Becker", "W"}
    
    QC : xr.DataArray, optional
        Cloud Water mixing ratio [kg/kg] (required for "Becker").
    
    QI : xr.DataArray, optional
        Cloud Ice mixing ratio [kg/kg] (required for "Becker").
    
    periodic : bool, default False
        Set to True if periodic array.
    
    merge : bool
        Set to True to merge adjacent objects.
    
    xgrid_position : str, default "edge"
        "midpoint" if x represents cell centers; "edge" if x represents cell interfaces.

    ygrid_position : str, default "edge"
        "midpoint" if y represents cell centers; "edge" if y represents cell interfaces.
        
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
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"), (dim_time, "dim_time"))
    util.check_dataarray(P, "P")
    util.check_dataarray(W, "W", required_dims=[dim_x, dim_y, dim_z, dim_time])
    util.check_option(method, ("Tompkins", "Becker", "W"), "method")
    if method == "Becker":
        util.check_dataarray(QC, "QC", required_dims=[dim_z])
        util.check_dataarray(QI, "QI", required_dims=[dim_z])
    util.check_type(periodic, bool, "periodic")
    util.check_type(merge, bool, "merge")
    util.check_option(xgrid_position, ("edge", "midpoint"), "xgrid_position")
    util.check_option(ygrid_position, ("edge", "midpoint"), "ygrid_position")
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
            z_index = np.abs(P - pressure).argmin(dim=dim_z)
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
             sUPstd[{dim_time: t}])= updraft(
                 mask_updraft = mask_updraft.isel({dim_time: t}).values,
                 x = x.values,
                 y = y.values,
                 periodic = periodic, 
                 merge = merge,
                 xgrid_position = xgrid_position,
                 ygrid_position = ygrid_position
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
        print(f"updraft_alltimes failed\n{traceback.format_exc()}")
        return None, None, None, None, None, None


def Mb(updraft: xr.DataArray, rho: xr.DataArray, W: xr.DataArray):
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
    util.check_dataarray(updraft, "updraft")
    util.check_dataarray(rho, "rho")
    util.check_dataarray(W, "W")
    try:
        Mb = xr.zeros_like(rho, dtype=np.float32)
        # Get object labels (exclude background = 0)
        object_ids = np.unique(updraft.values)
        object_ids = object_ids[object_ids != 0]
        dim_x = updraft.dims[-1] if len(updraft.dims) >= 1 else "x"
        dim_y = updraft.dims[-2] if len(updraft.dims) >= 2 else "y"
        dim_z = [d for d in rho.dims if d not in (dim_x, dim_y)][0] if len(rho.dims) >= 3 else "z"

        # Compute cell surface (assumes regular grid)
        dx = float(np.abs(updraft.coords[dim_x].diff(dim_x).mean().item()))
        dy = float(np.abs(updraft.coords[dim_y].diff(dim_y).mean().item()))
        S = dx * dy
        for obj_id in object_ids:
            # 2D mask of current object (y,x)
            mask2d = updraft == obj_id
            if mask2d.any():
                # Extend to 3D mask (z,y,x)
                mask3d = mask2d.expand_dims({dim_z: rho.coords[dim_z]})
                # Masked rho and W
                rho_obj = rho.where(mask3d)
                W_obj = W.where(mask3d)
                # Mb at each level in current updraft
                Mb_obj = rho_obj * W_obj * S
                Mb = Mb.where(~mask3d, Mb_obj)
        
        return Mb
    except Exception:
        print("Mb failed")
        traceback.print_exc()
        return Mb


def Mb_alltimes(x: xr.DataArray, y: xr.DataArray, z: xr.DataArray, time: xr.DataArray,
                 W: xr.DataArray, rho: xr.DataArray, updraft: xr.DataArray, verbose=True):
    """
    Uses 'compute_Mb' method for all timesteps.
    Computes convective mass flux i.e. Mb = rho * W * S
    with 'rho' and 'W' horizontally averaged in each deep convective column of surface 'S'
    detected by 'compute_updraf' method.
    
    Parameters
    ----------
    x : xr.DataArray
        1D array of x coordinates [m].
    
    y : xr.DataArray
        1D array of y coordinates [m].
    
    z : xr.DataArray
        1D array of z coordinates [m].
    
    time : xr.DataArray
        1D array of time coordinates.
    
    W : xr.DataArray, shape (time, z, y, x)
        Vertical wind speed component [m/s].
    
    rho : xr.DataArray, shape (time, z, y, x)
        Density [kg/m3].
    
    updraft : xr.DataArray, shape (time, y, x)
        Labeled updraft objects.
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    Mb : xr.DataArray , shape (time, z, y, x)
        Vertically averaged convective mass flux in updrafts.
    """
    util.check_type(x, (xr.DataArray, np.ndarray, list, tuple), "x")
    util.check_type(y, (xr.DataArray, np.ndarray, list, tuple), "y")
    util.check_type(z, (xr.DataArray, np.ndarray, list, tuple), "z")
    util.check_type(time, (xr.DataArray, np.ndarray, list, tuple), "time")
    util.check_dataarray(W, "W")
    util.check_dataarray(rho, "rho")
    util.check_dataarray(updraft, "updraft")
    try:
        dim_time = time.dims[0] if hasattr(time, "dims") and time.dims else "time"
        dim_z = z.dims[0] if hasattr(z, "dims") and z.dims else "z"
        dim_y = y.dims[0] if hasattr(y, "dims") and y.dims else "y"
        dim_x = x.dims[0] if hasattr(x, "dims") and x.dims else "x"

        if verbose:
            pbar = tqdm(total=len(time), position=0, leave=True, desc=f"Deep convective mass flux")
        
        zmin = rho.sel({dim_z: 0}, method='nearest')[dim_z].values
        zmax = rho.sel({dim_z: 15000}, method='nearest')[dim_z].values
        z_vals = rho.sel({dim_z: slice(zmin, zmax)})[dim_z].values
        
        # Initializing DataArray
        Mb_da = xr.DataArray(
            data=np.zeros((len(time), len(z_vals), len(y), len(x)), dtype=np.float32),
            dims=[dim_time, dim_z, dim_y, dim_x],
            coords={dim_time: time, dim_z: z_vals, dim_y: y, dim_x: x},
            name="Mb",
            attrs={"long_name": "Deep convective mass flux", "units": "kg/s"}
        )
        
        # Computing at each timestep
        for t in range(len(time)):
            Mb_da[{dim_time: t}] = Mb(updraft = updraft.isel({dim_time: t}), 
                                   rho = rho.sel({dim_z: slice(zmin, zmax)}).isel({dim_time: t}), 
                                   W = W.sel({dim_z: slice(zmin, zmax)}).isel({dim_time: t}))
            if verbose:
                pbar.update(1)
        
        if verbose:
            pbar.close()
        
        return Mb_da
    except Exception:
        print("Mb_alltimes failed")
        traceback.print_exc()
        return