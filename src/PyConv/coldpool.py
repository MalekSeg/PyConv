import numpy as np
import xarray as xr
xr.set_options(use_new_combine_kwarg_defaults=True)
from tqdm import tqdm
import time as timeit
from scipy.ndimage import label, binary_dilation
from skimage.measure import regionprops
import matplotlib.pyplot as plt
import traceback
from PyConv import util, physics

##############################################################################
#                               DETECTION
##############################################################################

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


def _density(
        T: xr.DataArray, 
        P: xr.DataArray,
        Rd: float = 287,
        verbose: bool = True
    ):
        """
        Computes volumic mass [kg/m3] as a function of Pressure [Pa] and Temperature [K] 
        for dry air (ideal gas)
        
        Parameters
        ----------
        T : xr.DataArray, shape(t, z, y, x)
        Temperature [K].
        
        P : xr.DataArray, shape(t, z, y, x) or (time, z)
            Pressure [Pa].

        Rd : float, default = 287
            Dry air specific constant [J/K/kg].

        verbose : bool, optional
            If True print details.

        Returns
        -------
        rho : xr.DataArray, shape(t,z,y,x)
            Density [kg/m3]
        """
        try:
            if verbose:
                start_time = timeit.time()
                print("Density...", end="\r")

            rho = (1 / T) * P / Rd # in this order because p has only z dim

            rho.attrs = {
                "long_name": "Dry air volumic mass",
                "units": "kg/m3",
            }
            rho = rho.rename("rho")

            if verbose:
                end_time = timeit.time()
                print("Density... Done"+
                      f"\t({end_time - start_time:.2f}s)")
            
            return rho.round(3)
        except Exception:
            print(f"_density failed\n{traceback.format_exc()}")
            return
        

def _potential_temperature(
        T: xr.DataArray, 
        P: xr.DataArray, 
        P0: float = 1e5, 
        Rd: float = 287, 
        Cp: float = 1006, 
        verbose: bool = True
    ):
    """
    Computes potential temperature [K] from Temperature [K] and Pressure [Pa]
    Definition : Conserved in any adiabatic air motion.
    
    Parameters
    ----------
    T : xr.DataArray, shape(t, z, y, x)
        Temperature [K].

    P : xr.DataArray, shape(t, z, y, x) or (time, z)
        Pressure [Pa].
    
    P0 : float, default = 1e5
        Standard Pressure [Pa].
    
    Rd : float, default = 287
        Dry air gas constant [J/kg/K].

    Cp : float, default = 1006
        Dry air specific heat capacity [J/kg/K].

    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    theta : xr.DataArray
        Potential temperature [K].
    """
    try:
        if verbose:
            start_time = timeit.time()
            print("Potential temperature...", end="\r")

        K = Rd / Cp
        theta = xr.DataArray(T * (P0/P)**K)  # [K] potential temperature
        
        theta.attrs = {
            "long_name" : "Potential Temperature",
            "units" : "K",
            }
        theta = theta.rename("theta")
        
        if verbose:
            end_time = timeit.time()
            print("Potential temperature... Done"+
                  f"\t({end_time - start_time:.2f}s)")

        return theta.round(3)
    except Exception:
        print(f"_potential_temperature failed\n{traceback.format_exc()}")
        return


def _virtual_potential_temperature(
        QV: xr.DataArray, 
        theta: xr.DataArray, 
        verbose: bool = True
    ):
    """
    Computes the virtual potential temperature from "potential temperature" [K]
    "water vapor mixed ratio" and "liquid water mixed ratio" [kg water/kg air]
    
    Parameters
    ----------
    QV : xr.DataArray
        Water vapor mixed ratio [kg/kg].
    
    theta : xr.DataArray
        Potential temperature [K].

    verbose : bool, optional
        If True print details.
    
    Returns
    -------
    theta_v : xr.DataArray
        Virtual potential temperature [K].
    """
    try:
        if verbose:
            start_time = timeit.time()
            print("Virtual potential temperature...", end="\r")
        
        theta_v = xr.DataArray(theta * (1 + 0.61 * QV))
        
        theta_v.attrs = {
            "long_name" : "Virtual Potential Temperature",
            "units" : "K",
            }
        theta_v = theta_v.rename("theta_v")
        
        if verbose:
            end_time = timeit.time()
            print("Virtual potential temperature... Done"+
                  f"\t({end_time - start_time:.2f}s)")
        
        return theta_v.round(3)
    except Exception:
        print(f"_virtual_potential_temperature failed\n{traceback.format_exc()}")
        return


def _theta_v_tilde(
        dim_z: str, 
        rho: xr.DataArray, 
        theta_v: xr.DataArray, 
        zmax: float = 3e3, 
        verbose: bool = True
    ):
    """
    Computes the virtual potential temperature mass-weighted average at each altitude (up to 3km),
    used to define "hmix" the mixed layer height by using a threshold based on "theta_v".
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.
    
    rho : xr.DataArray, shape(z, y, x)
        Density [kg/m3].
    
    theta_v : xr.DataArray, shape(z, y, x)
        Virtual potential temperature [K].

    zmax : float, default = 3000
        Maximum altitude [m] to which we integrate.
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    theta_v_tilde : xr.DataArray, shape(z, y, x)
        Virtual potential temperature mass-weighted average
    """
    try:
        if verbose:
            start_time = timeit.time()
            print("Virtual potential temperature mass weigthed average...", end="\r")
        
        z = rho[dim_z]
        dz = util._dz(z)

        # Clamp zmax to the actual z range
        zmax = min(zmax, float(z[-1].values)) # In case zmax > z.max()

        # We only compute between z0 and zmax to save computing time
        zmax_i = abs(z - zmax).argmin(dim=dim_z).item()
        
        # Get density [kg/m2] and virtual potential temperature [K] 
        rho = rho.isel({dim_z: slice(None, zmax_i)})
        theta_v = theta_v.isel({dim_z: slice(None, zmax_i)})
        
        # Get dz
        dz = dz.isel({dim_z: slice(None, zmax_i)})
        
        # Upper term integral : virtual potential temperature [K] x volumic mass [kg/m3]
        theta_rho_DZ = (theta_v * rho * dz).cumsum(dim = dim_z)
        # Lower term integral : volumic mass [kg/m3]
        rho_DZ = (rho * dz).cumsum(dim = dim_z)
        # Virtual potential temperature mass-weighted average [K]
        theta_v_tilde = theta_rho_DZ / rho_DZ
        # DataArray metadata
        theta_v_tilde.attrs = {
            "long_name": "Virtual potential temperature mass-weighted average",
            "units" : "K"
        }
        theta_v_tilde = theta_v_tilde.rename("theta_v_tilde")
        
        if verbose:
            end_time = timeit.time()
            print("Virtual potential temperature mass weigthed average... Done"+
                  f"\t({end_time - start_time:.2f}s)")
        
        return theta_v_tilde.round(3)
    except Exception:
        print(f"_theta_v_tilde failed\n{traceback.format_exc()}")
        return      


def _hmix_interpolate(
        dim_z: str, 
        theta_v: xr.DataArray, 
        threshold_theta_v: xr.DataArray, 
        zmax: float = 3000
    ):
    """
    Interpolate hmix: the altitude where theta_v >= threshold_theta_v.
    At each horizontal point (y, x), this function interpolates the 
    height at which the virtual potential temperature (theta_v) first 
    exceeds the threshold value (theta_v_tilde). If no value meets this 
    condition along the vertical (z), hmix is set to zmax.
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.

    theta_v : xr.DataArray, shape(z, y, x)
        Virtual potential temperature [K].
    
    threshold_theta_v : xr.DataArray, shape(z, y, x)
        Virtual potential temperature threshold.
    
    Returns
    -------
    hmix : xr.DataArray, shape(y, x)
        Mixed-layer height [m].
    """
    try:
        z = theta_v[dim_z]

        # Clamp zmax to actual z range so fallback stays within 
        # bounds for _interp_z2D
        zmax = min(zmax, float(z[-1].values))   # In case zmax > z.max()

        # Mask (z,y,x): True where theta_v >= threshold_theta_v(z,y,x)
        mask = theta_v >= threshold_theta_v
        
        # Identify first (z,y,x) points where theta_v(z) satisfies the condition
        valid_points = mask.any(dim=dim_z)
        
        # Get the first index where condition is met
        z_index = mask.argmax(dim=dim_z)
        
        # Ensure z_index is never 0 to avoid indexing errors
        z_index = z_index.clip(min=1)
        
        # Extract z and theta_v values at z_index and z_index-1
        z_upper = z.isel({dim_z: z_index})                      # (y,x)
        z_lower = z.isel({dim_z: z_index - 1})                  # (y,x)
        theta_upper = theta_v.isel({dim_z: z_index})                   # (y,x)
        theta_lower = theta_v.isel({dim_z: z_index - 1})               # (y,x)
        threshold_upper = threshold_theta_v.isel({dim_z: z_index})     # (y,x)
        threshold_lower = threshold_theta_v.isel({dim_z: z_index - 1}) # (y,x)
        
        # Interpolation of threshold and theta_v to find "z" where theta_v >= threshold
        hmix_interp = (z_lower + (threshold_lower - theta_lower) * (z_upper - z_lower) 
                            / (theta_upper - theta_lower - threshold_upper + threshold_lower))
        
        # Handle division by zero (dtheta = 0), fallback to z_upper
        hmix_interp = xr.where(
            (theta_upper - theta_lower - threshold_upper + threshold_lower) != 0
            , hmix_interp, z_upper
        )
        # Assign interpolated values where valid_points is True, otherwise set to zmax
        hmix = xr.where(valid_points, hmix_interp, zmax)
        
        return hmix.round(3)
    except Exception:
        print(f"_hmix_interpolate failed\n{traceback.format_exc()}")
        return


def _hmix(
        dim_z: str,
        theta_v: xr.DataArray, 
        theta_v_tilde: xr.DataArray, 
        threshold_hmix: float = 0.2, 
        zmax: float = 3e3, 
        interpolate: bool = True, 
        verbose: bool = True
    ):
    """
    Compute the mixed layer height (hmix).
    Returns the lowest altitude `z` above `Zmin` where the virtual potential temperature 
    `θv` exceeds its mass-weighted average from `Zmin` to `z`. This defines the 
    mixed layer height.
    
    Based on Rochetin et al. (2021).
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.
    
    theta_v : xr.DataArray
        Virtual potential temperature [K].

    theta_v_tilde : xr.DataArray
        Virtual potential temperature mass-weighted average [K].
    
    threshold_hmix : float, default = 0.2

    zmax : float, default = 3000
        Limit altitude for the vertical average of theta_v

    interpolate : bool, optional
        If True, interpolate `hmix` for smoother vertical resolution.
        Default is False.
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    hmix : xr.DataArray, shape (t,x,y)
        Mixed layer height in meters.
    """
    try:
        z = theta_v[dim_z]
        
        # Clamp zmax to actual z range
        zmax = min(zmax, float(z[-1].values)) # In case zmax > z.max()

        if verbose:
            start_time = timeit.time()
            print(f"hmix (interpolate {interpolate})...", end="\r")
        
        if interpolate:
            # Threshold for each level "z" (t,y,x)
            threshold_theta_v = theta_v_tilde + threshold_hmix
            
            hmix = _hmix_interpolate(
                    dim_z = dim_z,
                    theta_v = theta_v,
                    threshold_theta_v = threshold_theta_v,
                    zmax=zmax
                    )
        else:
            # Threshold for each level "z" (t,y,x)
            threshold_theta_v = theta_v_tilde + threshold_hmix
            
            # Boolean array where condition is met
            mask = theta_v >= threshold_theta_v
            
            # Find the first altitude z that satisfies the condition for each (t,y,x) point
            hmix = z.where(mask).min(dim=dim_z)

            # If mask was never satisfied, fall back to max z
            hmix = hmix.where(hmix.notnull(), zmax)

        # DataArray
        hmix.attrs = {"long_name": "Mixed layer height", "units" : "m"}
        hmix = hmix.rename("hmix")

        if verbose:
            end_time = timeit.time()
            print(f"hmix (interpolate {interpolate})... Done "+
                f"\t({end_time - start_time:.2f}s)")    
            
        return hmix.round(2)
    except Exception:
        print(f"_hmix failed\n{traceback.format_exc()}")
        return
    

def _hmix_alltimes(
        dim_x: str, 
        dim_y: str,
        dim_z: str,
        dim_time: str,
        theta_v: xr.DataArray, 
        theta_v_tilde: xr.DataArray, 
        threshold_hmix: float = 0.2, 
        zmax: float = 3e3, 
        interpolate: bool = True, 
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Compute the mixed layer height (hmix).
    Returns the lowest altitude `z` above `Zmin` where the virtual potential temperature 
    `θv` exceeds its mass-weighted average from `Zmin` to `z`. This defines the 
    mixed layer height.
    
    Based on Rochetin et al. (2021).
    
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
        
    theta_v : xr.DataArray, shape(t, z, y, x)
        Virtual potential temperature [K].

    theta_v_tilde : xr.DataArray, shape(t, z, y, x)
        Virtual potential temperature mass-weighted average [K].
    
    threshold_hmix : float, default = 0.2

    zmax : float, default = 3000
        Limit altitude for the vertical average of theta_v

    interpolate : bool, optional
        If True, interpolate `hmix` for smoother vertical resolution.
        Default is False.
    
    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.
    
    Returns
    -------
    hmix : xr.DataArray, shape (t,x,y)
        Mixed layer height in meters.
    """
    try:
        x = theta_v[dim_x]
        y = theta_v[dim_y]
        time = theta_v[dim_time]
        
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc=f"hmix (interpolate {interpolate})")
            else:
                start_time = timeit.time()
                print(f"hmix (interpolate {interpolate})...", end="\r")
        
        hmix = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=float),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "hmix",
            attrs = {
                "long_name": f"Mixed layer height",
                "units": "m",
                "interpolated": interpolate,
            }
        )
        
        for t in range(len(time)):
            hmix[{dim_time: t}] = _hmix(
                dim_z = dim_z,
                theta_v = theta_v.isel({dim_time: t}),
                theta_v_tilde = theta_v_tilde.isel({dim_time: t}),
                threshold_hmix = threshold_hmix,
                zmax = zmax,
                interpolate = interpolate,
                verbose = False
                )
            if verbose and progress_bar:
                pbar.update(1)
        
        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"hmix (interpolate {interpolate})... Done "+
                    f"\t({end_time - start_time:.2f}s)")
            
        return hmix
    except Exception:
        print(f"_hmix_alltimes failed\n{traceback.format_exc()}")
        return


def _interp_z1D(
        dim_z: str, 
        variable: xr.DataArray,
        z_interp: float
    ):
    """
    Linearly interpolate a 3D variable (z, y, x) at a given altitude.
    Performs a vertical linear interpolation of the input variable to extract its
    value at the specified altitude `z_interp`.
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.

    variable : xr.DataArray, shape(z, y, x)
        Variable to interpolate along the vertical axis.
    
    z_interp : float
        Target altitude at which to interpolate the variable.
    
    Returns
    -------
    interp_var : xr.DataArray, shape(y, x)
        Interpolated values of the variable at the specified altitude.
    """
    try:
        z = variable[dim_z]

        if z_interp < z[0] or z_interp > z[-1]:
            raise ValueError(f"z_interp={z_interp} est hors de l'intervalle"+
                             f"[{z[1].item()}, {z[-1].item()}]")
        
        # Find [zlower; zupper] indexes around z_interp
        z_index_upper = (z >= z_interp).argmax(dim=dim_z)  # First z >= z_interp
        z_index_lower = z_index_upper - 1  # First lower z 
        
        # Select variable and z values corresponding
        z_upper = z.isel({dim_z: z_index_upper})
        z_lower = z.isel({dim_z: z_index_lower})
        var_upper = variable.isel({dim_z: z_index_upper})
        var_lower = variable.isel({dim_z: z_index_lower})
        
        # Linear interpolation: var_interp = var_low + (z_interp - z1) * (var_up - var_low) / (zup - zlow) 
        interp_var = var_lower + (z_interp - z_lower) * (var_upper - var_lower) / (z_upper - z_lower)
        
        return interp_var
    except Exception:
        print(f"_interp_z1D failed\n{traceback.format_exc()}")
        return


def _interp_z2D(
        dim_z: str, 
        variable: xr.DataArray, 
        z_interp: xr.DataArray
    ):
    """
    Linearly interpolate a 3D variable (z, y, x) at given altitudes 
    for each (y, x) points. For each horizontal point (y, x), this 
    function performs vertical linear interpolation to estimate the 
    value of the input variable at the specified altitude.
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.
        
    variable : xr.DataArray, shape(z, y, x)
        Variable to interpolate along the vertical axis.
    
    z_interp : xr.DataArray, shape(y, x)
        Target interpolation altitude for each horizontal location.
    
    Returns
    -------
    interp_var : xr.DataArray, shape(y, x)
        Interpolated values of the variable at the given altitude 
        at each (y, x) point.
    """
    try:
        z = variable[dim_z]

        # Clip z_interp to valid z range (handles cases where hmix = zmax > z[-1])
        z_interp = z_interp.clip(min=float(z[0].values), max=float(z[-1].values))
        if (z_interp < z[0]).any() or (z_interp > z[-1]).any():
            raise ValueError(f"Certain z_interp values are out of the interval"+
                             f"[{z[0]}; {z[-1]}]")
        
        # Find [zlower; zupper] indexes around z_interp
        z_index_upper = (z >= z_interp).argmax(dim=dim_z)  # First index z >= altitude
        z_index_lower = z_index_upper - 1  # First lower z index 
        # z_index_lower = (z_index_upper - 1).clip(min=0)  # First lower z index 
        
        # Select variable and z values corresponding
        z_upper = z.isel({dim_z: z_index_upper})
        z_lower = z.isel({dim_z: z_index_lower})
        var_upper = variable.isel({dim_z: z_index_upper})
        var_lower = variable.isel({dim_z: z_index_lower})
        
        # Linear interpolation: var_interp = var_low + (z_interp - z1) * (var_up - var_low) / (zup - zlow) 
        interp_var = var_lower + (z_interp - z_lower) * (var_upper - var_lower) / (z_upper - z_lower)
        
        return interp_var
    except Exception:
        print(f"_interp_z2D failed\n{traceback.format_exc()}")
        return


def _differentiate_yx_linear(
        variable: np.ndarray,
        y: np.ndarray, 
        x: np.ndarray
    ):
    """
    Compute spatial derivatives d(variable)/dx and d(variable)/dy 
    using central finite differences and forward/backward differences
    in a 2D linear domain.
     - Central differences for interior point
     - Forward/backward difference for boundary points.
    
    Parameters
    ----------
    variable : np.ndarray, shape(y, x)
        2D array of the variable to differentiate.
    
    y : np.ndarray, shape(y,)
        1D array of y-coordinate values.
    
    x : np.ndarray, shape(x,)
        1D array of x-coordinate values.
    
    Returns
    -------
    dvar_dy : np.ndarray, shape(y, x)
        Partial derivative of the variable with respect to y.
   
    dvar_dx : np.ndarray, shape(y, x)
        Partial derivative of the variable with respect to x.
    """
    # Check dimensions
    assert variable.shape == (len(y), len(x)), "The shape of 'variable' must match the lengths of 'y' and 'x'."
    dvar_dy = np.empty_like(variable, dtype=float)
    dvar_dx = np.empty_like(variable, dtype=float)
    dy = y[1] - y[0]  # Assumes uniform spacing
    dx = x[1] - x[0]
    
    # Central differences for interior points
    dvar_dy[1:-1, :] = (variable[2:, :] - variable[:-2, :]) / (2 * dy)
    dvar_dx[:, 1:-1] = (variable[:, 2:] - variable[:, :-2]) / (2 * dx)
    
    # Forward difference at the lower boundary (y = 0)
    dvar_dy[0, :] = (variable[1, :] - variable[0, :]) / dy
    
    # Backward difference at the upper boundary (y = -1)
    dvar_dy[-1, :] = (variable[-1, :] - variable[-2, :]) / dy
    
    # Forward difference at the left boundary (x = 0)
    dvar_dx[:, 0] = (variable[:, 1] - variable[:, 0]) / dx
    
    # Backward difference at the right boundary (x = -1)
    dvar_dx[:, -1] = (variable[:, -1] - variable[:, -2]) / dx
    
    return dvar_dy, dvar_dx


def _differentiate_yx_periodic_linear(
        variable: np.ndarray,
        y: np.ndarray, 
        x: np.ndarray
    ):
    """
    Compute spatial derivatives d(variable)/dx and d(variable)/dy using central finite differences
    in a 2D periodic linear domain.
     - Central differences
     - Assumes periodic boundary conditions in both x and y directions.
    
    Parameters
    ----------
    variable : np.ndarray, shape(y, x)
        2D array of the variable to differentiate.
    
    y : np.ndarray, shape(y,)
        1D array of y-coordinate values.
    
    x : np.ndarray, shape(x,)
        1D array of x-coordinate values.
    
    Returns
    -------
    dvar_dy : np.ndarray, shape(y, x)
        Partial derivative of the variable with respect to y.
    
    dvar_dx : np.ndarray, shape(y, x)
        Partial derivative of the variable with respect to x.
    """
    # Check dimensions
    assert variable.shape == (len(y), len(x)), "The shape of 'variable' must match the lengths of 'y' and 'x'."
    dvar_dy = np.empty_like(variable, dtype=float)
    dvar_dx = np.empty_like(variable, dtype=float)
    dy = y[1] - y[0]
    dx = x[1] - x[0]
    
    # Central finite differences (indexes = [y,x])
    dvar_dy[1:-1, :] = (variable[2:, :] - variable[:-2, :]) / (2 * dy)
    dvar_dx[:, 1:-1] = (variable[:, 2:] - variable[:, :-2]) / (2 * dx)
    
    # Boundaries: Upper (y=0) & Lower (y=-1) - Périodicité
    dvar_dy[0, :] = (variable[1, :] - variable[-1, :]) / (2 * dy)
    dvar_dy[-1, :] = (variable[0, :] - variable[-2, :]) / (2 * dy)
    
    # Boundaries: Left (x=0) & Right (x=-1) - Périodicité
    dvar_dx[:, 0] = (variable[:, 1] - variable[:, -1]) / (2 * dx)
    dvar_dx[:, -1] = (variable[:, 0] - variable[:, -2]) / (2 * dx)
    
    return dvar_dy, dvar_dx


def _UV_at_hmix(
        dim_z: str,
        hmix: xr.DataArray, 
        U: xr.DataArray, 
        V: xr.DataArray, 
        interpolate: bool = True, 
        verbose: bool = True
    ):
    """
    Return the horizontal wind components (U, V) at the mixed-layer height (hmix).
    Optionally interpolates the wind fields to the hmix altitude and can force recomputation
    of intermediate variables if needed.
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.

    hmix : xr.DataArray
        Mixed layed height [m].

    U : xr.DataArray
        X wind component [m/s].
    
    V : xr.DataArray
        V wind component [m/s].
    
    interpolate : bool, optional
        If True, interpolates U and V fields at the hmix altitude. Default is True.
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    U_at_hmix : xr.DataArray
        X-wind component at hmix.
    
    V_at_hmix : xr.DataArray
        Y-wind component at hmix.
    """
    try:
        if verbose:
                start_time = timeit.time()
                print(f"U_at_hmix, V_at_hmix (interpolate {interpolate})...", end="\r")

        z = U[dim_z]
        
        if interpolate:
            U_at_hmix = _interp_z2D(dim_z = dim_z, 
                                    variable = U, 
                                    z_interp = hmix)
            V_at_hmix = _interp_z2D(dim_z = dim_z,
                                    variable = V, 
                                    z_interp = hmix)
        else:
            # Find indices of z corresponding to hmix values (t,z,y,x)
            z_index = (z >= hmix).argmax(dim = dim_z)
            
            # Select corresponding U and V
            U_at_hmix = U.isel({dim_z: z_index})
            V_at_hmix = V.isel({dim_z: z_index})
            
        if verbose:
            end_time = timeit.time()
            print(f"U_at_hmix, V_at_hmix (interpolate {interpolate})... Done "+
                f"\t({end_time - start_time:.2f}s)")
        
        U_at_hmix.attrs = {"long_name" : f"x wind component at mixed layer height (interpolate {interpolate})", "units" : "m/s"}
        V_at_hmix.attrs = {"long_name" : f"y wind component at mixed layer height (interpolate {interpolate})", "units" : "m/s"}
        U_at_hmix = U_at_hmix.rename("U_at_hmix")
        V_at_hmix = V_at_hmix.rename("V_at_hmix")
            
        return U_at_hmix.round(3), V_at_hmix.round(3)
    except Exception:
        print(f"_UV_at_hmix failed\n{traceback.format_exc()}")
        return
    

def _UV_at_hmix_alltimes(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        hmix: xr.DataArray, 
        U: xr.DataArray, 
        V: xr.DataArray, 
        interpolate: bool = True, 
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Return the horizontal wind components (U, V) at the mixed-layer height (hmix).
    Optionally interpolates the wind fields to the hmix altitude and can force recomputation
    of intermediate variables if needed.
    For all timestep.
    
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

    hmix : xr.DataArray, shape (t,x,y)
        Mixed layed height [m].

    U : xr.DataArray, shape(t, z, y, x)
        X wind component [m/s].
    
    V : xr.DataArray, shape(t, z, y, x)
        V wind component [m/s].
    
    interpolate : bool, optional
        If True, interpolates U and V fields at the hmix altitude. Default is True.
    
    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.
    
    Returns
    -------
    U_at_hmix : xr.DataArray, shape (t,x,y)
        X-wind component at hmix.
    
    V_at_hmix : xr.DataArray, shape (t,x,y)
        Y-wind component at hmix.
    """
    try:
        x = U[dim_x]
        y = U[dim_y]
        time = U[dim_time]

        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, desc=f"U_at_hmix, V_at_hmix (interpolate {interpolate})")
            else:
                start_time = timeit.time()
                print(f"U_at_hmix, V_at_hmix (interpolate {interpolate})...", end="\r")
        
        U_at_hmix = xr.DataArray(data = np.zeros((len(time), len(y), len(x)), dtype=float),
                                dims = (dim_time, dim_y, dim_x),
                                coords = {dim_time: time, dim_y: y, dim_x: x},
                                name = "U_at_hmix",
                                attrs = {"long_name" : "x wind component at mixed layer height", 
                                         "units" : "m/s"}
        )
        V_at_hmix = xr.DataArray(data = np.zeros((len(time), len(y), len(x)), dtype=float),
                                dims = (dim_time, dim_y, dim_x),
                                coords = {dim_time: time, dim_y: y, dim_x: x},
                                name = "V_at_hmix",
                                attrs = {"long_name" : "y wind component at mixed layer height", 
                                         "units" : "m/s"}
        )
        
        for t in range(len(time)):
            (U_at_hmix[{dim_time: t}],
             V_at_hmix[{dim_time: t}]) = _UV_at_hmix(
                 dim_z=dim_z, 
                 hmix=hmix.isel({dim_time: t}), 
                 U=U.isel({dim_time: t}),
                 V=V.isel({dim_time: t}),
                 interpolate=interpolate,
                 verbose=False,
                 )
            
            if verbose and progress_bar:
                pbar.update(1)
        
        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"U_at_hmix, V_at_hmix (interpolate {interpolate})... Done "+
                    f"\t({end_time - start_time:.2f}s)")
            
        return U_at_hmix, V_at_hmix
    except Exception:
        print(f"_UV_at_hmix_alltimes failed\n{traceback.format_exc()}")
        return


def _UV_mix(
        dim_z: str,
        U: xr.DataArray, 
        V: xr.DataArray, 
        rho: xr.DataArray, 
        hmix: xr.DataArray, 
        interpolate: bool = True, 
        verbose: bool = True
    ):
    """
    Return the mass-weighted average horizontal wind (U, V) between z0 and hmix.
    Used to compute horizontal advection terms.
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.
    
    U : xr.DataArray, shape (x,y,z)
        X wind component [m/s].

    V : xr.DataArray, shape (x,y,z)
        Y wind component [m/s].
    
    rho : xr.DataArray, shape (x,y,z)
        Density [kg/m3].
    
    hmix : xr.DataArray, shape (x,y)
        Mixed layed height [m].
    
    interpolate : bool, default True
        If True, interpolates U and V before averaging. Default is True.
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    Umix : xr.DataArray, shape (x,y)
        Mass-weighted average X-wind component between z0 and hmix.
    
    Vmix : xr.DataArray, shape (x,y)
        Mass-weighted average Y-wind component between z0 and hmix.
    """
    try:
        if verbose:
            start_time = timeit.time()
            print(f"Umix, Vmix (interpolate {interpolate})...", end="\r")
        
        z = U[dim_z]
        dz = util._dz(z)
        dz_3d = dz.broadcast_like(U) # Broadcast to match U dims

        # Build vertical mask (x,y,z)
        mask = z <= hmix

        # Apply mask, new arrays between 0 and z <= hmix
        U_masked = U.where(mask)
        V_masked = V.where(mask)
        rho_masked = rho.where(mask)
        dz_masked = dz_3d.where(mask)
        
        # Mass-weighted vertical integrals
        U_int = (U_masked * rho_masked * dz_masked).sum(dim=dim_z)
        V_int = (V_masked * rho_masked * dz_masked).sum(dim=dim_z)
        rho_int = (rho_masked * dz_masked).sum(dim=dim_z)
        
        if interpolate:
            U_at_hmix = _interp_z2D(
                dim_z = dim_z,
                variable = U,
                z_interp = hmix
            )
            V_at_hmix = _interp_z2D(
                dim_z = dim_z,
                variable = V,
                z_interp = hmix
            )
            rho_at_hmix = _interp_z2D(
                dim_z = dim_z,
                variable = rho,
                z_interp = hmix
            )
            z_index = (z > hmix).argmax(dim=dim_z)
            z_index = xr.where(z_index > 0, z_index, 1)  # Safety in case condition is True everywhere
            z_at_hmix = z.isel({dim_z: z_index - 1})
            dz_at_hmix = hmix - z_at_hmix   # (x,y)
            
            U_interp = U_at_hmix * rho_at_hmix * dz_at_hmix
            V_interp = V_at_hmix * rho_at_hmix * dz_at_hmix
            rho_interp = rho_at_hmix * dz_at_hmix

            U_int = U_int + U_interp
            V_int = V_int + V_interp
            rho_int = rho_int + rho_interp

        # Mixed-layer mass weighted average wind
        Umix = U_int / rho_int
        Vmix = V_int / rho_int
        
        Umix.attrs = {
            "long_name" : f"x wind component mixed layer mass-weighted average (interpolate {interpolate})", 
            "units" : "m/s",
        }
        Vmix.attrs = {
            "long_name" : f"y wind component mixed layer mass-weighted average (interpolate {interpolate})", 
            "units" : "m/s",
        }
        
        Umix = Umix.rename("Umix")
        Vmix = Vmix.rename("Vmix")
            
        if verbose:
            end_time = timeit.time()
            print(f"Umix, Vmix (interpolate {interpolate})... Done "+
                f"\t({end_time - start_time:.2f}s)")
            
        return Umix.round(3), Vmix.round(3)
    except Exception:
        print(f"_UV_mix failed\n{traceback.format_exc()}")
        return None, None


def _UV_mix_alltimes(
        dim_x:str,
        dim_y: str,
        dim_z: str, 
        dim_time: str, 
        U: xr.DataArray, 
        V: xr.DataArray, 
        rho: xr.DataArray, 
        hmix: xr.DataArray, 
        interpolate: bool = True,
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Return the mass-weighted average horizontal wind (U, V) between z0 and hmix.
    Used to compute horizontal advection terms.
    Based on Rochetin et al. (2021)
    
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
    
    U : xr.DataArray, shape(t, z, y, x)
        X wind component [m/s].

    V : xr.DataArray, shape(t, z, y, x)
        Y wind component [m/s].
    
    rho : xr.DataArray, shape(t, z, y, x)
        Density [kg/m3].
    
    hmix : xr.DataArray, shape (t,x,y)
        Mixed layed height [m].
    
    interpolate : bool, optional
        If True, interpolates U and V before averaging. Default is True.
    
    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.
    
    Returns
    -------
    Umix : xr.DataArray, shape (t,x,y)
        Mass-weighted average X-wind component between z0 and hmix.
    
    Vmix : xr.DataArray, shape (t,x,y)
        Mass-weighted average Y-wind component between z0 and hmix.
    """
    try:
        x = U[dim_x]
        y = U[dim_y]
        time = U[dim_time]

        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, desc=f"Umix, Vmix (interpolate {interpolate})")
            else:
                start_time = timeit.time()
                print(f"Umix, Vmix (interpolate {interpolate})...", end="\r")

        Umix = xr.DataArray(data = np.zeros((len(time), len(y), len(x)), dtype=float),
                                dims = (dim_time, dim_y, dim_x),
                                coords = {dim_time: time, dim_y: y, dim_x: x},
                                name = "Umix",
                                attrs = {"long_name" : "X wind component mixed layer mass-weighted average (interpolated)", 
                                         "units" : "m/s"}
        )
        Vmix = xr.DataArray(data = np.zeros((len(time), len(y), len(x)), dtype=float),
                                dims = (dim_time, dim_y, dim_x),
                                coords = {dim_time: time, dim_y: y, dim_x: x},
                                name = "Vmix",
                                attrs = {"long_name" : "Y wind component mixed layer mass-weighted average (interpolated)", 
                                         "units" : "m/s"}
        )

        for t in range(len(time)):
            (Umix[{dim_time: t}], 
             Vmix[{dim_time: t}]) = _UV_mix(
                 dim_z = dim_z, 
                 U = U.isel({dim_time: t}),
                 V = V.isel({dim_time: t}),
                 rho = rho.isel({dim_time: t}),
                 hmix= hmix.isel({dim_time: t}),
                 interpolate=interpolate,
                 verbose=False)
            if verbose and progress_bar:
                pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"Umix, Vmix (interpolate {interpolate})... Done "+
                    f"\t({end_time - start_time:.2f}s)")
        
        return Umix, Vmix
    except Exception:
        print(f"_UV_mix_alltimes failed\n{traceback.format_exc()}")
        return


def _theta_v_mix(
        dim_z: str,
        hmix: xr.DataArray, 
        theta_v_tilde: xr.DataArray, 
        interpolate: bool = True,
        verbose: bool = True
    ):
    """
    Return the mass-weighted average of the virtual potential temperature (θv) in the mixed layer.
    Integrated from the surface (first z value) to hmix, used to compute horizontal advection of θv_mix.
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.

    hmix : xr.DataArray, shape (t,x,y)
        Mixed layer height in meters.
    
    theta_v_tilde : xr.DataArray, shape (t,x,y)
        Virtual potential temperature mass-weighted average [K].
    
    interpolate : bool, optional
        If True, interpolates the value at hmix before averaging. 
        Default is True.
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    theta_v_mix : xr.DataArray
        Mass-weighted average virtual potential temperature in the mixed layer.
    """
    try:
        if verbose:
            start_time = timeit.time()
            print(f"theta_v_mix (interpolate {interpolate})...", end="\r")

        z = theta_v_tilde[dim_z]
        
        if interpolate:
            theta_v_mix = _interp_z2D(dim_z = dim_z, 
                                      variable = theta_v_tilde, 
                                      z_interp = hmix)
        else:
            # Find indices of first z >= hmix
            z_index = (z >= hmix).argmax(dim=dim_z)
            
            # Select corresponding theta_v_tilde = theta_v_mix
            theta_v_mix = theta_v_tilde.isel({dim_z: z_index}).copy(deep=True)
        
        theta_v_mix.attrs = {"long_name" : ("Virtual potential temperature mass"+
                                            "weighted average in the mixed layer"+
                                            f"(interpolate {interpolate})"),
                                            "units" : "m/s"}
        theta_v_mix = theta_v_mix.rename("theta_v_mix")
            
        if verbose:
            end_time = timeit.time()
            print(f"theta_v_mix (interpolate {interpolate})... Done "+
                f"\t({end_time - start_time:.2f}s)")
                
        return theta_v_mix.round(3)
    except Exception:
        print(f"_theta_v_mix failed\n{traceback.format_exc()}")
        return
    

def _theta_v_mix_alltimes(
        dim_x:str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        hmix: xr.DataArray,
        theta_v_tilde: xr.DataArray,
        interpolate: bool = True,
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Return the mass-weighted average of the virtual potential temperature (θv) in the mixed layer.
    Integrated from the surface (first z value) to hmix, used to compute horizontal advection of θv_mix.
    Based on Rochetin et al. (2021)
    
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

    hmix : xr.DataArray, shape (t,x,y)
        Y grid [m].
    
    theta_v_tilde : xr.DataArray, shape (t,x,y)
        Virtual potential temperature mass-weighted average [K].
    
    interpolate : bool, optional
        If True, interpolates θv_mix before averaging. Default is True.
    
    verbose : bool, optional
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.

    Returns
    -------
    theta_v_mix : xr.DataArray, shape (t,x,y)
        Mass-weighted average virtual potential temperature in the mixed layer.
    """
    try:
        x = hmix[dim_x]
        y = hmix[dim_y]
        time = hmix[dim_time]

        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc=f"theta_v_mix (interpolate {interpolate})")
            else:
                start_time = timeit.time()
                print(f"theta_v_mix (interpolate {interpolate})...", end="\r")
        
        theta_v_mix = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=float),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "theta_v_mix",
            attrs = {
                "long_name": "Virtual potential temperature mass-weighted"
                + "average over hmix",
                "units":"m",
                "interpolated": interpolate,
            }
        )
        
        for t in range(len(time)):
            theta_v_mix[{dim_time: t}] = _theta_v_mix(
                dim_z=dim_z,
                hmix=hmix.isel({dim_time: t}),
                theta_v_tilde=theta_v_tilde.isel({dim_time: t}),
                interpolate=interpolate,
                verbose=False
                )
            if verbose and progress_bar:
                pbar.update(1)
        
        if verbose:
                if progress_bar:
                    pbar.close()
                else:
                    end_time = timeit.time()
                    print(f"theta_v_mix (interpolate {interpolate})... Done"+
                        f"\t({end_time - start_time:.2f}s)")
        
        return theta_v_mix
    except Exception:
        print(f"_theta_v_mix failed\n{traceback.format_exc()}")
        return


def _hadv_flux_yx_periodic(
        theta: np.ndarray,
        U: np.ndarray,
        V: np.ndarray,
        y: np.ndarray,
        x: np.ndarray,
    ):
    """
    Compute horizontal advection as a flux-difference (import-left minus import-right)
    scheme, using the wind at neighboring points rather than at the center point.

    For each axis, e.g. x with points ... 2, 3, 4 ... (3 = center):

        adv_x[3] = -( U[2]*(T[2]-T[3])/dx - U[4]*(T[4]-T[3])/dx )

    i.e. "what U2 imports into 3 from the left" minus "what U4 imports into 3 from the right".
    Periodic boundary conditions in both directions (implemented via np.roll).

    Parameters
    ----------
    theta : np.ndarray, shape (y, x)
        Variable being advected (e.g. theta_v_mix).
    U : np.ndarray, shape (y, x)
        Wind component in x.
    V : np.ndarray, shape (y, x)
        Wind component in y.
    y, x : np.ndarray, shape (y,), (x,)
        Coordinate vectors (assumed regularly spaced).

    Returns
    -------
    adv_x, adv_y : np.ndarray, shape (y, x)
        Advection contribution from each direction (already includes the leading minus sign,
        so hadv = adv_x + adv_y).
    """
    dy = y[1] - y[0]
    dx = x[1] - x[0]

    # --- x-direction (axis=1) ---
    T_left_x  = np.roll(theta, shift=1,  axis=1)   # point i-1
    T_right_x = np.roll(theta, shift=-1, axis=1)   # point i+1
    U_left    = np.roll(U,     shift=1,  axis=1)
    U_right   = np.roll(U,     shift=-1, axis=1)

    # imported_left_x  = U_left  * (T_left_x  - theta) / dx
    # imported_right_x = U_right * (T_right_x - theta) / dx
    # adv_x = -(imported_left_x - imported_right_x)

    adv_x = ((U_left * T_left_x) - (U_right * T_right_x) - (theta * (U_left - U_right))) / dx

    # --- y-direction (axis=0) ---
    T_left_y  = np.roll(theta, shift=1,  axis=0)   # point j-1
    T_right_y = np.roll(theta, shift=-1, axis=0)   # point j+1
    V_left    = np.roll(V,     shift=1,  axis=0)
    V_right   = np.roll(V,     shift=-1, axis=0)

    # imported_left_y  = V_left  * (T_left_y  - theta) / dy
    # imported_right_y = V_right * (T_right_y - theta) / dy
    # adv_y = - (imported_left_y - imported_right_y)

    adv_y = ((V_left * T_left_y) - (V_right * T_right_y) - (theta * (V_left - V_right))) / dy

    return adv_x, adv_y


def _hadv_thtv_mix(
        dim_x: str, 
        dim_y: str,
        Umix: xr.DataArray, 
        Vmix: xr.DataArray, 
        theta_v_mix: xr.DataArray, 
        periodic: bool, 
        test: bool = False, 
        verbose: bool = True
    ):
    """
    Compute the horizontal advection of virtual potential temperature (θv).
    This term is used to identify gust fronts.
    
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    Umix : xr.DataArray
        Mass-weighted average X-wind component between z0 and hmix.
    
    Vmix : xr.DataArray
        Mass-weighted average Y-wind component between z0 and hmix.
    
    theta_v_mix : xr.DataArray
        Virtual potential temperature mass-weighted average over hmix [K].

    periodic : bool
        Set to True if periodic domain.
    
    test : bool, optional
        If True, returns additional variables for testing/debugging. Default is False.
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    hadv_thtv_mix : xr.DataArray
        Horizontal advection of θv_mix, in K/s.
    """
    try:
        if verbose:
            start_time = timeit.time()
            print(f"Horizontal advection of theta_v_mix...", end="\r")

        x = theta_v_mix[dim_x]
        y = theta_v_mix[dim_y]
        
        if periodic:
            dtht_dy, dtht_dx = _differentiate_yx_periodic_linear(
                                        variable = theta_v_mix.values,
                                        y = y.values,
                                        x = x.values
                                        )
            dtheta_dy = xr.DataArray(dtht_dy, dims=theta_v_mix.dims, coords=theta_v_mix.coords)
            dtheta_dx = xr.DataArray(dtht_dx, dims=theta_v_mix.dims, coords=theta_v_mix.coords)
            hadv_thtv_mix = - (Umix * dtheta_dx + Vmix * dtheta_dy)

            # adv_x_np, adv_y_np = _hadv_flux_yx_periodic(
            #                             theta = theta_v_mix.values,
            #                             U = Umix.values,
            #                             V = Vmix.values,
            #                             y = y.values,
            #                             x = x.values
            #                             )
            # adv_x = xr.DataArray(adv_x_np, dims=theta_v_mix.dims, coords=theta_v_mix.coords)
            # adv_y = xr.DataArray(adv_y_np, dims=theta_v_mix.dims, coords=theta_v_mix.coords)

            # hadv_thtv_mix = adv_x + adv_y
        else:
            dtheta_dx = theta_v_mix.differentiate(dim_x)
            dtheta_dy = theta_v_mix.differentiate(dim_y)
            # dtheta_dy, dtheta_dx = _differentiate_yx_linear(
            #                             variable = theta_v_mix.values,
            #                             y = y.values, 
            #                             x = x.values)
            
            # Horizontal advection term
            hadv_thtv_mix = - (Umix * dtheta_dx + Vmix * dtheta_dy)
        
        hadv_thtv_mix.attrs = {"long_name" : f"Horizontal advection of theta_v_mix"
                                   , "units" : "K/s",}
        hadv_thtv_mix = hadv_thtv_mix.rename("hadv_thtv_mix")
        
        if verbose:
            end_time = timeit.time()
            print(f"Horizontal advection of theta_v_mix... Done "+
                f"\t({end_time - start_time:.2f}s)")
        
        if test:
            return dtheta_dx, dtheta_dy, hadv_thtv_mix
            # return adv_x, adv_y, hadv_thtv_mix
        else:
            return hadv_thtv_mix
    except Exception:
        print(f"_hadv_thtv_mix failed\n{traceback.format_exc()}")
        return
    

def _hadv_thtv_mix_alltimes(
        dim_x: str, 
        dim_y: str, 
        dim_time: str,
        Umix: xr.DataArray, 
        Vmix: xr.DataArray, 
        theta_v_mix: xr.DataArray, 
        periodic: bool,
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Compute the horizontal advection of virtual potential temperature (θv).
    This term is used to identify gust fronts.
    
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    dim_time : str
        Name of the time dimension.

    Umix : xr.DataArray, shape (t,x,y)
        Mass-weighted average X-wind component between z0 and hmix.
    
    Vmix : xr.DataArray, shape (t,x,y)
        Mass-weighted average Y-wind component between z0 and hmix.
    
    theta_v_mix : xr.DataArray, shape (t,x,y)
        Virtual potential temperature mass-weighted average over hmix [K].

    periodic : bool
        Set to True if periodic domain.
    
    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.
    
    Returns
    -------
    h_adv_theta_v_mix : xr.DataArray, shape (t,x,y)
        Horizontal advection of θv_mix, in K/s.
    """
    try:
        x = theta_v_mix[dim_x]
        y = theta_v_mix[dim_y]
        time = theta_v_mix[dim_time]

        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True,
                            desc="Horizontal advection of theta_v_mix")
            else:
                start_time = timeit.time()
                print("Horizontal advection of theta_v_mix...", end="\r")

        hadv_thtv_mix = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=float),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "hadv_thtv_mix",
            attrs = {"long_name": "Horizontal advection of theta_v_mix",
                    "units": "K/s"}
        )
        for t in range(len(time)):
            hadv_thtv_mix[{dim_time: t}] = _hadv_thtv_mix(
                dim_x = dim_x,
                dim_y = dim_y,
                Umix = Umix.isel({dim_time: t}),
                Vmix = Vmix.isel({dim_time: t}),
                theta_v_mix = theta_v_mix.isel({dim_time: t}),
                periodic = periodic,
                test = False,
                verbose = False
            )
            if verbose and progress_bar:
                pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print("Horizontal advection of theta_v_mix... Done "+
                    f"\t({end_time - start_time:.2f}s)")
                
        return hadv_thtv_mix
    except Exception:
        print(f"_h_adv_theta_v_mix failed\n{traceback.format_exc()}")
        return


def _divUV_mix(
    dim_x: str,
    dim_y: str,
    dim_z: str,
    U: xr.DataArray,
    V: xr.DataArray,
    rho: xr.DataArray,
    hmix: xr.DataArray,
    interpolate: bool = True,
    verbose: bool = True,
    ):
    """
    Compute the mass-weighted
    average horizontal wind divergence in hmix.
    U and V must share same grid and aligment.
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.

    dim_y : str
        Name of the y dimension.

    dim_z : str
        Name of the z dimension.

    U : xr.DataArray, shape (x,y,z)
        X wind component [m/s].
    
    V : xr.DataArray, shape (x,y,z)
        Y wind component [m/s].
    
    rho : xr.DataArray, shape (x,y,z)
        Density [kg/m3].

    hmix : xr.DataArray, shape (x,y)
        Mixed layer height in meters.
    
    interpolate : bool, default True
        If True, interpolates the value at hmix before averaging.
        Default is True.
    
    verbose : bool, default True
        If True print details.

    Returns
    -------
    divUV : xr.DataArray, shape (x,y,z)
        Horizontal wind divergence.

    divUV_mix : xr.DataArray, shape (x,y)
        Mass-weighted average horizontal wind divergence in hmix.
    """
    try:
        if verbose:
            start_time = timeit.time()
            print(f"divUV_mix (interpolate {interpolate})...", end="\r")
        
        z = U[dim_z]
        dz = util._dz(z)
        dz_3d = dz.broadcast_like(U) # Broadcast to match U dims

        divUV = (U.differentiate(dim_x) + V.differentiate(dim_y))

        # Build vertical mask (x,y,z)
        mask = z <= hmix

        # Apply mask, new arrays between 0 and z <= hmix
        divUV_masked = divUV.where(mask)
        rho_masked = rho.where(mask)
        dz_masked = dz_3d.where(mask)
        
        # Mass-weighted vertical integrals
        divUV_int = (divUV_masked * rho_masked * dz_masked).sum(dim=dim_z)
        rho_int = (rho_masked * dz_masked).sum(dim=dim_z)
        
        if interpolate:
            divUV_at_hmix = _interp_z2D(
                dim_z = dim_z,
                variable = divUV,
                z_interp = hmix
            )
            rho_at_hmix = _interp_z2D(
                dim_z = dim_z,
                variable = rho,
                z_interp = hmix
            )
            # dz between z(closest below hmix) and hmix
            z_index = (z > hmix).argmax(dim=dim_z)
            z_index = xr.where(z_index > 0, z_index, 1)  # Safety in case condition is True everywhere
            z_at_hmix = z.isel({dim_z: z_index - 1})
            dz_at_hmix = hmix - z_at_hmix   # (x,y)
            
            # mass weighted average between z(closest below hmix) and hmix
            divUV_interp = divUV_at_hmix * rho_at_hmix * dz_at_hmix
            rho_interp = rho_at_hmix * dz_at_hmix
            
            # Add the value to total mass-weighted average
            divUV_int = divUV_int + divUV_interp
            rho_int = rho_int + rho_interp

        # Mixed-layer mass weighted average horizontal wind divergence
        divUV_mix = divUV_int / rho_int

        divUV = xr.DataArray(
            data    = divUV.values,
            dims    = U.dims,
            coords  = U.coords,
            name    = "divUV",
            attrs   = {
                "long_name" : f"Horizontal wind divergence", 
                "units":""}
            )
        divUV_mix = xr.DataArray(
            data    = divUV_mix.values,
            dims    = hmix.dims,
            coords  = hmix.coords,
            name    = "divUV_mix",
            attrs   = {
                "long_name" : ("Horizontal wind divergence mixed-layer "
                               + f"mass weighted average (interpolate {interpolate})"), 
                "units":"/s"}
            )
        
        if verbose:
            end_time = timeit.time()
            print(f"divUV_mix (interpolate {interpolate})... Done "+
                f"\t({end_time - start_time:.2f}s)")

        return divUV, divUV_mix
    except Exception:
        print(f"_divUV_mix failed\n{traceback.format_exc()}")
        return


def _divUV_mix_alltimes(
        dim_x:str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        U: xr.DataArray,
        V: xr.DataArray,
        rho: xr.DataArray,
        hmix: xr.DataArray,
        interpolate: bool = True,
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Compute the mass-weighted
    average horizontal wind divergence in hmix.
    U and V must share same grid and aligment.
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.

    dim_y : str
        Name of the y dimension.

    dim_z : str
        Name of the z dimension.

    U : xr.DataArray, shape (x,y,z,time)
        X wind component [m/s].
    
    V : xr.DataArray, shape (x,y,z,time)
        Y wind component [m/s].
    
    rho : xr.DataArray, shape (x,y,z,time)
        Density [kg/m3].

    hmix : xr.DataArray, shape (x,y,time)
        Mixed layer height in meters.
    
    interpolate : bool, default True
        If True, interpolates the value at hmix before averaging.
        Default is True.
    
    verbose : bool, default True
        If True print details.

    progress_bar : bool, default True
        If True and verbose True print progress_bar.

    Returns
    -------
    divUV : xr.DataArray, shape (x,y,z,time)
        Horizontal wind divergence.

    divUV_mix : xr.DataArray, shape (x,y,time)
        Mass-weighted average horizontal wind divergence in hmix.
    """
    try:
        x = U[dim_x]
        y = U[dim_y]
        z = U[dim_z]
        time = U[dim_time]

        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc=f"divUV_mix (interpolate {interpolate})")
            else:
                start_time = timeit.time()
                print(f"divUV_mix (interpolate {interpolate})...", end="\r")
        
        divUV = xr.DataArray(
            data = np.zeros((len(time), len(z), len(y), len(x)), dtype=float),
            dims = (dim_time, dim_z, dim_y, dim_x),
            coords = {dim_time: time, dim_z: z, dim_y: y, dim_x: x},
            name = "divUV",
            attrs = {"long_name": "Horizontal wind divergence",
                    "units":"/s"}
        )
        divUV_mix = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=float),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "divUV_mix",
            attrs = {
                "long_name": f"Horizontal wind divergence mixed-layer"+
                f"mass weighted average",
                "units":"/s",
                "interpolated": interpolate,
            }
        )
        
        for t in range(len(time)):
            (divUV[{dim_time: t}],
             divUV_mix[{dim_time: t}]) = _divUV_mix(
                dim_x = dim_x,
                dim_y = dim_y,
                dim_z = dim_z,
                U = U.isel({dim_time: t}),
                V = V.isel({dim_time: t}),
                rho = rho.isel({dim_time: t}),
                hmix = hmix.isel({dim_time: t}),
                interpolate=interpolate,
                verbose=False,
                )
            if verbose and progress_bar:
                pbar.update(1)
        
        if verbose:
                if progress_bar:
                    pbar.close()
                else:
                    end_time = timeit.time()
                    print(f"divUV_mix (interpolate {interpolate})... Done"+
                        f"\t({end_time - start_time:.2f}s)")
        
        return divUV, divUV_mix
    except Exception:
        print(f"_divUV_mix_alltimes failed\n{traceback.format_exc()}")
        return


def _GUST(
    dim_x                   : str, 
    dim_y                   : str,
    hadv_thtv_mix           : xr.DataArray, 
    hadv_thtv_mix_threshold : float,
    divUV_mix               : xr.DataArray | None = None,
    divUV_mix_threshold     : float | None = None, 
    merge                   : bool | None = True,
    periodic                : bool | None = False,
    edge                    : bool | None = False, 
    verbose                 : bool | None = True,
    progress_bar            : bool | None = True,
    plot                    : bool | None = False,
    ):
    """
    Detect gust fronts based on Rochetin et al. (2021) 
    2 options:
    
    - hadv_thtv_mix < hadv_thtv_mix_threshold
    - If divUV_mix and divUV_mix_threshold given:
        - | hadv_thtv_mix | > hadv_thtv_mix_threshold
        -     divUV_mix < divUV_mix_threshold
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    hadv_thtv_mix : xr.DataArray, shape (x,y)
        Horizontal advection of virtual potential temperature (θv) [K/s].
    
    hadv_thtv_mix_threshold : float
        Threshold value used to detect gusts based on the advection of θv [K/s].

    divUV_mix : xr.DataArray, shape (x,y)
        Horizontal wind divergence mass-weighted average in the mixed layer [/s].
    
    divUV_mix_threshold : float
        Threshold value used to detect gusts based on divergence [/s].
    
    merge : bool, default True
        Set to True to merge adjacent objects.
        
    periodic : bool, default False
        Set to True if periodic array.
    
    edge : bool, default False
        False if x/y are cell centers (edges inferred by midpoints)
        True  if x/y are cell edges (no approximation)

    verbose : bool, default True
        If True print details.

    Returns
    -------
    GUST : np.ndarray, shape (x,y)
        Labeled gust labeled mask.
    
    nGUST : int
        Number of gusts detected.
    
    dGUST : float
        Number of gusts detected per m2.

    sUPtot : float
        Total GUST area [m²]
    
    sUPavg : float
        Mean area / updraft [m²]
    
    sUPstd : float
        Std of area / updraft [m²]
    """
    try:
        if verbose:
            start_time = timeit.time()
            print("GUST...", end="\r")
        # =========================
        #          Objects
        # =========================
        x = hadv_thtv_mix[dim_x].values
        y = hadv_thtv_mix[dim_y].values

        # Create binary mask for gusts
        if (divUV_mix is not None) and (divUV_mix_threshold is not None):
            crit1 = (np.abs(hadv_thtv_mix) > np.abs(hadv_thtv_mix_threshold))
            crit2 = (divUV_mix < divUV_mix_threshold)
            GUST_mask = crit1 & crit2
            
            if plot:
                fig, ax = plt.subplots(1,3, figsize=(35,10))
                ax1, ax2, ax3 = ax
                
                sc1 = ax1.pcolormesh(hadv_thtv_mix, cmap="RdBu_r", vmin=-2e-3, vmax=2e-3)
                # ax1.contour(crit1)
                # ax1.pcolormesh(np.ma.masked_where(~crit1, crit1), cmap="Greens", vmin=0, vmax=1)
                ax1.pcolormesh(np.ma.masked_where(crit1, np.ones_like(crit1)), 
                cmap="gray", vmin=0, vmax=1, alpha=0.7)
                cbar1 = fig.colorbar(sc1, ax=ax1, label="K/s")
                ax1.set_title(f"advection thtv_mix & np.abs() > {np.abs(hadv_thtv_mix_threshold)}")
                
                sc2 = ax2.pcolormesh(divUV_mix, cmap="RdBu_r", vmin=-2e-3, vmax=2e-3)
                # ax2.contour(crit2)
                # ax2.pcolormesh(np.ma.masked_where(~crit2, crit2), cmap="Greens", vmin=0, vmax=1)
                ax2.pcolormesh(np.ma.masked_where(crit2, np.ones_like(crit2)), 
                cmap="gray", vmin=0, vmax=1, alpha=0.7)
                cbar2 = fig.colorbar(sc2, ax=ax2, label="/s")
                ax2.set_title(f"divUV_mix & < {divUV_mix_threshold}")
                
                ax3.pcolormesh(GUST_mask > 0)
                ax3.set_title("GUST")
                fig.tight_layout()
                plt.show()
        else:
            GUST_mask = hadv_thtv_mix < hadv_thtv_mix_threshold

            if plot:
                fig, ax = plt.subplots(1,2,figsize=(25,10))
                ax1, ax2 = ax
                sc1 = ax1.pcolormesh(hadv_thtv_mix, cmap="RdBu_r", vmin=-2e-3, vmax=2e-3)
                # ax1.pcolormesh(np.ma.masked_where(~GUST_mask, GUST_mask), cmap="Greens", vmin=0, vmax=1)
                ax1.pcolormesh(np.ma.masked_where(GUST_mask, np.ones_like(GUST_mask)), 
                cmap="gray", vmin=0, vmax=1, alpha=0.5)
                cbar1 = fig.colorbar(sc1, ax=ax1, label="K/s")
                ax1.set_title(f"advection thtv_mix & < {hadv_thtv_mix_threshold}")
                ax2.pcolormesh(GUST_mask > 0)
                ax2.set_title("GUST")
                fig.tight_layout()
                plt.show()

        # Identify & count gusts
        GUST_labeled, _ = label(GUST_mask.values)
        
        # Merge adjacent objects
        if merge:
            GUST = util._merge_labels(GUST_labeled)
            if periodic:
                GUST = util._merge_labels_periodic(GUST)
        else:
            GUST = GUST_labeled
        
        # xr.DataArray
        GUST = xr.DataArray(
            data = GUST,
            dims = hadv_thtv_mix.dims,
            coords = hadv_thtv_mix.coords,
            name = "GUST",
            attrs = {
                "long_name": "Gusts labeled mask ",
                "units": "",
                "hadv_threshold": f"{hadv_thtv_mix_threshold} K/s"
            }
        )
        # Exclude background label 0
        labels = np.unique(GUST)
        labels = labels[labels != 0]
        nGUST = len(labels)

        # =========================
        #           Area
        # =========================
        dy = abs(y[-1] - y[0])
        dx = abs(x[-1] - x[0])
        domain_area = float((dx * dy).item())
        
        dGUST = nGUST / domain_area
        cell_area = compute_cell_area(x=x, y=y, edge=edge)
        sGUST = np.array([cell_area[GUST == lbl].sum() for lbl in labels])

        sGUSTtot = float(sGUST.sum()) if nGUST > 0 else 0.0
        sGUSTavg = float(sGUST.mean()) if nGUST > 0 else 0.0
        sGUSTstd = float(sGUST.std()) if nGUST > 0 else 0.0
        
        # =========================
        #           Attrs
        # =========================
        nGUST = xr.DataArray(
            data = nGUST,
            name = "nGUST",
            attrs = {"long_name": "Gust fronts number",
                    "units":""}
        )
        dGUST = xr.DataArray(
            data = dGUST,
            name = "dGUST",
            attrs = {"long_name": "Gust fronts spatial density",
                    "units":"/m2"}
        )
        sGUSTtot = xr.DataArray(
            data = sGUSTtot,
            name = "sGUSTtot",
            attrs = {"long_name": "Total GUST area",
                    "units":"m2"}
        )
        sGUSTavg = xr.DataArray(
            data = sGUSTavg,
            name = "sGUSTavg",
            attrs = {"long_name": "Mean area per GUST",
                    "units":"m2"}
        )
        sGUSTstd = xr.DataArray(
            data = sGUSTstd,
            name = "sGUSTstd",
            attrs = {"long_name": "Standard deviation of area per GUST",
                    "units":"m2"}
        )

        if verbose:
            end_time = timeit.time()
            print("GUST... Done "+
                f"\t({end_time - start_time:.2f}s)")
        
        return GUST, nGUST, dGUST, sGUSTtot, sGUSTavg, sGUSTstd
    except Exception:
        print(f"_GUST failed\n{traceback.format_exc()}")
        return 0, 0, 0, 0, 0, 0


def _GUST_alltimes(
    dim_x                   :str, 
    dim_y                   : str, 
    dim_time                : str, 
    hadv_thtv_mix           : xr.DataArray, 
    hadv_thtv_mix_threshold : float,
    divUV_mix               : xr.DataArray | None = None,
    divUV_mix_threshold     : float | None = None, 
    merge                   : bool | None = True,
    periodic                : bool | None = False,
    edge                    : bool | None = False, 
    verbose                 : bool | None = True,
    progress_bar            : bool | None = True
    ):
    """
    Detect gust fronts based on Rochetin et al. (2021) 
    2 options:
    
    - hadv_thtv_mix < hadv_thtv_mix_threshold
    - If divUV and divUV_mix_threshold given:
        - | hadv_thtv_mix | > hadv_thtv_mix_threshold
        -     divergence < divUV_mix_threshold
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.
    
    dim_time : str
        Name of the time dimension.
    
    hadv_thtv_mix : xr.DataArray, shape (x,y,t)
        Horizontal advection of virtual potential temperature (θv) [K/s].
    
    hadv_thtv_mix_threshold : float
        Threshold value used to detect gusts based on the advection of θv [K/s].

    divUV_mix : xr.DataArray, shape (x,y,t)
        Horizontal wind divergence mass-weighted average in the mixed layer [/s].
    
    divUV_mix_threshold : float
        Threshold value used to detect gusts based on divergence [/s].
    
    merge : bool, default False
        Set to True to merge adjacent objects.
        
    periodic : bool, default False
        Set to True if periodic array.
    
    edge : bool, default False
        False if x/y are cell centers (edges inferred by midpoints)
        True  if x/y are cell edges (no approximation)
    
    hadv_thtv_mix_threshold : float, default -1e-3
        Threshold on horizontal advection of theta_v_mix to detect gust fronts.
    
    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.
    
    Returns
    -------
    GUST : xr.DataArray, shape (t,x,y)
        Labeled gust labeled mask at each timetep.
    
    nGUST : xr.DataArray, shape(t)
        Number of gusts detected at each timetep.
    
    dGUST : xr.DataArray, shape(t)
        Spatial density of gusts at each timetep.

    sGUSTtot : xr.DataArray, shape(t)
        Total GUST area [m²]
    
    sGUSTavg : xr.DataArray, shape(t)
        Mean area / GUST [m²]
    
    sGUSTstd : xr.DataArray, shape(t)
        Std of area / GUST [m²]
    """
    try:
        x = hadv_thtv_mix[dim_x]
        y = hadv_thtv_mix[dim_y]
        time = hadv_thtv_mix[dim_time]

        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc="GUST")
            else:
                start_time = timeit.time()
                print("GUST...", end="\r")
        
        # Initializing DataArrays
        GUST = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=int),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "GUST",
            attrs = {
                "long_name": "Gusts labeled mask ",
                "units": "",
                "hadv_threshold": f"{hadv_thtv_mix_threshold} K/s)"
            }
        )
        nGUST = xr.DataArray(
            data = np.zeros(len(time), dtype=int),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "nGUST",
            attrs = {
                "long_name": "Gusts number ",
                "units":"",
                "hadv_threshold": f"{hadv_thtv_mix_threshold} K/s)"
            }
        )
        dGUST = xr.DataArray(
            data = np.zeros(len(time), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "dGUST",
            attrs = {
                "long_name": "Gusts spatial density ",
                "units": "/km2",
                "hadv_threshold": f"{hadv_thtv_mix_threshold} K/s)"
            }
        )
        sGUSTtot = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "sGUSTtot",
            attrs = {
                "long_name": "Total GUST area", 
                "units": "m2"
            }
        )
        sGUSTavg = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "sGUSTavg",
            attrs = {"long_name": "Mean area per GUST", 
                     "units": "m2"}
        )
        sGUSTstd = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "sGUSTstd",
            attrs = {"long_name": "Standard deviation of area per GUST", 
                     "units": "m2"}
        )
        
        for t in range(len(time)):
            (GUST[{dim_time: t}],
            nGUST[{dim_time: t}],
            dGUST[{dim_time: t}],
            sGUSTtot[{dim_time: t}],
            sGUSTavg[{dim_time: t}],
            sGUSTstd[{dim_time: t}]) = _GUST(
                dim_x = dim_x,
                dim_y = dim_y,
                hadv_thtv_mix = hadv_thtv_mix.isel({dim_time: t}),
                hadv_thtv_mix_threshold = hadv_thtv_mix_threshold,
                divUV_mix = divUV_mix.isel({dim_time: t}) if divUV_mix is not None else None,
                divUV_mix_threshold = divUV_mix_threshold if divUV_mix is not None else None,
                merge = merge,
                periodic = periodic,
                edge = edge,
                verbose = False,
                )
            if verbose and progress_bar:
                pbar.update(1)
        
        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print("GUST... Done "+
                    f"\t({end_time - start_time:.2f}s)")
        
        return GUST, nGUST, dGUST, sGUSTtot, sGUSTavg, sGUSTstd
    except Exception:
        print(f"_GUST_alltimes failed\n{traceback.format_exc()}")
        return


def _ENV(
        dim_x: str,
        dim_y: str,
        GUST: xr.DataArray,
        theta_v_mix: xr.DataArray, 
        gust_percentile: float = 0.25,
        verbose: bool = True
    ):
    """
    Detect environment through the mass-weighted average of virtual 
    potential temperature in the mixed layer within gust regions.
    
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    theta_v_mix : xr.DataArray, 2D
        Mass-weighted average virtual potential temperature in the mixed layer.
    
    GUST : xr.DataArray, 2D
        Gust region mask (labeled or not).
    
    gust_percentile : float, default = 0.25
        Gust theta_v_mix distribution percentile 
        under which we identify cold pools.
    
    verbose : bool, default True
        If True print details.

    Returns
    -------
    ENV : xr.DataArray, 2D
        Environment mask, identifying the region within the thresholds.
    """
    try:
        if verbose:
            start_time = timeit.time()
            print("ENV...", end="\r")

        if bool((GUST == 0).all()):
            print("GUST mask is empty, no object to compute (ENV), returns (0)")
            return 0
        
        GUST_mask = GUST > 0
        # theta_v_mix in gust regions
        theta_v_mix_gust = theta_v_mix.where(GUST_mask)
        # theta_v_mix maximum in gust region
        theta_v_mix_gust_max = theta_v_mix_gust.max(dim=[dim_y, dim_x], keep_attrs=True)
        # theta_v_mix reference in gust region
        theta_v_mix_gust_ref = theta_v_mix_gust.quantile(gust_percentile, dim=[dim_y, dim_x], keep_attrs=True)
        # Create binary mask for ENV
        ENV_mask = (theta_v_mix > theta_v_mix_gust_ref) & (theta_v_mix < theta_v_mix_gust_max)
        # DataArray to keep metadatas
        ENV = xr.DataArray(ENV_mask, dims=theta_v_mix.dims, coords=theta_v_mix.coords)
        ENV = xr.DataArray(
            data    = ENV,
            dims    = GUST.dims,
            coords  = GUST.coords,
            name    = "ENV",
            attrs   = {"long_name": "Environment mask",
                    "units":""}
            )
        
        if verbose:
            end_time = timeit.time()
            print("ENV... Done "+
                f"\t({end_time - start_time:.2f}s)")
            
        return ENV
    except Exception:
        print(f"_ENV failed\n{traceback.format_exc()}")
        return 0
    

def _ENV_alltimes(
        dim_x: str, 
        dim_y: str, 
        dim_time: str, 
        theta_v_mix: xr.DataArray, 
        GUST: xr.DataArray, 
        gust_percentile: float = 0.25, 
        verbose: bool = True, 
        progress_bar: bool = True
    ):
    """
    Detect environment through the mass-weighted average of virtual potential 
    temperature in the mixed layer within gust regions, for each timetep.
    
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    dim_time : str
        Name of the time dimension.
    
    theta_v_mix : xr.DataArray, shape (t,x,y)
        Virtual potential temperature mass-weighted
        average over hmix [K].
    
    GUST : xr.DataArray, shape (t,x,y)
        Gust region mask (labeled or not).
    
    gust_percentile : float, default = 0.25
        Gust theta_v_mix distribution percentile 
        under which we identify cold pools.
    
    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.
    
    Returns
    -------
    ENV : xr.DataArray, shape (t,x,y)
        Environment mask, identifying the region within the thresholds, at each timetep.
    """
    try:
        x = theta_v_mix[dim_x]
        y = theta_v_mix[dim_y]
        time = theta_v_mix[dim_time]

        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc="ENV")
            else:
                start_time = timeit.time()
                print("ENV...", end="\r")
        
        ENV = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=int),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "ENV",
            attrs = {"long_name": "Environment mask", "units":""}
            )
        
        for t in range(len(time)):
            ENV[{dim_time: t}] = _ENV(
                dim_x = dim_x,
                dim_y = dim_y,
                GUST = GUST.isel({dim_time: t}),
                theta_v_mix = theta_v_mix.isel({dim_time: t}),
                gust_percentile = gust_percentile,
                verbose = False
                )
            if verbose and progress_bar:
                pbar.update(1)
        
        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print("ENV... Done "+
                    f"\t({end_time - start_time:.2f}s)")
        
        return ENV
    except Exception:
        print(f"_ENV_alltimes failed\n{traceback.format_exc()}")
        return


def _COLD(
        dim_x: str,
        dim_y: str,
        method_advanced: bool = True,
        hmix: xr.DataArray | None = None,
        hmix_threshold: float | None = None,
        GUST: xr.DataArray | None = None,
        theta_v_mix: xr.DataArray | None = None,
        gust_percentile: float = 0.25,
        periodic: bool = False,
        edge: bool = False,
        verbose: bool = True,
    ):
    """
    Detect cold pools using the mass-weighted average of virtual potential 
    temperature in the mixed layer within gust regions.
    
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.
    
    method_advanced : bool, default True
        False to detect cold pools by a threshold on hmix
        (sensitive to cold pool size/domain size).
        True to detect cold pools by a more robust
        method based on gust fronts distribution of theta_v_mix.

    hmix : xr.DataArray, shape (y, x)
        Gust fronts mask.
        Mandatory if method_advanced is set to False.

    hmix_threshold : float
        Threshold on hmix to detect cold pools.
        Mandatory if method_advanced is set to False.

    GUST : xr.DataArray, shape (y, x)
        Gust fronts mask.
        Mandatory if method_advanced is set to True.
    
    theta_v_mix : xr.DataArray
        Virtual potential temperature mass-weighted
        average over hmix [K].
        Mandatory for advanced method.

    gust_percentile : float, default 0.25
        Threshold on gust front theta_v_mix
        distribution to detect cold pools.

    periodic : bool, default False
        Set to True if periodic array.
    
    edge : bool, default False
        False if x/y are cell centers (edges inferred by midpoints)
        True  if x/y are cell edges (no approximation)
    
    verbose : bool, default True
        If True print details.

    Returns
    -------
    COLD : xr.DataArray, shape(y, x)
        Labeled cold pools labeled mask.
    
    nCOLD : int
        Number of cold pools detected.
    
    dCOLD : int
        Number of cold pools per km2.
    
    sCOLDtot : float
        Total COLD area [m²]
    
    sCOLDavg : float
        Mean area / COLD [m²]
    
    sCOLDstd : float
        Std of area / COLD [m²]
    """
    try:
        if verbose:
            start_time = timeit.time()
            print("COLD...", end="\r")

        if method_advanced:
            if bool((GUST == 0).all()):
                print("GUST mask is empty, no object to compute (COLD), returns (0)")
                return 0, 0, 0, 0, 0, 0
            # =========================
            #          Objects
            # =========================
            x = theta_v_mix[dim_x].values
            y = theta_v_mix[dim_y].values

            GUST_mask = GUST > 0
            # theta_v_mix in gust regions
            theta_v_mix_gust = theta_v_mix.where(GUST_mask)
            # theta_v_mix minimum in gust region
            theta_v_mix_gust_min = theta_v_mix_gust.min(dim=[dim_y, dim_x], keep_attrs=True)
            # theta_v_mix reference in gust region
            theta_v_mix_gust_ref = theta_v_mix_gust.quantile(gust_percentile, dim=[dim_y, dim_x], keep_attrs=True)

            # Create binary mask for cold pools
            COLD_mask = ((theta_v_mix > theta_v_mix_gust_min) 
                         & (theta_v_mix < theta_v_mix_gust_ref))
        else:
            x = hmix[dim_x].values
            y = hmix[dim_y].values
            # Create binary mask for cold pools
            COLD_mask = hmix < hmix_threshold

        # Identify & count cold pools
        COLD_labeled, _ = label(COLD_mask.values)
        
        # Merge adjacent objects
        COLD = util._merge_labels(COLD_labeled)

        # Handle periodic boundaries if periodic domain
        if periodic:
            COLD = util._merge_labels_periodic(COLD)
        
        # xr.DataArray
        COLD = xr.DataArray(
            data    = COLD,
            dims    = GUST.dims,
            coords  = GUST.coords,
            name    = f"COLD",
            attrs   = {"long_name": "Cold pools masks",
                       "units":""}
            )

        # Exclude background label 0
        labels = np.unique(COLD)
        labels = labels[labels != 0]
        nCOLD = len(labels)
        
        # =========================
        #           Area
        # =========================
        dy = abs(y[-1] - y[0])
        dx = abs(x[-1] - x[0])
        domain_area = float((dx * dy).item())
        
        dCOLD = nCOLD / domain_area
        cell_area = compute_cell_area(x=x, y=y, edge=edge)
        sCOLD = np.array([cell_area[COLD == lbl].sum() for lbl in labels])

        sCOLDtot = float(sCOLD.sum()) if nCOLD > 0 else 0.0
        sCOLDavg = float(sCOLD.mean()) if nCOLD > 0 else 0.0
        sCOLDstd = float(sCOLD.std()) if nCOLD > 0 else 0.0
        
        # =========================
        #           Attrs
        # =========================
        nCOLD = xr.DataArray(
            data = nCOLD, 
            name = f"nCOLD",
            attrs = {"long_name": "Cold pools number",
                    "units":""}
        )
        dCOLD = xr.DataArray(
            data = dCOLD,
            name = f"dCOLD",
            attrs = {"long_name": "Cold pools spatial density",
                    "units":"/m2"}
        )
        sCOLDtot = xr.DataArray(
            data = sCOLDtot,
            name = f"sCOLDtot",
            attrs = {"long_name": "Total COLD area",
                    "units":"m2"}
        )
        sCOLDavg = xr.DataArray(
            data = sCOLDavg,
            name = f"sCOLDavg",
            attrs = {"long_name": "Mean area per COLD",
                    "units":"m2"}
        )
        sCOLDstd = xr.DataArray(
            data = sCOLDstd,
            name = f"sCOLDstd",
            attrs = {"long_name": "Standard deviation of area per COLD",
                    "units":"m2"}
        )

        if verbose:
            end_time = timeit.time()
            print("COLD... Done "+
                f"\t({end_time - start_time:.2f}s)")
            
        return COLD, nCOLD, dCOLD, sCOLDtot, sCOLDavg, sCOLDstd
    except Exception:
        print(f"_COLD failed\n{traceback.format_exc()}")
        return 0, 0, 0, 0, 0, 0
    

def _COLD_alltimes(
        dim_x: str, 
        dim_y:str,
        dim_time: str,
        method_advanced: bool,
        hmix: xr.DataArray,
        hmix_threshold: float,
        GUST: xr.DataArray,
        theta_v_mix: xr.DataArray,
        gust_percentile = 0.25, 
        periodic: bool = False,
        edge: bool = False,
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Detect cold pools using the mass-weighted average of virtual potential 
    temperature in the mixed layer within gust regions, for each timetep.
    
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    dim_time : str
        Name of the time dimension.
    
     method_advanced : bool
        False to detect cold pools by a threshold on hmix
        (sensitive to cold pool size/domain size).
        True to detect cold pools by a more robust
        method based on gust fronts distribution of theta_v_mix.

    hmix : xr.DataArray, shape (t,y,x)
        Gust fronts mask.
        Mandatory if method_advanced is set to False.

    hmix_threshold : float
        Threshold on hmix to detect cold pools.
        Mandatory if method_advanced is set to False.

    GUST : xr.DataArray, shape (t,y,x)
        Gust fronts mask.
        Mandatory if method_advanced is set to True.
    
    theta_v_mix : xr.DataArray, shape (t,y,x)
        Virtual potential temperature mass-weighted
        average over hmix [K].
        Mandatory for advanced method.
    
    periodic : bool, default False
        Set to True if periodic array.
    
    edge : bool, default False
        False if x/y are cell centers (edges inferred by midpoints)
        True  if x/y are cell edges (no approximation)

    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.
    
    Returns
    -------
    COLD : xr.DataArray, shape (t,x,y)
        Labeled cold pool labeled mask at each timetep.
    
    nCOLD : xr.DataArray, shape(t)
        Number of cold pools detected at each timetep.
    
    dCOLD : xr.DataArray, shape(t)
        Spatial density of cold pools at each timetep, in units of /km².

    sCOLDtot : xr.DataArray, shape(t)
        Total COLD area [m²]
    
    sCOLDavg : xr.DataArray, shape(t)
        Mean area / COLD [m²]
    
    sCOLDstd : xr.DataArray, shape(t)
        Std of area / COLD [m²]
    """
    try:
        x = theta_v_mix[dim_x]
        y = theta_v_mix[dim_y]
        time = theta_v_mix[dim_time]
        
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc="COLD")
            else:
                start_time = timeit.time()
                print("COLD...", end="\r")
                
        # Initializing DataArrays
        COLD = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=int),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "COLD",
            attrs = {"long_name": "Cold pools labeled mask","units":""}
            )
        nCOLD = xr.DataArray(
            data = np.zeros(len(time), dtype=int),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "nCOLD",
            attrs = {"long_name": "Cold pools number","units":""}
        )
        dCOLD = xr.DataArray(
            data = np.zeros(len(time), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "dCOLD",
            attrs = {"long_name": "Cold pools spatial density",
                    "units":"m2"}
        )
        sCOLDtot = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "sCOLDtot",
            attrs = {"long_name": "Total COLD area", 
                     "units": "m2"}
        )
        sCOLDavg = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "sCOLDavg",
            attrs = {"long_name": "Mean area per COLD", 
                     "units": "m2"}
        )
        sCOLDstd = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "sCOLDstd",
            attrs = {"long_name": "Standard deviation of area per COLD", 
                     "units": "m2"}
        )
        for t in range(len(time)):
            # Get Density current mask & number on current timetep
            (COLD[{dim_time: t}], 
            nCOLD[{dim_time: t}],
            dCOLD[{dim_time: t}],
            sCOLDtot[{dim_time: t}],
            sCOLDavg[{dim_time: t}],
            sCOLDstd[{dim_time: t}]) = _COLD(
                dim_x = dim_x,
                dim_y = dim_y,
                method_advanced = method_advanced,
                hmix = hmix.isel({dim_time: t}),
                hmix_threshold = hmix_threshold,
                GUST = GUST.isel({dim_time: t}),
                theta_v_mix = theta_v_mix.isel({dim_time: t}),
                gust_percentile = gust_percentile,
                periodic = periodic,
                edge = edge,
                verbose = False,
                )
            if verbose and progress_bar:
                pbar.update(1)
    
        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print("COLD... Done "+
                    f"\t({end_time - start_time:.2f}s)")
        
        return COLD, nCOLD, dCOLD, sCOLDtot, sCOLDavg, sCOLDstd
    except Exception:
        print(f"_COLD_alltimes failed\n{traceback.format_exc()}")
        return 0, 0, 0, 0, 0, 0


def _hcp_interpolate(
        dim_z: str,
        zmax: xr.DataArray,
        theta_v: xr.DataArray,
        threshold_theta_v: float,
        COLD: xr.DataArray,
        hmix: xr.DataArray,
        test: bool = False
    ):
    """
    Interpolate hcp: the altitude where virtual potential temperature 
    (theta_v) is greater than or equal to the mean of theta_v_mix_env.
    Physical condition: hcp must be higher than hmix. If the first value of 
    theta_v is above the threshold, only values of theta_v above hmix are considered.
    
    Note: If no value meets the mask condition at a given point (y, x), then hcp is set to zmax.
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.
    
    zmax : float
        Default value if hcp not found [m].
    
    theta_v : xr.DataArray, shape(z, y, x)
        Virtual potential temperature.
    
    threshold_theta_v : float
        Virtual potential temperature threshold, typically the mean of theta_v_mix_env.
    
    COLD : xr.DataArray, shape(y, x)
        COLD mask, used to ensure hcp is above hmix outside COLD region.
    
    hmix : xr.DataArray, shape(y, x)
        Mixed layer height, used to ensure hcp is above hmix.
    
    test : bool, optional
        If True, returns testing variables. Default is False.
    
    Returns
    -------
    hcp : xr.DataArray, shape(y, x)
        Interpolated height of the environment average mixed layer [m].
    """
    try:
        if COLD.dtype != bool:
            COLD = COLD > 0
        
        z = theta_v[dim_z]
        
        # Mask (z,y,x): True where theta_v >= threshold and above hmix
        mask = theta_v >= threshold_theta_v
        
        # Identify (y,x) points where at least one theta_v(z) satisfies the condition
        valid_points = mask.any(dim = dim_z)
        
        # Get the first "z" index where condition is met
        z_index = mask.argmax(dim = dim_z)
        
        # Ensure z_index is never 0 to avoid indexing errors
        z_index = z_index.clip(min=1)
        
        # Get the values at the found index and the previous one (for interpolation)
        z_upper = z.isel({dim_z: z_index})          # (y,x)
        z_lower = z.isel({dim_z: z_index - 1})      # (y,x)
        theta_upper = theta_v.isel({dim_z: z_index})       # (y,x)
        theta_lower = theta_v.isel({dim_z: z_index - 1})   # (y,x)
        
        # Linear interpolation
        dz = z_upper - z_lower
        dtheta = theta_upper - theta_lower
        hcp_interp = z_lower + (threshold_theta_v - theta_lower) * (dz / dtheta)
        
        # Handle division by zero (dtheta = 0), fallback to z_upper
        hcp_interp = xr.where(dtheta != 0, hcp_interp, z_upper)
        
        # Assign interpolated values where valid_points is True, otherwise set to zmax
        hcp = xr.where(valid_points, hcp_interp, zmax)
        
        # outside COLD region : Assign first z value above hmix
        z_above_hmix_index = (z > hmix).argmax(dim = dim_z)
        z_above_hmix = z.isel({dim_z: z_above_hmix_index}) # First z value above hmix
        hcp = xr.where(~COLD, z_above_hmix, hcp)    # Replace hcp by z_above_hmix outside COLD region
        
        if test:
            return z_above_hmix, z_upper, z_lower, threshold_theta_v, theta_v, hcp.round(3)
        else:
            return hcp.round(3)
    except Exception:
        print(f"_hcp_interpolate failed\n{traceback.format_exc()}")
        return


def _hcp(
        dim_x: str, 
        dim_y: str, 
        dim_z: str,
        hmix: xr.DataArray, 
        theta_v: xr.DataArray, 
        theta_v_mix: xr.DataArray, 
        ENV: xr.DataArray, 
        COLD: xr.DataArray,
        zmax: float = 0,
        interpolate: bool = True,
        verbose: bool = True
    ):
    """
    Returns the lowest altitude "z" above "Zmin" where the
    virtual potential temperature "theta_v" is equal to the
    virtual potential temperature mass-weighted average in the
    environment mixed layer "theta_v_env_mix".
    
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    dim_z : str
        Name of the z dimension.
    
    theta_v : xr.DataArray, shape(t, z, y, x)
        Virtual potential temperature [K].
    
    theta_v_mix : xr.DataArray, shape (t,x,y)
        Virtual potential temperature mass-weighted
        average over hmix [K].
    
    ENV : xr.DataArray, shape (t,x,y)
        Environment mask.

    COLD : xr.DataArray, shape (t,x,y)
        Cold pools mask.

    zmax : float
        Default value if hcp not found [m].
        
    interpolate : bool, optional
        If True, interpolates hcp before computing. Default is True.
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    hcp : xr.DataArray, shape (t,x,y)
        Density current upper limit, corresponding to the height above ground where
        theta_v equals theta_v_mix averaged in the ENV region at each timetep.
    """
    try:
        z = theta_v[dim_z]
        
        if verbose:
            start_time = timeit.time()
            print(f"hcp (interpolate {interpolate})...", end="\r")


        # Get theta_v_mix (y,x) in the ENV region
        # Assumed to just be ~COLD in case COLD was not
        # Computed by advanced method but only by hmix
        COLD_mask = COLD > 0
        ENV_mask = ~COLD_mask
        theta_v_mix_env = theta_v_mix.where(ENV_mask)
        
        # Mean theta_v_mix in the ENV region
        theta_v_mix_env_mean = theta_v_mix_env.mean(dim=[dim_y, dim_x])
        
        if interpolate:
            hcp = _hcp_interpolate(
                dim_z = dim_z,
                zmax = zmax,
                theta_v = theta_v,
                threshold_theta_v = theta_v_mix_env_mean,
                COLD = COLD_mask,
                hmix = hmix,
                test = False
                )
        else:
            # Boolean array where condition is met
            mask = theta_v >= theta_v_mix_env_mean
            
            # First altitude z that satisfies the condition for each (t,y,x) point
            hcp = z.where(mask).min(dim=dim_z)
            hcp = hcp.fillna(zmax)    # If no altitude found then set to zmax
            
            # in ENV region : Assign first z value above hmix
            z_above_hmix_index = (z > hmix).argmax(dim=dim_z)
            z_above_hmix = z.isel({dim_z: z_above_hmix_index}) # First z value above hmix
            hcp = xr.where(ENV_mask, z_above_hmix, hcp)
        
        hcp.attrs = {
            "long_name": f"DENS upper limit", 
            "units" : "m",
            "interpolated": interpolate
            }
        hcp = hcp.rename("hcp")

        if verbose:
            end_time = timeit.time()
            print(f"hcp (interpolate {interpolate})... Done "+
                f"\t({end_time - start_time:.2f}s)")
        
        return hcp.round(2)
    except Exception:
        print(f"_hcp failed\n{traceback.format_exc()}")
        return None


def _hcp_alltimes(
        dim_x: str, 
        dim_y: str, 
        dim_z: str,
        dim_time: str, 
        hmix: xr.DataArray, 
        theta_v: xr.DataArray, 
        theta_v_mix: xr.DataArray, 
        ENV: xr.DataArray, 
        COLD: xr.DataArray,
        zmax: float = 0,
        interpolate: bool = True,
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Returns the lowest altitude "z" above "Zmin" where the
    virtual potential temperature "theta_v" is equal to the
    virtual potential temperature mass-weighted average in the
    environment mixed layer "theta_v_env_mix", for each timetep.
    
    Based on Rochetin et al. (2021)
    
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
    
    theta_v : xr.DataArray, shape(t, z, y, x)
        Virtual potential temperature [K].
    
    theta_v_mix : xr.DataArray, shape (t,x,y)
        Virtual potential temperature mass-weighted
        average over hmix [K].
    
    ENV : xr.DataArray, shape (t,x,y)
        Environment mask.

    COLD : xr.DataArray, shape (t,x,y)
        Cold pools mask.

    zmax : float
        Default value if hcp not found [m].
        
    interpolate : bool, optional
        If True, interpolates hcp before computing. Default is True.
    
    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.
    
    Returns
    -------
    hcp : xr.DataArray, shape (t,x,y)
        Density current upper limit, corresponding to the height above ground where
        theta_v equals theta_v_mix averaged in the ENV region at each timetep.
    """
    try:
        x = theta_v[dim_x]
        y = theta_v[dim_y]
        z = theta_v[dim_z]
        time = theta_v[dim_time]
        
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc="hcp")
            else:
                start_time = timeit.time()
                print("hcp...", end="\r")

        hcp = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=float),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "hcp",
            attrs = {"long_name": f"DENS upper limit (interpolate {interpolate})", 
                     "units":"m"})
        
        for t in range(len(time)):
            hcp[{dim_time: t}] = _hcp(
                dim_x = dim_x,
                dim_y = dim_y,
                dim_z = dim_z,
                hmix = hmix.isel({dim_time: t}),
                theta_v = theta_v.isel({dim_time: t}),
                theta_v_mix = theta_v_mix.isel({dim_time: t}),
                ENV = ENV.isel({dim_time: t}),
                COLD = COLD.isel({dim_time: t}),
                zmax = zmax,
                interpolate = interpolate,
                verbose = False
                )
            if verbose and progress_bar:
                pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print("hcp... Done "+
                    f"\t({end_time - start_time:.2f}s)")
        
        return hcp
    except Exception:
        print(f"_hcp_alltimes failed\n{traceback.format_exc()}")
        return


def _DENS(
        dim_x: str,
        dim_y: str,
        GUST: xr.DataArray,
        COLD: xr.DataArray,
        hmix: xr.DataArray,
        hcp: xr.DataArray,
        filter_hcp: bool = False,
        periodic: bool = False,
        edge: bool = False,
        verbose: bool = True
    ):
    """
    Detect density currents in a (periodic or not) (x, y) domain and return labeled labeled mask and count.
    The function identifies density currents (DC) based on overlapping gust and cold pool labeled mask. 
    
    Optionally, it filters out density currents using hcp and hmix, retaining only those where 
    the average of dstrat > average of dmix.
    
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    GUST : xr.DataArray, shape(y, x)
        Labeled gust front labeled mask.
    
    COLD : xr.DataArray, shape(y, x)
        Labeled cold pool labeled mask.
    
    filter_hcp : bool, default False
        If True, filters out density currents where dstrat(mean) < dmix(mean).
    
    hmix : xr.DataArray, shape(y, x)
        Mixed layer height [m].
        Mandatory if filter is set to True.
    
    hcp : xr.DataArray, shape(y, x)
        Altitude [m] where the virtual potential temperature "theta_v" in the cold pool 
        is equal to the virtual potential temperature mass-weighted average 
        in the environment mixed layer "theta_v_env_mix"
        Mandatory if filter is set to True.
    
    periodic : bool, default False
        Set to True if periodic domain.

    edge : bool, default False
        False if x/y are cell centers (edges inferred by midpoints)
        True  if x/y are cell edges (no approximation)
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    DENS : xr.DataArray, shape(y, x)
        Labeled density current labeled mask.
    
    nDENS : int
        Number of detected density currents.
    
    dDENS : int
        Number of detected density currents per km2.

    sDENStot : float
        Total DENS area [m²]
    
    sDENSavg : float
        Mean area / DENS [m²]
    
    sDENSstd : float
        Std of area / DENS [m²]
    """
    try:
        if verbose:
            start_time = timeit.time()
            print("DENS...", end="\r")

        if bool((COLD == 0).all()):
            print("COLD mask is empty, no object to compute (DENS), returns (0)")
            return 0, 0, 0, 0, 0, 0
        if bool((GUST == 0).all()):
            print("GUST mask is empty, no object to compute (DENS), returns (0)")
            return 0, 0, 0, 0, 0, 0
        
        x = hmix[dim_x].values
        y = hmix[dim_y].values

        if filter_hcp:
            if hcp is None:
                raise ValueError("hcp is None")
            if hmix is None:
                raise ValueError("hmix is None")
        
        # =========================
        #          Objects
        # =========================
        # Keep cold pools containing a gust front only
        DENS = util._keep_touching_labels(COLD, GUST)
        DENS = xr.DataArray(
            data    = DENS,
            dims    = GUST.dims,
            coords  = GUST.coords,
            name    = "DENS",
            attrs   = {"long_name": "Density currents labeled mask",
                       "units":""}
            )

        # # Handle periodic boundaries if periodic domain
        # if periodic:
        #     DENS = util._merge_labels_periodic(DENS)
        
        # # Merge adjacent objects
        # DENS_labeled_merged = util._merge_labels(DENS)

        if filter_hcp:
            dmix = hmix
            dstrat = hcp - hmix
            # Identify unique objects in DENS
            labels = np.unique(DENS)
            labels = labels[labels > 0]     # Exclude background (0)
            
            for label in labels:
                mask = DENS == label  # Current object mask
                
                # Mean values of dstrat and dmix inside current object
                mean_dstrat = dstrat.where(mask).mean().item()
                mean_dmix = dmix.where(mask).mean().item()
                
                # Drop object if mean_dstrat <= mean_dmix
                if mean_dstrat <= mean_dmix or mean_dstrat < 0:
                    DENS = DENS.where(DENS != label, 0)
        
        # Exclude background label 0
        labels = np.unique(DENS)
        labels = labels[labels != 0]
        nDENS = len(labels)
        
        # =========================
        #           Area
        # =========================
        dy = abs(y[-1] - y[0])
        dx = abs(x[-1] - x[0])
        domain_area = float((dx * dy).item())
        
        dDENS = nDENS / domain_area
        cell_area = compute_cell_area(x=x, y=y, edge=edge)
        sDENS = np.array([cell_area[DENS == lbl].sum() for lbl in labels])

        sDENStot = float(sDENS.sum()) if nDENS > 0 else 0.0
        sDENSavg = float(sDENS.mean()) if nDENS > 0 else 0.0
        sDENSstd = float(sDENS.std()) if nDENS > 0 else 0.0

        # =========================
        #           Attrs
        # =========================
        nDENS = xr.DataArray(
            data = nDENS,
            name = "nDENS",
            attrs = {"long_name": "Density currents number",
                    "units":""}
        )
        dDENS = xr.DataArray(
            data = dDENS,
            name = "dDENS",
            attrs = {"long_name": "Density currents spatial density",
                    "units":"/m2"}
        )
        sDENStot = xr.DataArray(
            data = sDENStot,
            name = "sDENStot",
            attrs = {"long_name": "Total DENS area",
                    "units":"m2"}
        )
        sDENSavg = xr.DataArray(
            data = sDENSavg,
            name = "sDENSavg",
            attrs = {"long_name": "Mean area per DENS",
                    "units":"m2"}
        )
        sDENSstd = xr.DataArray(
            data = sDENSstd,
            name = "sDENSstd",
            attrs = {"long_name": "Standard deviation of area per DENS",
                    "units":"m2"}
        )
        if verbose:
            end_time = timeit.time()
            print("DENS... Done "+
                f"\t({end_time - start_time:.2f}s)")
        
        return DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd
    except Exception:
        print(f"_DENS failed\n{traceback.format_exc()}")
        return 0, 0, 0, 0, 0, 0


def _DENS_alltimes(
        dim_x: str, 
        dim_y: str, 
        dim_time: str,
        theta_v_mix: xr.DataArray,
        GUST: xr.DataArray,
        COLD: xr.DataArray, 
        hmix: xr.DataArray,
        hcp: xr.DataArray,
        filter_hcp: bool = False,
        periodic: bool = False,
        edge: bool = False,
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Detect density currents using the {self.gustpercentile} percentile PDF 
    of theta_v_mix inside gusts and only keeping cold pools containing a gust. 
    
    Optionally, filters out density currents using hcp, retaining only those 
    where the average dstrat > average dmix.
    
    Based on Rochetin et al. (2021)
    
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
    
    theta_v_mix : xr.DataArray, shape (t,x,y)
        Virtual potential temperature mass-weighted
        average over hmix [K].
    
    GUST : xr.DataArray, shape (t,x,y)
        Gust fronts mask.
    
    COLD : xr.DataArray, shape (t,x,y)
        Cold pools mask.
    
    hmix : xr.DataArray, shape (t,x,y)
        Mixed Layer height [m].
        Mandatory if filter_hcp is set to True.
    
    hcp : xr.DataArray, shape (t,x,y)
        Altitude [m] where the virtual potential temperature "theta_v" in the cold pool 
        is equal to the virtual potential temperature mass-weighted average 
        in the environment mixed layer "theta_v_env_mix".
        Mandatory if filter_hcp is set to True.

    filter_hcp : bool, default False
        If True, filter out object where mean(hcp) < mean(hmix).
    
    periodic : bool, default False
        Set to True if periodic domain.

    edge : bool, default False
        False if x/y are cell centers (edges inferred by midpoints)
        True  if x/y are cell edges (no approximation)

    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.
    
    test : bool, default False
        If True, returns additional variables for testing/debugging.
    
    Returns
    -------
    dstrat : xr.DataArray, shape (t,x,y)
        Stratified layer depth [m].
    
    DENS : xr.DataArray, shape (t,x,y)
        Labeled density current labeled mask at each timetep.
    
    nDENS : xr.DataArray, shape(t)
        Number of density currents detected at each timetep.
    
    dDENS : xr.DataArray, shape(t)
        Spatial density of density currents at each timetep.
    """
    try:
        x = theta_v_mix[dim_x]
        y = theta_v_mix[dim_y]
        time = theta_v_mix[dim_time]
        
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc="DENS")
            else:
                start_time = timeit.time()
                print("DENS...", end="\r")

        DENS = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=int),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "DENS",
            attrs = {"long_name": "Density currents labeled mask",
                    "units":""}
        )
        nDENS = xr.DataArray(
            data = np.zeros(len(time), dtype=int),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "nDENS",
            attrs = {"long_name": "Density currents number",
                    "units":""}
        )
        dDENS = xr.DataArray(
            data = np.zeros(len(time), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "dDENS",
            attrs = {"long_name": f"Density currents spatial density", 
                    "units":"/m2"}
        )
        sDENStot = xr.DataArray(
            data = np.zeros(len(time), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "sDENStot",
            attrs = {"long_name": f"Total DENS area",
                    "units":"m2"}
        )
        sDENSavg = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "sDENSavg",
            attrs = {"long_name": "Mean area per DENS", 
                     "units": "m2"}
        )
        sDENSstd = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "sDENSstd",
            attrs = {"long_name": "Standard deviation of area per DENS", 
                     "units": "m2"}
        )
        dstrat = (hcp - hmix)
        dstrat.attrs = {"long_name": "Stratified layer depth", "units" : "m"}
        dstrat = dstrat.rename("dstrat")

        for t in range(len(time)):
            (DENS[{dim_time: t}],
             nDENS[{dim_time: t}],
             dDENS[{dim_time: t}],
             sDENStot[{dim_time: t}],
             sDENSavg[{dim_time: t}],
             sDENSstd[{dim_time: t}]) = _DENS(
                 dim_x = dim_x,
                 dim_y = dim_y,
                 GUST = GUST.isel({dim_time: t}),
                 COLD = COLD.isel({dim_time: t}),
                 hmix = hmix.isel({dim_time: t}),
                 hcp = hcp.isel({dim_time: t}),
                 filter_hcp = filter_hcp,
                 periodic = periodic,
                 edge = edge,
                 verbose = False,
                 )
            if verbose and progress_bar:
                pbar.update(1)
        
        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print("DENS... Done "+
                    f"\t({end_time - start_time:.2f}s)")
        
        return dstrat, DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd
    except Exception:
        print(f"_DENS_alltimes failed\n{traceback.format_exc()}")
        return 0, 0, 0, 0, 0, 0, 0


def _OUT(
        dim_x: str,
        dim_y: str,
        GUST: xr.DataArray,
        theta_v_mix: xr.DataArray,
        verbose: bool = True
    ):
    """
    Detect the OUT domain using the virtual potential temperature 
    mass-weighted average in the mixed layer within the gust domain.
    
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    theta_v_mix : xr.DataArray, 2D
        Mass-weighted average virtual potential temperature in the mixed layer.
    
    GUST : xr.DataArray, 2D
        Gust region mask (labeled or not).
    
    verbose : bool, default True
        If True print details.

    Returns
    -------
    OUT : xr.DataArray, shape(y, x)
        OUT domain mask.
    """
    try:
        if verbose:
            start_time = timeit.time()
            print("OUT...", end="\r")
        
        if bool((GUST == 0).all()):
            print("GUST mask is empty, no object to compute (OUT), returns (0)")
            return 0
        
        GUST_mask = GUST > 0
        # theta_v_mix in gust regions
        theta_v_mix_gust = theta_v_mix.where(GUST_mask)
        # theta_v_mix minimum in gust region
        theta_v_mix_gust_min = theta_v_mix_gust.min(dim=[dim_y, dim_x], keep_attrs=True)
        # theta_v_mix maximum in gust region
        theta_v_mix_gust_max = theta_v_mix_gust.max(dim=[dim_y, dim_x], keep_attrs=True)
        # Create binary mask for OUT
        OUT_mask = (theta_v_mix > theta_v_mix_gust_max) | (theta_v_mix < theta_v_mix_gust_min)
        # DataArray to keep metadatas
        OUT = xr.DataArray(OUT_mask, dims=theta_v_mix.dims, coords=theta_v_mix.coords)
        OUT = xr.DataArray(
            data    = OUT,
            dims    = GUST.dims,
            coords  = GUST.coords,
            name    = "OUT",
            attrs   = {"long_name": "OUT mask",
                    "units":""}
            )
        
        if verbose:
            end_time = timeit.time()
            print("OUT... Done "+
                f"\t({end_time - start_time:.2f}s)")
            
        return OUT
    except Exception:
        print(f"_OUT failed\n{traceback.format_exc()}")
        return 0


def _OUT_alltimes(
        dim_x: str, 
        dim_y: str, 
        dim_time: str, 
        theta_v_mix: xr.DataArray, 
        GUST: xr.DataArray, 
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Detect the OUT domain using the virtual potential temperature 
    mass-weighted average in the mixed layer within the gust regions.
    
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    dim_time : str
        Name of the time dimension.
    
    theta_v_mix : xr.DataArray, shape (t,x,y)
        Virtual potential temperature mass-weighted
        average over hmix [K].
    
    GUST : xr.DataArray, shape (t,x,y)
        Gust fronts mask.
    
    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.
    
    Returns
    -------
    OUT : xr.DataArray, shape (t,x,y)
        OUT domain mask at each timetep.
    """
    try:
        x = theta_v_mix[dim_x]
        y = theta_v_mix[dim_y]
        time = theta_v_mix[dim_time]
        
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc="OUT")
            else:
                start_time = timeit.time()
                print("OUT...", end="\r")

        OUT = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=bool),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "OUT",
            attrs = {"long_name": "mask region out of algorithm", "units":""}
            )
        
        for t in range(len(time)):
            OUT[{dim_time: t}] = _OUT(
                dim_x = dim_x,
                dim_y = dim_y,
                GUST = GUST.isel({dim_time: t}),
                theta_v_mix = theta_v_mix.isel({dim_time: t}),
                verbose = False
                )
            if verbose and progress_bar:
                pbar.update(1)
        
        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print("OUT... Done "+
                    f"\t({end_time - start_time:.2f}s)")
    
        return OUT
    except Exception:
        print(f"_OUT_alltimes failed\n{traceback.format_exc()}")
        return

##############################################################################
#                               OTHER FIELDS
##############################################################################
def _UV_at_hcp(
        dim_z: str,
        hcp: xr.DataArray,
        U: xr.DataArray, 
        V: xr.DataArray, 
        interpolate: bool = True, 
        verbose: bool = True
    ):
    """
    Return the horizontal wind components (U, V) at the  cold pool height.
    
    Parameters
    ----------
    dim_z : str
        Name of the z dimension.

    hcp : xr.DataArray, shape (y, x)
        Cold pool height [m].

    U : xr.DataArray, shape (z, y, x)
        X wind component [m/s].
    
    V : xr.DataArray, shape (z, y, x)
        V wind component [m/s].
    
    interpolate : bool, optional
        If True, interpolates U and V fields at the hcp altitude. Default is True.
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    U_at_hcp : xr.DataArray, shape (y, x)
        X-wind component at cold pool height.
    
    V_at_hcp : xr.DataArray, shape (y, x)
        Y-wind component at cold pool height.
    """
    try:
        if verbose:
                start_time = timeit.time()
                print(f"U_at_hcp, V_at_hcp (interpolate {interpolate})...", end="\r")

        z = U[dim_z]
        
        if interpolate:
            U_at_hcp = _interp_z2D(dim_z = dim_z, 
                                    variable = U, 
                                    z_interp = hcp)
            V_at_hcp = _interp_z2D(dim_z = dim_z,
                                    variable = V, 
                                    z_interp = hcp)
        else:
            # Find indices of z corresponding to hcp values (t,z,y,x)
            z_index = (z >= hcp).argmax(dim = dim_z)
            
            # Select corresponding U and V
            U_at_hcp = U.isel({dim_z: z_index})
            V_at_hcp = V.isel({dim_z: z_index})
            
        if verbose:
            end_time = timeit.time()
            print(f"U_at_hcp, V_at_hcp (interpolate {interpolate})... Done "+
                f"\t({end_time - start_time:.2f}s)")
        
        U_at_hcp.attrs = {"long_name" : f"x wind component at cold pool height (interpolate {interpolate})", "units" : "m/s"}
        V_at_hcp.attrs = {"long_name" : f"y wind component at cold pool height (interpolate {interpolate})", "units" : "m/s"}
        U_at_hcp = U_at_hcp.rename("U_at_hcp")
        V_at_hcp = V_at_hcp.rename("V_at_hcp")
            
        return U_at_hcp.round(3), V_at_hcp.round(3)
    except Exception:
        print(f"_UV_at_hcp failed\n{traceback.format_exc()}")
        return
    

def _UV_at_hcp_alltimes(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        U: xr.DataArray, 
        V: xr.DataArray, 
        hcp: xr.DataArray,
        interpolate: bool = True, 
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Return the horizontal wind components (U, V) at the mixed-layer height (hcp).
    Optionally interpolates the wind fields to the hcp altitude and can force recomputation
    of intermediate variables if needed.
    For all timestep.
    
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

    hcp : xr.DataArray, shape (t,x,y)
        Cold pool height [m].

    U : xr.DataArray, shape(t, z, y, x)
        X wind component [m/s].
    
    V : xr.DataArray, shape(t, z, y, x)
        V wind component [m/s].
    
    interpolate : bool, optional
        If True, interpolates U and V fields at the hcp altitude. Default is True.
    
    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.
    
    Returns
    -------
    U_at_hcp : xr.DataArray, shape (t,x,y)
        X-wind component at hcp.
    
    V_at_hcp : xr.DataArray, shape (t,x,y)
        Y-wind component at hcp.
    """
    try:
        x = U[dim_x]
        y = U[dim_y]
        time = U[dim_time]

        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, desc=f"U_at_hcp, V_at_hcp (interpolate {interpolate})")
            else:
                start_time = timeit.time()
                print(f"U_at_hcp, V_at_hcp (interpolate {interpolate})...", end="\r")
        
        U_at_hcp = xr.DataArray(data = np.zeros((len(time), len(y), len(x)), dtype=float),
                                dims = (dim_time, dim_y, dim_x),
                                coords = {dim_time: time, dim_y: y, dim_x: x},
                                name = "U_at_hcp",
                                attrs = {"long_name" : "x wind component at cold pool height", 
                                         "units" : "m/s"}
        )
        V_at_hcp = xr.DataArray(data = np.zeros((len(time), len(y), len(x)), dtype=float),
                                dims = (dim_time, dim_y, dim_x),
                                coords = {dim_time: time, dim_y: y, dim_x: x},
                                name = "V_at_hcp",
                                attrs = {"long_name" : "y wind component at cold pool height", 
                                         "units" : "m/s"}
        )
        
        for t in range(len(time)):
            (U_at_hcp[{dim_time: t}],
             V_at_hcp[{dim_time: t}]) = _UV_at_hcp(
                 dim_z=dim_z, 
                 hcp=hcp.isel({dim_time: t}), 
                 U=U.isel({dim_time: t}),
                 V=V.isel({dim_time: t}),
                 interpolate=interpolate,
                 verbose=False,
                 )
            
            if verbose and progress_bar:
                pbar.update(1)
        
        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"U_at_hcp, V_at_hcp (interpolate {interpolate})... Done "+
                    f"\t({end_time - start_time:.2f}s)")
            
        return U_at_hcp, V_at_hcp
    except Exception:
        print(f"_UV_at_hcp_alltimes failed\n{traceback.format_exc()}")
        return


def _UVscl(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        U: xr.DataArray,
        V: xr.DataArray,
        hcp: xr.DataArray,
        DENS: xr.DataArray,
        verbose: bool = True
    ):
    """
    Computes the vertically averaged horizontal wind
    up to the cold pool height average.
    
    Parameters
    ----------
    dim_x : str
        Name of the X dimension.

    dim_y : str
        Name of the Y dimension.

    dim_z : str
        Name of the Z dimension.

    U : xr.DataArray (z, y, x)
        X-wind component.
    
    V : xr.DataArray (z, y, x)
        Y-wind component.

    hcp : xr.DataArray (y, x)
        Density currents height.

    DENS : xr.DataArray (y, x)
        Density currents mask.

    verbose : bool, default True
        If True print details.

    Returns
    -------
    Uscl : xr.DataArray, shape(x,y)
        X wind averaged on the average DENS height.

    Vscl : xr.DataArray, shape(x,y)
        Y wind averaged on the average DENS height.
    """
    try:
        if verbose:
            start_time = timeit.time()
            print("Uscl...", end="\r")
        
        if bool((DENS == 0).all()):
            print("DENS mask is empty, no object to compute (Uscl,Vscl), returns (None,None)")
            return None, None

        z = U[dim_z]
        dz = util._dz(z)
        
        # Average density current top height.
        hcp_avg = hcp.where(DENS).mean(dim=[dim_x, dim_y])
        
        # Closest z index to hcp_avg
        zmax_i = (z.where(z <= hcp_avg).argmax(dim=dim_z)).item()
        
        # U, V, dz between z0 and closest z <= hcp_avg
        U_sliced = U.isel({dim_z: slice(None, zmax_i+1)})
        V_sliced = V.isel({dim_z: slice(None, zmax_i+1)})
        dz_sliced = dz.isel({dim_z: slice(None, zmax_i+1)})

        z0 = 0
        zN = z.isel({dim_z: zmax_i})
        
        Uscl = ((U_sliced * dz_sliced).sum(dim=dim_z) / (zN - z0))
        Vscl = ((V_sliced * dz_sliced).sum(dim=dim_z) / (zN - z0))
        
        # DataArray metadata
        Uscl.attrs = {
            "long_name": "X wind component between surface and density currents avegared top",
            "units" : "m/s"
        }
        Vscl.attrs = {
            "long_name": "Y wind component between surface and density currents avegared top",
            "units" : "m/s"
        }
        Uscl = Uscl.rename("Uscl")
        Vscl = Vscl.rename("Vscl")

        if verbose:
            end_time = timeit.time()
            print("Uscl... Done "+
                f"\t({end_time - start_time:.2f}s)")
            
        return Uscl.round(3), Vscl.round(3)
    except Exception:
        print(f"_UVscl failed\n{traceback.format_exc()}")
        return None, None


def _UVscl_alltimes(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        U: xr.DataArray,
        V: xr.DataArray,
        hcp: xr.DataArray,
        DENS: xr.DataArray,
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Computes the vertically averaged horizontal wind 
    from the cold pool height average.
    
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

    U : xr.DataArray (time, z, y, x)
        X-wind component.
    
    V : xr.DataArray (time, z, y, x)
        Y-wind component.

    hcp : xr.DataArray (time, y, x)
        Density currents height.

    DENS : xr.DataArray (time, y, x)
        Density currents mask.
    
    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.

    Returns
    -------
    Uscl : xr.DataArray, shape(time, y, x)
        X wind averaged on the average DENS height.

    Vscl : xr.DataArray, shape(time, y, x)
        Y wind averaged on the average DENS height.
    """
    try:
        x = U[dim_x]
        y = U[dim_y]
        time = U[dim_time]

        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc=f"Uscl, Vscl")
            else:
                start_time = timeit.time()
                print(f"Uscl, Vscl...", end="\r")
        
        Uscl = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=float),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "Uscl",
            attrs = {
                "long_name": ("X wind component averaged between surface "
                              +"and density currents avegared top"),
                "units" : "m/s"
                }
        )
        Vscl = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=float),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "Vscl",
            attrs = {
                    "long_name": ("Y wind component averaged between surface "
                                  +"and density currents avegared top"),
                    "units" : "m/s"
                    }
        )
        for t in range(len(time)):
            (Uscl[{dim_time: t}], 
             Vscl[{dim_time: t}]) = _UVscl(
                 dim_x = dim_x,
                 dim_y = dim_y,
                 dim_z = dim_z,
                 U = U.isel({dim_time: t}),
                 V = V.isel({dim_time: t}),
                 hcp = hcp.isel({dim_time: t}),
                 DENS = DENS.isel({dim_time: t}),
                 verbose = False
                 )
            if verbose and progress_bar:
                pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"Uscl, Vscl... Done "+
                    f"\t({end_time - start_time:.2f}s)")
            
        return Uscl, Vscl
    except Exception:
        print(f"_UVscl_alltimes failed\n{traceback.format_exc()}")
        return


def _UVsteer(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        P: xr.DataArray,
        U: xr.DataArray,
        V: xr.DataArray,
        Pmin: float = 60000,
        Pmax: float = 85000,
        verbose = True
    ):
    """
    Computes the average steering level wind:
    vertically averaged horizontal wind from Pmin to Pmax.
    
    Parameters
    ----------
    dim_x : str
        Name of the X dimension.

    dim_y : str
        Name of the Y dimension.

    dim_z : str
        Name of the Z dimension.
    
    P : xr.DataArray (z, y, x)
        Pressure [Pa].

    U : xr.DataArray (z, y, x)
        X-wind component.
    
    V : xr.DataArray (z, y, x)
        Y-wind component.
    
    Pmin : float, default 60000
        Steering level upper pressure boundary [Pa].
        
    Pmax : float, default 85000
        Steering level lower pressure boundary [Pa].

    verbose : bool, default True
        If True print details.
        
    Returns
    -------
    Usteer : xr.DataArray, shape()
        X wind averaged from Pmin to Pmax.

    Vsteer : xr.DataArray, shape()
        Y wind averaged from Pmin to Pmax
    """
    try:
        if verbose:
            start_time = timeit.time()
            print("Usteer...", end="\r")
        
        z = U[dim_z]
        dz = util._dz(z)
        dz_4d = dz.broadcast_like(U)   # expand dz to 4D
        
        mask = (P <= Pmax) & (P >= Pmin)
        
        U_masked = U.where(mask)
        V_masked = V.where(mask)
        
        U_dz = (U_masked * dz_4d).sum(dim=dim_z)
        V_dz = (V_masked * dz_4d).sum(dim=dim_z)

        thickness = dz_4d.where(mask).sum(dim=dim_z)

        Usteer = (U_dz / thickness).mean(dim=[dim_x, dim_y])
        Vsteer = (V_dz / thickness).mean(dim=[dim_x, dim_y])
        
        # DataArray metadata
        Usteer.attrs = {
            "long_name": f"Average X wind component between {Pmin/1e2:.0f} and {Pmax/1e2:.0f} hPa",
            "units" : "m/s",
            "Pmin (hPa)": Pmin/1e2,
            "Pmax (hPa)": Pmax/1e2,
        }
        Vsteer.attrs = {
            "long_name": f"Average Y wind component between {Pmin/1e2:.0f} and {Pmax/1e2:.0f} hPa",
            "units" : "m/s",
            "Pmin (hPa)": Pmin/1e2,
            "Pmax (hPa)": Pmax/1e2,
        }
        Usteer = Usteer.rename("Usteer")
        Vsteer = Vsteer.rename("Vsteer")

        if verbose:
            end_time = timeit.time()
            print("Usteer... Done "+
                f"\t({end_time - start_time:.2f}s)")
            
        return Usteer.round(3), Vsteer.round(3)
    except Exception:
        print(f"_UVsteer failed\n{traceback.format_exc()}")
        return None, None


def _UVsteer_alltimes(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        P: xr.DataArray,
        U: xr.DataArray,
        V: xr.DataArray,
        Pmin: float = 60000,
        Pmax: float = 85000,
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Computes the steering level average wind:
    vertically averaged horizontal wind 
    from the cold pool height average to the melting point.
    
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

    P : xr.DataArray (time, z, y, x)
        Pressure [Pa].

    U : xr.DataArray (time, z, y, x)
        X-wind component.
    
    V : xr.DataArray (time, z, y, x)
        Y-wind component.
    
    Pmin : float, default 60000
        Steering level upper pressure boundary [Pa].
        
    Pmax : float, default 85000
        Steering level lower pressure boundary [Pa].
    
    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.

    Returns
    -------
    Usteer : xr.DataArray, shape(time)
        X wind averaged from average cold pool height to melting point.

    Vsteer : xr.DataArray, shape(time)
        Y wind averaged from average cold pool height to melting point
    """
    try:
        time = U[dim_time]

        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc=f"Usteer, Vsteer")
            else:
                start_time = timeit.time()
                print(f"Usteer, Vsteer...", end="\r")
        
        Usteer = xr.DataArray(
            data = np.zeros(len(time), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "Usteer",
            attrs = {
                "long_name": ("X wind component between "+
                              f"{Pmin/1e2:.0f} hPa and {Pmax/1e2:.0f} hPa"),
                "units" : "m/s",
                "Pmin (hPa)": Pmin/1e2,
                "Pmax (hPa)": Pmax/1e2,
                }
        )
        Vsteer = xr.DataArray(
            data = np.zeros(len(time), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "Vsteer",
            attrs = {
                "long_name": ("Y wind component between "+
                              f"{Pmin/1e2:.0f} hPa and {Pmax/1e2:.0f} hPa"),
                "units" : "m/s",
                "Pmin (hPa)": Pmin/1e2,
                "Pmax (hPa)": Pmax/1e2,
                }
        )
        for t in range(len(time)):
            (Usteer[{dim_time: t}], 
             Vsteer[{dim_time: t}]) = _UVsteer(
                 dim_x = dim_x,
                 dim_y = dim_y,
                 dim_z = dim_z,
                 P = P.isel({dim_time: t}),
                 U = U.isel({dim_time: t}),
                 V = V.isel({dim_time: t}),
                 Pmin = Pmin,
                 Pmax = Pmax,
                 verbose = False
                 )
            if verbose and progress_bar:
                pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"Usteer, Vsteer... Done "+
                    f"\t({end_time - start_time:.2f}s)")
            
        return Usteer, Vsteer
    except Exception:
        print(f"_UVsteer_alltimes failed\n{traceback.format_exc()}")
        return None, None


def _WAPE(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        theta_v: xr.DataArray,
        DENS: xr.DataArray,
        hcp: float,
        g: float = 9.81,
        interpolate: bool = False,
        verbose: bool = True
    ):
    """
    Computes the wake available potential energy [J/kg].
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.
    
    dim_z : str
        Name of the z dimension.
    
    theta_v : xr.DataArray (z,y,x)
        Virtual potential temperature.

    DENS : xr.DataArray (y,x)
        Density currents mask.
    
    hcp : float
        Density currents mean height.
        
    g : float, default 9.81
        Gravitationnal constant [m/s2].

    interpolate : bool, default False
        If True, interpolates values.

    verbose : bool, default True
        If True print details.

    Returns
    -------
    WAPE : xr.DataArray
        Wake available potential energy [J/kg].
    """
    try:
        if verbose:
            start_time = timeit.time()
            print(f"WAPE (interpolate {interpolate})...", end="\r")

        if bool((DENS == 0).all()):
            print("DENS mask is empty, no object to compute (WAPE), returns (None)")
            return None

        z = theta_v[dim_z]
        dz = util._dz(z)
        thtv_w = theta_v.where(DENS)
        
        # Find indices of z > hcp (y,x)
        z_index = (z >= hcp).argmax(dim = dim_z)
        zmax = z_index.max().item() # maximum hcp index in the whole (y,x) domain

        if interpolate:
            # Interpolate values at hcp
            z_at_hcp = z.isel({dim_z: z_index-1}) # closest z value below hcp for every (y,x)
            dz_at_hcp = hcp - z_at_hcp   # dz at hcp for every (y,x)
            thtv_at_hcp = _interp_z2D(dim_z = dim_z,   # thtv at hcp for every (y,x)
                                      variable = theta_v,
                                      z_interp = hcp)
            thtv_w_at_hcp = thtv_at_hcp.where(DENS)   # Inside wake region only
            
            # Values between z0 and closest z below hcp
            dz_sliced = dz.isel({dim_z: slice(0, zmax)})
            thtv_sliced = theta_v.isel({dim_z: slice(0, zmax)})
            thtv_w_sliced = thtv_w.isel({dim_z: slice(0, zmax)})

            # Horizontal average 
            thtv_avg = thtv_sliced.mean(dim=[dim_y, dim_x], skipna=True)        # domain
            thtv_w_avg = thtv_w_sliced.mean(dim=[dim_y, dim_x], skipna=True)    # wake only
            
            thtv_at_hcp_avg = thtv_at_hcp.mean(dim=[dim_y, dim_x], skipna=True)   # domain
            thtv_w_at_hcp_avg = thtv_w_at_hcp.mean(dim=[dim_y, dim_x], skipna=True)   # wake only

            # (mean(inside wake region) - mean(domain)) / mean(domain)
            dtht_v = (thtv_w_avg - thtv_avg) / thtv_avg
            dtht_v_hcp = (thtv_w_at_hcp_avg - thtv_at_hcp_avg) / thtv_at_hcp_avg

            # We sum until the first z value below hcp then add the interpolated value at hcp
            dthtv_dz = (
                (dtht_v * dz_sliced).cumsum(dim=dim_z).isel({dim_z: zmax-1})
                + (dtht_v_hcp * dz_at_hcp)
                )
        else:
            # Values between z0 and closest z above or equal to hcp
            dz_sliced = dz.isel({dim_z: slice(0, zmax+1)})
            thtv_sliced = theta_v.isel({dim_z: slice(0, zmax+1)})
            thtv_w_sliced = thtv_w.isel({dim_z: slice(0, zmax+1)})

            # Horizontal average 
            thtv_avg = thtv_sliced.mean(dim=[dim_y, dim_x], skipna=True)        # domain
            thtv_w_avg = thtv_w_sliced.mean(dim=[dim_y, dim_x], skipna=True)    # wake only

            # (mean(inside wake region) - mean(domain)) / mean(domain)
            dtht_v = (thtv_w_avg - thtv_avg) / thtv_avg

            # We sum until the first z value above or equal to hcp
            dthtv_dz = (dtht_v * dz_sliced).cumsum(dim=dim_z).isel({dim_z: zmax})
        
        WAPE = - g * dthtv_dz
        WAPE = WAPE.rename("WAPE")
        WAPE.attrs = {"long_name" : ("Wake available potential energy"+
                                    f"(interpolate {interpolate})"),
                                    "units" : "m2/s2 or J/kg"}
        if verbose:
            end_time = timeit.time()
            print(f"WAPE (interpolate {interpolate})... Done "+
                f"\t({end_time - start_time:.2f}s)")
        
        return WAPE.round(3)
    except Exception:
        print(f"_WAPE failed\n{traceback.format_exc()}")
        return None


def _WAPE_alltimes(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        theta_v: xr.DataArray,
        DENS: xr.DataArray,
        hcp: float,
        g: float = 9.81,
        interpolate: bool = False,
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Computes the wake available potential energy [J/kg].
    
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
    
    theta_v : xr.DataArray (time,z,y,x)
        Virtual potential temperature.

    DENS : xr.DataArray (time,y,x)
        Density currents mask.
    
    hcp : xr.DataArray (time)
        Density currents mean height.
        
    g : float, default 9.81
        Gravitationnal constant [m/s2].

    interpolate : bool, default False
        If True, interpolates values.

    verbose : bool, default True
        If True print details.

    progress_bar : bool, default True
        If True and verbose True print progress_bar.

    Returns
    -------
    WAPE : xr.DataArray (time,y,x)
        Wake available potential energy [J/kg].
    """
    try:
        time = theta_v[dim_time]
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc=f"WAPE (interpolate {interpolate})")
            else:
                start_time = timeit.time()
                print(f"WAPE (interpolate {interpolate})...", end="\r")
        
        WAPE = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "WAPE",
            attrs = {
                "long_name": "Wake available potential energy",
                "units" : "m2/s2 or J/kg",
                "interpolated": interpolate
            }
        )
        for t in range(len(time)):
            WAPE[{dim_time: t}] = _WAPE(
                dim_x = dim_x,
                dim_y = dim_y,
                dim_z = dim_z,
                theta_v = theta_v.isel({dim_time: t}),
                DENS = DENS.isel({dim_time: t}),
                hcp = hcp.isel({dim_time: t}),
                g = g,
                interpolate=interpolate,
                verbose = False
                )
            if verbose and progress_bar:
                pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"WAPE (interpolate {interpolate})... Done "+
                    f"\t({end_time - start_time:.2f}s)")
                
        return WAPE
    except Exception:
        print(f"_WAPE_alltimes failed\n{traceback.format_exc()}")
        return None


def _Cstar(
        WAPE: xr.DataArray,
        kstar: float = 0.6,
        verbose: bool = True
    ):
    """
    Computes the wake spreading speed [m/s].
    
    Parameters
    ----------
    WAPE : xr.DataArray, shape()
        Wake available potential energy [J/kg].

    kstar : float, default 0.6, between 0 and 1
        Constant (Grandpeix et Lafore 2010).
    
    verbose : bool, default True
        If True print details.

    Returns
    -------
    Cstar : xr.DataArray, shape()
        Wake spreading speed [m/s].
    """
    try:
        if verbose:
            start_time = timeit.time()
            print(f"Cstar...", end="\r")

        Cstar = kstar * np.sqrt(2*WAPE)
        
        Cstar = Cstar.rename("Cstar")
        Cstar.attrs = {"long_name" : "Wake spreading speed",
                       "units" : "m/s"}
        if verbose:
            end_time = timeit.time()
            print(f"Cstar... Done "+
                f"\t({end_time - start_time:.2f}s)")
        
        return Cstar.round(3)
    except Exception:
        print(f"_Cstar failed\n{traceback.format_exc()}")
        return None


def _Cstar_alltimes(
        dim_time: str,
        WAPE: xr.DataArray,
        kstar: float = 0.6,
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Computes the wake spreading speed [m/s].
    
    Parameters
    ----------
    dim_time : str
        Name of the time dimension.

    WAPE : xr.DataArray, shape (time)
        Wape available potential energy [J/kg].

    kstar : float, default 0.6, between 0 and 1
        Constant (Grandpeix et Lafore 2010).

    verbose : bool, default True
        If True print details.

    progress_bar : bool, default True
        If True and verbose True print progress_bar.

    Returns
    -------
    Cstar : xr.DataArray, shape (time)
        Wake spreading speed [m/s].
    """
    try:
        time = WAPE[dim_time]
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc=f"Cstar")
            else:
                start_time = timeit.time()
                print(f"Cstar...", end="\r")
        
        Cstar = xr.DataArray(
            data = np.zeros(len(time), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "Cstar",
            attrs = {
                "long_name": "Wake spreading speed ",
                "units" : "m/s"
                }
        )
        for t in range(len(time)):
            Cstar[{dim_time: t}] = _Cstar(
                WAPE = WAPE.isel({dim_time: t}),
                kstar = kstar,
                verbose = False
                )
            if verbose and progress_bar:
                pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"Cstar... Done "+
                    f"\t({end_time - start_time:.2f}s)")
                
        return Cstar
    except Exception:
        print(f"_Cstar_alltimes failed\n{traceback.format_exc()}")
        return


def _UVcp(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        U: xr.DataArray,
        V: xr.DataArray,
        Cstar: float,
        Usteer: float,
        Vsteer: float,
        ksteer: float = 0.65,
        verbose: bool = True
    ):
    """
    Computes the average cold pool speed
    as the spreading speed Cstar + the downdraft
    imported steering speed (Usteer, Vsteer) [m/s].
    
    Parameters
    ----------
    dim_x : str
        Name of the X dimension.

    dim_y : str
        Name of the Y dimension.

    dim_z : str
        Name of the Z dimension.

    U : xr.DataArray, shape(z, y, x)
        X wind component [m/s].

    V : xr.DataArray, shape(z, y, x)
        Y wind component [m/s].

    Cstar : float or xr.DataArray, shape()
        Wake spreading speed [m/s].
    
    Usteer : float or xr.DataArray, shape()
        X component of the cold pool steering speed [m/s].
    
    Vsteer : float or xr.DataArray, shape()
        Y component of the cold pool steering speed [m/s].
    
    ksteer : float, default = 0.65, between 0 and 1
        Imported momentum from steering speed factor, 
        from Pantillon et al. 2015

    verbose : bool, default True
        If True print details.

    Returns
    -------
    Ucp : xr.DataArray, shape()
        X component of the average wake speed [m/s].
    
    Vcp : xr.DataArray, shape()
        Y component of the average wake speed [m/s].
    """
    try:
        if verbose:
            start_time = timeit.time()
            print(f"Ucp, Vcp...", end="\r")

        # Low level shear
        z = U[dim_z]
        low_lvl = z <= 1000
        U_masked = U.where(low_lvl).mean(dim=[dim_x, dim_y])
        V_masked = V.where(low_lvl).mean(dim=[dim_x, dim_y])
        Ushear = U_masked.differentiate(dim_z).mean(skipna=True)
        Vshear = V_masked.differentiate(dim_z).mean(skipna=True)
        signU = np.sign(Ushear)
        signV = np.sign(Vshear)
        
        Ucp = ksteer * Usteer + signU * Cstar
        Vcp = ksteer * Vsteer + signV * Cstar
        
        Ucp = Ucp.rename("Ucp")
        Ucp.attrs = {"long_name" : "X component of wake speed",
                       "units" : "m/s"}
        Vcp = Vcp.rename("Vcp")
        Vcp.attrs = {"long_name" : "Y component of wake speed",
                       "units" : "m/s"}
        
        if verbose:
            end_time = timeit.time()
            print(f"Ucp, Vcp... Done "+
                f"\t({end_time - start_time:.2f}s)")
            
        return Ucp.round(3), Vcp.round(3)
    except Exception:
        print(f"_UVcp failed\n{traceback.format_exc()}")
        return None, None


def _UVcp_alltimes(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        U: xr.DataArray,
        V: xr.DataArray,
        Cstar: xr.DataArray,
        Usteer: xr.DataArray,
        Vsteer: xr.DataArray,
        ksteer: float = 0.65,
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Computes the average cold pool speed [m/s].
    
    Parameters
    ----------
    dim_x : str
        Name of the X dimension.

    dim_y : str
        Name of the Y dimension.

    dim_z : str
        Name of the Z dimension.
    
    dim_time : str
        Name of the time dimension.

    U : xr.DataArray, shape(time, z, y, x)
        X wind component [m/s].

    V : xr.DataArray, shape(time, z, y, x)
        Y wind component [m/s].

    Cstar : xr.DataArray, shape(time)
        Wake spreading speed [m/s].
        
    Usteer : xr.DataArray, shape(time)
        X component of the cold pool steering speed [m/s].

    Vsteer : xr.DataArray, shape(time)
        Y component of the cold pool steering speed [m/s].

    ksteer : float, default = 0.65, between 0 and 1
        Imported momentum from steering speed factor, 
        from Pantillon et al. 2015

    verbose : bool, default True
        If True print details.

    Returns
    -------
    Ucp : xr.DataArray, shape(time)
        X component of the average cold pool speed [m/s].
    
    Vcp : xr.DataArray, shape(time)
        Y component of the average cold pool speed [m/s].
    """
    try:
        time = U[dim_time]
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc=f"Ucp, Vcp")
            else:
                start_time = timeit.time()
                print(f"Ucp, Vcp...", end="\r")
        
        Ucp = xr.DataArray(
            data = np.zeros(len(time), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "Ucp",
            attrs = {
                "long_name": "X component of the average wake speed",
                "units" : "m/s"
                }
        )
        Vcp = xr.DataArray(
            data = np.zeros(len(time), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "Vcp",
            attrs = {
                "long_name": "Y component of the average wake speed",
                "units" : "m/s"
                }
        )
        for t in range(len(time)):
            (Ucp[{dim_time: t}],
             Vcp[{dim_time: t}]) = _UVcp(
                 dim_x = dim_x,
                 dim_y = dim_y,
                 dim_z = dim_z,
                 U = U[{dim_time: t}],
                 V = V[{dim_time: t}],
                 Cstar = Cstar[{dim_time: t}],
                 Usteer = Usteer[{dim_time: t}],
                 Vsteer = Vsteer[{dim_time: t}],
                 ksteer = ksteer,
                 verbose = False
             )
            if verbose and progress_bar:
                pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"Ucp, Vcp... Done "+
                    f"\t({end_time - start_time:.2f}s)")

        return Ucp, Vcp
    except Exception:
        print(f"_UVcp_alltimes failed\n{traceback.format_exc()}")
        return None, None


def _UVpropa(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        U: xr.DataArray,
        V: xr.DataArray,
        Ucp: float,
        Vcp: float,
        Uscl: float,
        Vscl: float,
        kenv: float = 0.6,
        verbose: bool = True
    ):
    """
    Computes the average cold pool propagating speed 
    as the cold pool speed + the environmental wind [m/s].
    
    Parameters
    ----------
    dim_x : str
        Name of the X dimension.

    dim_y : str
        Name of the Y dimension.

    dim_z : str
        Name of the Z dimension.

    U : xr.DataArray, shape(z, y, x)
        X wind component [m/s].

    V : xr.DataArray, shape(z, y, x)
        Y wind component [m/s].
        
    Ucp : float or xr.DataArray, shape()
        X component of the cold pool speed [m/s].

    Vcp : float or xr.DataArray, shape()
        Y component of the cold pool speed [m/s].
    
    Uscl : float or xr.DataArray, shape()
        X component of the subcloud layer wind [m/s].
        The wind vertically averaged to the wakes height.

    Vscl : float or xr.DataArray, shape()
        Y component of the subcloud layer wind [m/s].
        The wind vertically averaged to the wakes height.

    kenv : float, default = 0.6, between 0 and 1
        Imported momentum from environment speed factor, 
        from Parker 1996.

    verbose : bool, default True
        If True print details.

    Returns
    -------
    Upropa : xr.DataArray, shape()
        X component of the average cold pool propagating speed [m/s].
    
    Vpropa : xr.DataArray, shape()
        Y component of the average cold pool propagating speed [m/s].
    """
    try:
        if verbose:
            start_time = timeit.time()
            print(f"Upropa, Vpropa...", end="\r")
        
        # Low level shear
        z = U[dim_z]
        low_lvl = z <= 1000
        U_masked = U.where(low_lvl).mean(dim=[dim_x, dim_y])
        V_masked = V.where(low_lvl).mean(dim=[dim_x, dim_y])
        Ushear = U_masked.differentiate(dim_z).mean(skipna=True)
        Vshear = V_masked.differentiate(dim_z).mean(skipna=True)
        signshear = np.sign(Ushear)
        signshear = np.sign(Vshear)

        if np.abs(Ushear) <= 0.002:
            Upropa = Ucp * 0
        else:
            if np.sign(Uscl) == np.sign(Ucp):
                Upropa = Ucp
            else:
                Upropa = Ucp + kenv * Uscl
        
        if np.abs(Vshear) <= 0.002:
            Vpropa = Vcp * 0
        else:
            if np.sign(Vscl) == np.sign(Vcp):
                Vpropa = Vcp
            else:
                Vpropa = Vcp + kenv * Vscl
        
        Upropa = Upropa.rename("Upropa")
        Upropa.attrs = {"long_name" : "X component of wake propagating speed",
                       "units" : "m/s"}
        Vpropa = Vpropa.rename("Vpropa")
        Vpropa.attrs = {"long_name" : "Y component of wake propagating speed",
                       "units" : "m/s"}
        
        if verbose:
            end_time = timeit.time()
            print(f"Upropa, Vpropa... Done "+
                f"\t({end_time - start_time:.2f}s)")
            
        return Upropa.round(3), Vpropa.round(3)
    except Exception:
        print(f"_Uproga_Vpropa failed\n{traceback.format_exc()}")
        return None, None


def _UVpropa_alltimes(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        U: xr.DataArray,
        V: xr.DataArray,
        Ucp: xr.DataArray,
        Vcp: xr.DataArray,
        Uscl: xr.DataArray,
        Vscl: xr.DataArray,
        kenv: float = 0.6,
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Computes the average cold pool propagating speed [m/s].
    
    Parameters
    ----------
    dim_x : str
        Name of the X dimension.

    dim_y : str
        Name of the Y dimension.

    dim_z : str
        Name of the Z dimension.
    
    dim_time : str
        Name of the time dimension.

    U : xr.DataArray, shape(time, z, y, x)
        X wind component [m/s].

    V : xr.DataArray, shape(time, z, y, x)
        Y wind component [m/s].
        
    Ucp : xr.DataArray, shape(time)
        X component of the cold pool speed [m/s].

    Vcp : xr.DataArray, shape(time)
        Y component of the cold pool speed [m/s].
    
    Uscl : xr.DataArray, shape(time)
        X component of the subcloud layer wind [m/s].
        The wind vertically averaged to the wakes height.

    Vscl : xr.DataArray, shape(time)
        Y component of the subcloud layer wind [m/s].
        The wind vertically averaged to the wakes height.

    kenv : float, default = 0.6, between 0 and 1
        Imported momentum from environment speed factor, 
        from Parker 1996.

    verbose : bool, default True
        If True print details.

    Returns
    -------
    Upropa : xr.DataArray, shape(time)
        X component of the average cold pool propagating speed [m/s].
    
    Vpropa : xr.DataArray, shape(time)
        Y component of the average cold pool propagating speed [m/s].
    """
    try:
        time = U[dim_time]
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc=f"Upropa, Vpropa")
            else:
                start_time = timeit.time()
                print(f"Upropa, Vpropa...", end="\r")
        
        Upropa = xr.DataArray(
            data = np.zeros(len(time), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "Upropa",
            attrs = {
                "long_name": "X component of the average cold pool propagating speed",
                "units" : "m/s"
                }
        )
        Vpropa = xr.DataArray(
            data = np.zeros(len(time), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "Vpropa",
            attrs = {
                "long_name": "Y component of the average cold pool propagating speed",
                "units" : "m/s"
                }
        )
        for t in range(len(time)):
            (Upropa[{dim_time: t}],
             Vpropa[{dim_time: t}]) = _UVpropa(
                 dim_x = dim_x,
                 dim_y = dim_y,
                 dim_z = dim_z,
                 U = U[{dim_time: t}],
                 V = V[{dim_time: t}],
                 Ucp = Ucp[{dim_time: t}],
                 Vcp = Vcp[{dim_time: t}],
                 Uscl = Uscl[{dim_time: t}],
                 Vscl = Vscl[{dim_time: t}],
                 kenv = kenv,
                 verbose = False
             )
            if verbose and progress_bar:
                pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"Upropa, Vpropa... Done "+
                    f"\t({end_time - start_time:.2f}s)")

        return Upropa, Vpropa
    except Exception:
        print(f"_UVpropa_alltimes failed\n{traceback.format_exc()}")
        return None, None


def _CDENS(
        U: xr.DataArray,
        V: xr.DataArray,
        DENS: xr.DataArray,
        GUST: xr.DataArray,
        verbose: bool = True
    ):
    """
    Computes the wake propagating speed [m/s].
    
    Parameters
    ----------
    U : xr.DataArray, shape(y, x)
        X wind component [m/s].

    V : xr.DataArray, shape(y, x)
        Y wind component [m/s].

    DENS : xr.DataArray, shape(y, x)
        Density current labeled mask.
    
    GUST : xr.DataArray, shape(y, x)
        Gust front labeled mask.
    
    verbose : bool, default True
        If True print details.

    Returns
    -------
    CDENS : xr.DataArray
        Wake propagating speed [m/s].
    """
    try:
        if verbose:
            start_time = timeit.time()
            print(f"CDENS...", end="\r")

        gust_labels = GUST.values
        dens_labels = DENS.values
        gust_mask = gust_labels > 0
        dens_mask = dens_labels > 0
        # 8-neighbors
        structure = np.ones((3,3))
        # Dilute DENS to detect neighbors
        dens_touch = binary_dilation(dens_mask, structure=structure)
        # Find GUST adjacents to DENS
        touching_ids = np.unique(gust_labels[dens_touch])
        # Remove background
        touching_ids = touching_ids[touching_ids != 0]
        # Final mask : GUST if adjacent to DENS
        GUSTifDENS = np.isin(gust_labels, touching_ids)

        mask = (GUSTifDENS) & (DENS.astype(bool))
        # mask = GUSTifDENS

        u = U.where(mask).mean()
        v = V.where(mask).mean()

        CDENS = u
        # CDENS = np.round(np.sqrt(u**2 + v**2), 2)
        
        CDENS = CDENS.rename("CDENS")
        CDENS.attrs = {
            "long_name" : "Wake propagating speed",
            "units" : "m/s"
        }
        if verbose:
            end_time = timeit.time()
            print(f"CDENS... Done "+
                f"\t({end_time - start_time:.2f}s)")
        
        # vmax = U.max().item()
        # vmin = - vmax
        # fig, ax = plt.subplots(1,2, figsize=(16,8))
        # ax1, ax2 = ax
        # sc1 = ax1.pcolor(U, cmap="seismic", vmin=vmin, vmax=vmax)
        # cbar1 = fig.colorbar(sc1, ax=ax1, label="m/s")
        # ax1.mask(dens_mask, colors="black")
        # ax1.mask(gust_mask, colors="green")
        # ax1.set_title("GUST (green), DENS (black)")
        # ax2.pcolor(U, cmap="seismic", vmin=vmin, vmax=vmax)
        # ax2.mask(GUSTifDENS, colors="black")
        # ax2.set_title("GUSTifDENS")
        # fig.suptitle(f"CDENS : {CDENS.values:.2f} m/s \n"+
        #              f"mean(U): {U.mean().values:.2f} m/s")
        # fig.tight_layout()
        # plt.show()

        return CDENS.round(3)
    except Exception:
        print(f"_CDENS failed\n{traceback.format_exc()}")
        return None


def _CDENS_alltimes(
        dim_time: str,
        U: xr.DataArray,
        V: xr.DataArray,
        DENS: xr.DataArray,
        GUST: xr.DataArray,
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Computes the wake propagating speed [m/s].
    
    Parameters
    ----------
    dim_time : str
        Name of the time dimension.

    U : xr.DataArray, shape(time, y, x)
        X wind component [m/s].

    V : xr.DataArray, shape(time, y, x)
        Y wind component [m/s].

    DENS : xr.DataArray, shape(time, y, x)
        Density current mask.
    
    GUST : xr.DataArray, shape(time, y, x)
        Gust front mask.
    
    verbose : bool, default True
        If True print details.

    progress_bar : bool, default True
        If True and verbose True print progress_bar.

    Returns
    -------
    CDENS : xr.DataArray, shape(time)
        Wake propagating speed [m/s].
    """
    try:
        time = U[dim_time]
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc=f"CDENS")
            else:
                start_time = timeit.time()
                print(f"CDENS...", end="\r")
        
        CDENS = xr.DataArray(
            data = np.zeros(len(time), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "CDENS",
            attrs = {
                "long_name": "Wake propagating speed ",
                "units" : "m/s"
                }
        )
        for t in range(len(time)):
            CDENS[{dim_time: t}] = _CDENS(
                U = U.isel({dim_time: t}),
                V = V.isel({dim_time: t}),
                DENS = DENS.isel({dim_time: t}),
                GUST = GUST.isel({dim_time: t}),
                verbose = False
                )
            if verbose and progress_bar:
                pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"CDENS... Done "+
                    f"\t({end_time - start_time:.2f}s)")

        return CDENS.round(3)
    except Exception:
        print(f"_CDENS_alltimes failed\n{traceback.format_exc()}")
        return None


def compute_gust_width(
        dim_x: str, 
        dim_y: str, 
        GUST: xr.DataArray
    ):
    dx = float(GUST[dim_x].diff(dim_x).mean())
    dy = float(GUST[dim_y].diff(dim_y).mean())
    
    labels = np.unique(GUST.values)
    labels = labels[labels != 0]
    
    widths = []
    for prop in regionprops(GUST.values.astype(int)):
        if prop.label == 0:
            continue
        # minor_axis_length is in pixels; scale by grid spacing
        # Use geometric mean of dx/dy for spacing
        pixel_scale = np.sqrt(dx * dy)
        widths.append(prop.axis_minor_length * pixel_scale)

    width_da = xr.DataArray(
        widths,
        dims="label",
        coords={"label": labels},
        name="gust_width",
        attrs={"units": "m"}
    )
    return float(width_da.mean()), width_da


def _Wlift(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        U: xr.DataArray,
        V: xr.DataArray,
        GUST: xr.DataArray,
        hcp: xr.DataArray,
        Cstar: xr.DataArray,
        Uscl: xr.DataArray,
        Vscl: xr.DataArray,
        Usteer: xr.DataArray,
        Vsteer: xr.DataArray,
        kenv: float = 0.6,
        ksteer: float = 0.65,
        verbose: bool = True,
        plot: bool = False
    ):
    """
    Computes the lifting wind speed [m/s].
    
    Parameters
    ----------
    dim_x : str
        Name of the X dimension.

    dim_y : str
        Name of the Y dimension.

    dim_z : str
        Name of the Z dimension.

    U : xr.DataArray, shape(z, y, x)
        X wind component [m/s].

    V : xr.DataArray, shape(z, y, x)
        Y wind component [m/s].

    GUST : xr.DataArray, shape(y, x)
        Gust front labeled mask.

    hcp : xr.DataArray, shape()
        DENS height [m].

    Cstar : float or xr.DataArray, shape()
        Wake spreading speed [m/s].
    
    Uscl : float or xr.DataArray, shape()
        X component of the subcloud layer wind [m/s].
        The wind vertically averaged to the wakes height.

    Vscl : float or xr.DataArray, shape()
        Y component of the subcloud layer wind [m/s].
        The wind vertically averaged to the wakes height.
    
    Usteer : float or xr.DataArray, shape()
        X component of the cold pool steering speed [m/s].

    Vsteer : float or xr.DataArray, shape()
        Y component of the cold pool steering speed [m/s].

    kenv : float, default = 0.6, between 0 and 1
        Imported momentum from environment speed factor, 
        from Parker 1996.
    
    ksteer : float, default = 0.65, between 0 and 1
        Imported momentum from steering speed factor, 
        from Pantillon et al. 2015

    verbose : bool, default True
        If True print details.

    Returns
    -------
    Wlift : xr.DataArray
        Lifting wind speed [m/s].

    dgust : xr.DataArray
        Average gust width [m].
    """
    try:
        if verbose:
            start_time = timeit.time()
            print(f"Wlift...", end="\r")
        
        if bool((GUST == 0).all()):
            print("GUST mask is empty, no object to compute (Wlift, dgust), returns (None, None)")
            return None, None

        # Low level shear
        z = U[dim_z]
        mask = z <= 1000
        U_masked = U.where(mask).mean(dim=[dim_x, dim_y])
        V_masked = V.where(mask).mean(dim=[dim_x, dim_y])
        Ushear = U_masked.differentiate(dim_z)
        Vshear = V_masked.differentiate(dim_z)
        signU = np.sign(Ushear.mean(skipna=True))
        signV = np.sign(Vshear.mean(skipna=True))
        
        # GUST average width
        dgust, _ = compute_gust_width(
            dim_x = dim_x,
            dim_y = dim_y,
            GUST = GUST
        )
        Ul = signU * ksteer * Usteer + Cstar
        Ur = signU * kenv * Uscl

        Wlift = (hcp / dgust) * (Ul - Ur)
        
        Wlift = Wlift.rename("Wlift")
        Wlift.attrs = {"long_name" : "Lifting wind speed",
                       "units" : "m/s"}
        
        if plot:
            x = GUST[dim_x] / 1e3
            y = GUST[dim_y] / 1e3
            fig, ax = plt.subplots(1,1, figsize=(5,4))
            ax.pcolor(x, y, GUST)
            ax.set_title(f"GUST, hcp avg : {hcp.mean():.2f} m, "+
                         f"\nCstar : {Cstar.item():.2f} m/s, Usteer : {Usteer.item():.2f} m/s, Uscl : {Uscl.item():.2f} m/s"+
                         f"\nUl : {Ul.item():.2f} m/s, Ur : {Ur.item():.2f} m/s"+
                         f"\nwidth avg {dgust:.2f} m, Wlift: {Wlift:.2f} m/s")
            fig.tight_layout()
            plt.show()

        dgust = xr.DataArray(
            data    = dgust,
            name = "dgust",
            attrs = {
                "long_name": "Average gust width",
                "units" : "m"
                }
            )
        
        if verbose:
            end_time = timeit.time()
            print(f"Wlift... Done "+
                f"\t({end_time - start_time:.2f}s)")
        
        return Wlift.round(3), dgust
    except Exception:
        print(f"_Wlift failed\n{traceback.format_exc()}")
        return None


def _Wlift_alltimes(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        U: xr.DataArray,
        V: xr.DataArray,
        GUST: xr.DataArray,
        hcp: xr.DataArray,
        Cstar: xr.DataArray,
        Uscl: xr.DataArray,
        Vscl: xr.DataArray,
        Usteer: xr.DataArray,
        Vsteer: xr.DataArray,
        kenv: float = 0.6,
        ksteer: float = 0.65,
        verbose: bool = True,
        progress_bar: bool = True,
    ):
    """
    Computes the lifting wind speed [m/s].
    
    Parameters
    ----------
    dim_x : str
        Name of the X dimension.

    dim_y : str
        Name of the Y dimension.

    dim_z : str
        Name of the Z dimension.
    
    dim_time : str
        Name of the time dimension.

    dim_z : str
        Name of the Z dimension.

    U : xr.DataArray, shape(time, z, y, x)
        X wind component [m/s].

    V : xr.DataArray, shape(time, z, y, x)
        Y wind component [m/s].

    GUST : xr.DataArray, shape(time, y, x)
        Gust front labeled mask.

    hcp : xr.DataArray, shape(time)
        DENS height [m].

    Cstar : float or xr.DataArray, shape(time)
        Wake spreading speed [m/s].
        
    Uscl : float or xr.DataArray, shape(time)
        X component of the subcloud layer wind [m/s].
        The wind vertically averaged to the wakes height.

    Vscl : float or xr.DataArray, shape(time)
        Y component of the subcloud layer wind [m/s].
        The wind vertically averaged to the wakes height.
    
    Usteer : float or xr.DataArray, shape(time)
        X component of the cold pool steering speed [m/s].

    Vsteer : float or xr.DataArray, shape(time)
        Y component of the cold pool steering speed [m/s].
    
    kenv : float, default = 0.6, between 0 and 1
        Imported momentum from environment speed factor, 
        from Parker 1996.
    
    ksteer : float, default = 0.65, between 0 and 1
        Imported momentum from steering speed factor, 
        from Pantillon et al. 2015

    verbose : bool, default True
        If True print details.

    progress_bar : bool, default True
        If True and verbose True print progress_bar.

    Returns
    -------
    Wlift : xr.DataArray, shape (time)
        Lifting wind speed [m/s].

    dgust : xr.DataArray, shape (time)
        Average gust width [m].
    """
    try:
        time = GUST[dim_time]
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc=f"Wlift")
            else:
                start_time = timeit.time()
                print(f"Wlift...", end="\r")
        
        Wlift = xr.DataArray(
            data = np.zeros(len(time), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "Wlift",
            attrs = {
                "long_name": "Lifting wind speed",
                "units" : "m/s"
                }
        )
        dgust = xr.DataArray(
            data = np.zeros(len(time), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "dgust",
            attrs = {
                "long_name": "Average gust width",
                "units" : "m"
                }
        )
        for t in range(len(time)):
            (Wlift[{dim_time: t}],
             dgust[{dim_time: t}]) = _Wlift(
                dim_x = dim_x,
                dim_y = dim_y,
                dim_z = dim_z,
                U = U.isel({dim_time: t}),
                V = V.isel({dim_time: t}),
                GUST = GUST.isel({dim_time: t}),
                hcp = hcp.isel({dim_time: t}),
                Cstar = Cstar.isel({dim_time: t}),
                Uscl = Uscl.isel({dim_time: t}),
                Vscl = Vscl.isel({dim_time: t}),
                Usteer = Usteer.isel({dim_time: t}),
                Vsteer = Vsteer.isel({dim_time: t}),
                kenv = kenv,
                ksteer = ksteer,
                verbose = False
                )
            if verbose and progress_bar:
                pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"Wlift... Done "+
                    f"\t({end_time - start_time:.2f}s)")

        return Wlift, dgust
    except Exception:
        print(f"_Wlift_alltimes failed\n{traceback.format_exc()}")
        return None


def _WGUST(
        dim_z: str,
        W: xr.DataArray,
        hcp: xr.DataArray,
        DENS: xr.DataArray,
        GUST: xr.DataArray,
        verbose: bool = True,
        plot: bool = False
    ):
    """
    Computes the average vertical wind speed above GUST [m/s].
    
    Parameters
    ----------
    dim_z : str
        Name of Z dimension

    W : xr.DataArray, shape(z, y, x)
        Z wind component [m/s].

    hcp : xr.DataArray, shape(y, x)
        DENS height [m].

    DENS : xr.DataArray, shape(y, x)
        Density current labeled mask.
    
    GUST : xr.DataArray, shape(y, x)
        Gust front labeled mask.
    
    verbose : bool, default True
        If True print details.

    Returns
    -------
    WGUSTmean : xr.DataArray, shape()
        Average vertical wind speed above GUST [m/s].
    
    WGUSTmax : xr.DataArray, shape()
        Maximum vertical wind speed above GUST [m/s].
    """
    try:
        if verbose:
            start_time = timeit.time()
            print(f"WGUST...", end="\r")
        
        if bool((DENS == 0).all()):
            print("DENS mask is empty, no object to compute (WGUST), returns (None)")
            return None, None

        gust_labels = GUST.values
        dens_labels = DENS.values
        gust_mask = gust_labels > 0
        dens_mask = dens_labels > 0
        # 8-neighbors
        structure = np.ones((3,3))
        # Dilute DENS mask to find adjacent GUST
        dens_touch = binary_dilation(dens_mask, structure=structure)
        # Extract labels where dilation overlaps gusts
        touching_ids = np.unique(gust_labels[dens_touch])
        # Remove background
        touching_ids = touching_ids[touching_ids != 0]
        # Keep entire gust objects
        GUSTifDENS = np.isin(gust_labels, touching_ids)
        
        z = W[dim_z]
        hcp_avg = hcp.where(dens_mask).mean(skipna=True)
        z_i = z.where(z <= hcp_avg).argmax(dim=dim_z)
        W_at_hcp = W.isel({dim_z: z_i})
        # WGUST = W_at_hcp.where(GUSTifDENS).mean(skipna=True)
        WGUSTmax = W_at_hcp.where((W_at_hcp > 0) & GUSTifDENS).max(skipna=True)
        WGUSTmean = W_at_hcp.where((W_at_hcp > 0) & GUSTifDENS).mean(skipna=True)
        
        WGUSTmax = WGUSTmax.rename("WGUSTmax")
        WGUSTmax.attrs = {
            "long_name" : ("Maximum vertical wind speed above GUST "+
                           "if adjacent to DENS"),
            "units" : "m/s"
        }
        WGUSTmean = WGUSTmean.rename("WGUSTmean")
        WGUSTmean.attrs = {
            "long_name" : ("Average vertical wind speed above GUST "+
                           "if adjacent to DENS"),
            "units" : "m/s"
        }
        
        if plot:
            GUST_ENV = ((gust_mask) & ~(dens_mask))
            GUSTifDENS_ENV = (GUSTifDENS & ~(dens_mask))
            
            WGUST_ENV = W_at_hcp.where(GUST_ENV).mean(skipna=True)
            WGUSTifDENS_ENV = W_at_hcp.where(GUSTifDENS_ENV).mean(skipna=True)
            
            vmax = W.sel({dim_z:hcp_avg.item()}, method="nearest").max().item()
            # vmax=1
            vmin = - vmax
            fig, ax = plt.subplots(2,2, figsize=(9,8))
            (ax1, ax2,
            ax3, ax4) = (ax[0,0], ax[0,1],
                        ax[1,0], ax[1,1])
            
            sc1 = ax1.pcolor(W.sel({dim_z:hcp_avg.item()}, method="nearest"),
                            cmap="seismic", vmin=vmin, vmax=vmax)
            cbar1 = fig.colorbar(sc1, ax=ax1, label=W.units.strip())
            ax1.mask(gust_mask, colors="green")
            ax1.mask(dens_mask, colors="black")
            ax1.set_title("DENS (black), GUST (green), "+
                         f"WGUST : {W_at_hcp.where(GUST).mean(skipna=True).item():.3f} m/s")

            ax2.pcolor(W.sel({dim_z:hcp_avg.item()}, method="nearest"),
                    cmap="seismic", vmin=vmin, vmax=vmax)
            ax2.mask(GUST_ENV, colors="green")
            ax2.set_title("GUST & ~DENS, "+
                         f"WGUST : {WGUST_ENV.item():.3f} m/s")

            ax3.pcolor(W.sel({dim_z:hcp_avg.item()}, method="nearest"),
                    cmap="seismic", vmin=vmin, vmax=vmax)
            ax3.mask(GUSTifDENS, colors="green")
            ax3.set_title("GUST if DENS, "+
                         f"WGUST : {WGUSTmax.item():.3f} m/s")

            ax4.pcolor(W.sel({dim_z:hcp_avg.item()}, method="nearest"),
                    cmap="seismic", vmin=vmin, vmax=vmax)
            ax4.mask(GUSTifDENS_ENV, colors="green")
            ax4.set_title("(GUST if DENS) & ~DENS, "+
                         f"WGUST : {WGUSTifDENS_ENV.item():.3f} m/s")  

            fig.suptitle(f"average hcp(DENS): {hcp_avg.values:.2f} m"+
                         f"\nW at {z[z_i].item():.2f} m")
            fig.tight_layout()
            fig.show()

        if verbose:
            end_time = timeit.time()
            print(f"WGUST... Done "+
                f"\t({end_time - start_time:.2f}s)")
        
        return WGUSTmean.round(3), WGUSTmax.round(3)
    except Exception:
        print(f"_WGUST failed\n{traceback.format_exc()}")
        return None, None


def _WGUST_alltimes(
        dim_time: str,
        dim_z: str,
        W: xr.DataArray,
        hcp: xr.DataArray,
        DENS: xr.DataArray,
        GUST: xr.DataArray,
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Computes the mean vertical wind speed above GUST [m/s].
    
    Parameters
    ----------
    dim_z : str
        Name of Z dimension

    dim_time : str
        Name of the time dimension.

    W : xr.DataArray, shape(z, y, x)
        Z wind component [m/s].

    hcp : xr.DataArray, shape(y, x)
        DENS height [m].

    DENS : xr.DataArray, shape(y, x)
        Density current mask.
    
    GUST : xr.DataArray, shape(y, x)
        Gust front mask.
    
    verbose : bool, default True
        If True print details.

    progress_bar : bool, default True
        If True and verbose True print progress_bar.

    Returns
    -------
    WGUSTmean : xr.DataArray, shape(time)
        Mean vertical wind speed above GUST [m/s].

    WGUSTmax : xr.DataArray, shape(time)
        Maximum vertical wind speed above GUST [m/s].
    """
    try:
        time = W[dim_time]
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc=f"WGUST")
            else:
                start_time = timeit.time()
                print(f"WGUST...", end="\r")
        
        WGUSTmean = xr.DataArray(
            data = np.zeros(len(time), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "WGUSTmean",
            attrs = {
                "long_name": ("Mean vertical wind speed above GUST "),
                "units" : "m/s"
                }
        )
        WGUSTmax = xr.DataArray(
            data = np.zeros(len(time), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "WGUSTmax",
            attrs = {
                "long_name": ("Maximum vertical wind speed above GUST "),
                "units" : "m/s"
                }
        )
        for t in range(len(time)):
            (WGUSTmean[{dim_time: t}],
             WGUSTmax[{dim_time: t}]) = _WGUST(
                dim_z = dim_z,
                W = W.isel({dim_time: t}),
                hcp = hcp.isel({dim_time: t}),
                DENS = DENS.isel({dim_time: t}),
                GUST = GUST.isel({dim_time: t}),
                verbose = False
                )
            if verbose and progress_bar:
                pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"WGUST... Done "+
                    f"\t({end_time - start_time:.2f}s)")

        return WGUSTmean.round(3), WGUSTmax.round(3)
    except Exception:
        print(f"_WGUST_alltimes failed\n{traceback.format_exc()}")
        return None


def _vorticity(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        U: xr.DataArray,
        V: xr.DataArray,
        W: xr.DataArray,
        verbose: bool = True,
    ):
    """
    Computes the average vertical wind speed above GUST [m/s].
    
    Parameters
    ----------
    dim_x : str
        Name of X dimension

    dim_y : str
        Name of Y dimension

    dim_z : str
        Name of Z dimension

    U : xr.DataArray, shape(z, y, x)
        X wind component [m/s].

    V : xr.DataArray, shape(z, y, x)
        Y wind component [m/s].

    W : xr.DataArray, shape(z, y, x)
        Z wind component [m/s].
    
    verbose : bool, default True
        If True print details.

    Returns
    -------
    vortx : xr.DataArray, shape(z,y,x)
    
    vorty : xr.DataArray, shape(z,y,x)

    vortz : xr.DataArray, shape(z,y,x)
    """
    try:
        if verbose:
            start_time = timeit.time()
            print(f"vorticity...", end="\r")
        
        U = U.sel({dim_z: slice(None, 2000)})
        V = V.sel({dim_z: slice(None, 2000)})
        W = W.sel({dim_z: slice(None, 2000)})

        dudy = U.differentiate(coord=dim_y)
        dudz = U.differentiate(coord=dim_z)
        dvdx = V.differentiate(coord=dim_x)
        dvdz = V.differentiate(coord=dim_z)
        dwdx = W.differentiate(coord=dim_x)
        dwdy = W.differentiate(coord=dim_y)

        vortx = dwdy - dvdz
        vorty = dudz - dwdx
        vortz = dvdx - dudy

        vortx = vortx.rename("vortx")
        vorty = vorty.rename("vorty")
        vortz = vortz.rename("vortz")
        vortx.attrs = {
            "long_name" : "X vorticity component",
            "units" : "/s"
        }
        vorty.attrs = {
            "long_name" : "Y vorticity component",
            "units" : "/s"
        }
        vortz.attrs = {
            "long_name" : "Z vorticity component",
            "units" : "/s"
        }
        if verbose:
            end_time = timeit.time()
            print(f"vorticity... Done "+
                f"\t({end_time - start_time:.2f}s)")
        
        return vortx, vorty, vortz
    except Exception:
        print(f"_vorticity failed\n{traceback.format_exc()}")
        return None, None, None
    

def _vorticity_alltimes(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        U: xr.DataArray,
        V: xr.DataArray,
        W: xr.DataArray,
        verbose: bool = True,
        progress_bar: bool = True,
    ):
    """
    Computes the average vertical wind speed above GUST [m/s].
    
    Parameters
    ----------
    dim_x : str
        Name of X dimension

    dim_y : str
        Name of Y dimension

    dim_z : str
        Name of Z dimension

    dim_time : str
        Name of time dimension

    U : xr.DataArray, shape(time,z,y,x)
        X wind component [m/s].

    V : xr.DataArray, shape(time,z,y,x)
        Y wind component [m/s].

    W : xr.DataArray, shape(time,z,y,x)
        Z wind component [m/s].
    
    verbose : bool, default True
        If True print details.

    progress_bar : bool, default True
        If True and verbose True print progress_bar.

    Returns
    -------
    vortx : xr.DataArray, shape(time,z,y,x)
    
    vorty : xr.DataArray, shape(time,z,y,x)

    vortz : xr.DataArray, shape(time,z,y,x)
    """
    try:
        x = U[dim_x]
        y = U[dim_y]
        z = U[dim_z].sel({dim_z: slice(None, 2000)})
        time = U[dim_time]
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc=f"vorticity")
            else:
                start_time = timeit.time()
                print(f"vorticity...", end="\r")
        
        vortx = xr.DataArray(
            data = np.zeros((len(time), len(z), len(y), len(x)), dtype=float),
            dims = (dim_time, dim_z, dim_y, dim_x),
            coords = {dim_time: time,  dim_z: z, dim_y: y, dim_x: x},
            name = "vortx",
            attrs = {"long_name" : "X vorticity component",
                     "units" : "/s"}
        )
        vorty = xr.DataArray(
            data = np.zeros((len(time), len(z), len(y), len(x)), dtype=float),
            dims = (dim_time, dim_z, dim_y, dim_x),
            coords = {dim_time: time,  dim_z: z, dim_y: y, dim_x: x},
            name = "vorty",
            attrs = {"long_name" : "Y vorticity component",
                     "units" : "/s"}
        )
        vortz = xr.DataArray(
            data = np.zeros((len(time), len(z), len(y), len(x)), dtype=float),
            dims = (dim_time, dim_z, dim_y, dim_x),
            coords = {dim_time: time,  dim_z: z, dim_y: y, dim_x: x},
            name = "vortz",
            attrs = {"long_name" : "Z vorticity component",
                     "units" : "/s"}
        )
        for t in range(len(time)):
            (vortx[{dim_time: t}],
             vorty[{dim_time: t}],
             vortz[{dim_time: t}]) = _vorticity(
                dim_x = dim_x,
                dim_y = dim_y,
                dim_z = dim_z,
                U = U.isel({dim_time: t}),
                V = V.isel({dim_time: t}),
                W = W.isel({dim_time: t}),
                verbose = False
                )
            if verbose and progress_bar:
                pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"vorticity... Done "+
                    f"\t({end_time - start_time:.2f}s)")
        
        return vortx, vorty, vortz
    except Exception:
        print(f"_vorticity_alltimes failed\n{traceback.format_exc()}")
        return None, None, None
    
##############################################################################
#                                 ALGORITHM
##############################################################################
def _launch_algorithm(
    dim_x: str,
    dim_y: str,
    dim_z: str,
    T: xr.DataArray,
    P: xr.DataArray,
    U: xr.DataArray,
    V: xr.DataArray,
    QV: xr.DataArray,
    U_anomaly: xr.DataArray | None=None,
    P0: float = 1e5,
    Rd: float = 287,
    Cp: float = 1006,
    zmax_hmix: float = 5e3,
    threshold_hmix: float = 0.2,
    zmax_hcp: float = 0,
    gust_by_convergence: bool = False,
    hadv_thtv_mix_threshold: float = -1e-3,
    divUV_mix_threshold: float = -2e-3,
    gust_percentile: float = 0.25,
    cp_hmix_threshold: float = 400,
    method_advanced: bool = True,
    merge: bool = True,
    periodic: bool = False,
    edge: bool = False,
    interpolate: bool = True,
    filter_hcp: bool = True,
    verbose: bool = True,
    plot:   bool | None = False,
    ):
    """
    Launches cold pool detection algorithm.
    Saves all variables in a dataset.

    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    dim_z : str
        Name of the z dimension.
    
    T : xr.DataArray
        Temperature [K].
    
    P : xr.DataArray
        Pressure [Pa].
    
    U : xr.DataArray
        X wind component [m/s].

    V : xr.DataArray
        Y wind component [m/s].

    QV : xr.DataArray
        Water vapor mixing ratio [kg/kg].
    
    U_anomaly : xr.DataArray, optional
        X wind component [m/s] offset by the forced
        wind shear profile. For the DENS detection method
        if the wind is forced it can lead to errors, this
        input makes it possible to work in that case. The
        detection method will use this wind field instead of U
        to detect gust fronts if given.

    P0 : float, default 1e5
        Standard pressure [Pa]
    
    Rd : float, default = 289
        Dry air constant [J/K].

    Cp : float, default = 1006
        Dry air specific heat capacity [J/kg/K].
    
    zmax_hmix : float, default = 3000
        Maximum altitude for the computing of theta_v_mix.
        Default hmix value if not found. 
    
    threshold_hmix : float, default = 0.2
        Threshold to detect hmix (cf Touzé-Peffier et al. 2022).

    zmax_hcp : float, default = 0
        if hcp not found, default to this value.

    gust_by_convergence : bool, default True
        If True detect gust by threshold on absolute
        value of horizontal advection of θv mass-weighted 
        average in the mixed layer and by a threshold on convergence.
        If False revert to threshold on horizontal advection 
        of θv mass-weighted average in the mixed layer
        (cf Rochetin et al. 2021).

    hadv_thtv_mix_threshold : float, default = -1e-3
        Threshold to detect gust as h_adv < h_adv_threshold
        (cf Rochetin et al. 2021).

    divUV_mix_threshold : float, default = 0
        Threshold to detect gust as divUV < divUV_mix_threshold.
    
    gust_percentile : float, default = 0.25,
        Percentile on theta_v_mix distribution inside GUST region to 
        detect cold pools.

    cp_hmix_threshold : float, default = 400,
        Threshold on hmix to detect cold pool
        by the "simple" method which is sensitive to
        domain size [m].
        Mandatory if method_advanced is set to False.

    method_advanced : bool, default True
        False to detect cold pools by a threshold on hmix
        (sensitive to cold pool size/domain size).
        True to detect cold pools by a more robust
        method based on gust fronts distribution of theta_v_mix.

    merge : bool, default False
        Set to True to merge adjacent objects.
        
    periodic : bool, default False
        Set to True if periodic array.
    
    edge : bool, default False
        False if x/y are cell centers (edges inferred by midpoints)
        True  if x/y are cell edges (no approximation)

    interpolate : bool, default = True
        Set to True to interpolate vertical values as hmix, theta_v_mix.
    
    filter_hcp : bool, default = True
        Set to True to filter DENS by keeping only those which 
        dstrat > dmix on average.
    
    verbose : bool, default True
        If True print details.

    Returns
    -------
    ds : xr.Dataset
        Dataset containing all variables.
    """
    start_time = timeit.time()

    rho = _density(
        T = T, 
        P = P, 
        Rd = Rd, 
        verbose = verbose
        )
    theta =  _potential_temperature(
        T = T, 
        P = P, 
        P0 = P0, 
        Rd = Rd, 
        Cp = Cp, 
        verbose = verbose
        )
    theta_v = _virtual_potential_temperature(
        QV = QV,
        theta = theta,
        verbose = verbose
        )
    theta_v_tilde = _theta_v_tilde(
        dim_z = dim_z,
        rho = rho,
        theta_v = theta_v,
        zmax = zmax_hmix,
        verbose = verbose
        )
    hmix = _hmix(
        dim_z = dim_z,
        theta_v = theta_v,
        theta_v_tilde = theta_v_tilde,
        threshold_hmix = threshold_hmix,
        zmax = zmax_hmix, 
        interpolate = interpolate,
        verbose=verbose
        )
    Umix, Vmix = _UV_mix(
        dim_z = dim_z, 
        U = U_anomaly if U_anomaly is not None else U,
        V = V, 
        rho = rho, 
        hmix = hmix, 
        interpolate = interpolate,
        verbose = verbose
        )
    U_at_hmix, V_at_hmix = _UV_at_hmix(
        dim_z = dim_z,
        hmix = hmix,
        U = U_anomaly if U_anomaly is not None else U,
        V = V,
        interpolate = interpolate,
        verbose = verbose
    )
    theta_v_mix = _theta_v_mix(
        dim_z = dim_z,
        hmix = hmix,
        theta_v_tilde = theta_v_tilde, 
        interpolate = interpolate,
        verbose = verbose
    )
    h_adv = _hadv_thtv_mix(
        dim_x = dim_x,
        dim_y = dim_y,
        Umix = Umix,
        Vmix = Vmix,
        theta_v_mix = theta_v_mix,
        periodic = periodic, 
        test = False,
        verbose = verbose
    )
    divUV, divUV_mix = _divUV_mix(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        U = U,
        V = V,
        rho = rho,
        hmix = hmix,
        interpolate = interpolate,
        verbose = verbose,
    )
    (GUST, nGUST, dGUST,sGUSTtot, sGUSTavg, sGUSTstd) = _GUST(
        dim_x = dim_x,
        dim_y = dim_y,
        hadv_thtv_mix = h_adv,
        hadv_thtv_mix_threshold = hadv_thtv_mix_threshold,
        divUV_mix = divUV_mix if gust_by_convergence else None,
        divUV_mix_threshold = divUV_mix_threshold if gust_by_convergence else None,
        merge = merge,
        periodic = periodic,
        edge = edge,
        verbose = verbose,
        plot = plot,
    )
    ENV = _ENV(
        dim_x = dim_x,
        dim_y = dim_y,
        GUST = GUST,
        theta_v_mix = theta_v_mix,
        gust_percentile = gust_percentile, 
        verbose = verbose
    )
    (COLD, nCOLD, dCOLD, sCOLDtot,sCOLDavg, sCOLDstd) = _COLD(
        dim_x = dim_x,
        dim_y = dim_y,
        method_advanced = method_advanced,
        hmix = hmix,
        hmix_threshold = cp_hmix_threshold,
        GUST = GUST,
        theta_v_mix = theta_v_mix,
        gust_percentile = gust_percentile,
        periodic = periodic,
        edge = edge,
        verbose = verbose,
    )
    hcp = _hcp(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        hmix = hmix,
        theta_v = theta_v,
        theta_v_mix = theta_v_mix, 
        ENV = ENV,
        COLD = COLD,
        zmax = zmax_hcp,
        interpolate = interpolate,
        verbose = verbose
    )
    (DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd) = _DENS(
        dim_x = dim_x,
        dim_y = dim_y,
        GUST = GUST,
        COLD = COLD,
        hmix = hmix,
        hcp = hcp, 
        filter_hcp = filter_hcp,
        periodic = periodic,
        edge = edge,
        verbose = verbose,
    )
    OUT = _OUT(
        dim_x = dim_x,
        dim_y = dim_y,
        GUST = GUST,
        theta_v_mix = theta_v_mix,
        verbose = verbose
    )

    dstrat = (hcp - hmix)
    dstrat.attrs = {"long_name": "Stratified layer depth", "units" : "m"}
    dstrat = dstrat.rename("dstrat")
    
    dataset = xr.merge([
        rho, theta, theta_v, theta_v_tilde, hmix, Umix, Vmix, 
        U_at_hmix, V_at_hmix, theta_v_mix, h_adv, divUV, divUV_mix,
        GUST, nGUST, dGUST, sGUSTtot, sGUSTavg, sGUSTstd,
        ENV, COLD, nCOLD, dCOLD, sCOLDtot, sCOLDavg, sCOLDstd,
        hcp, dstrat, OUT,DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd
        ], join="outer")
    
    end_time = timeit.time()
    print(f"Total time: ({end_time - start_time:.2f}s)")
    
    return dataset


def _launch_algorithm_alltimes(
    dim_x: str,
    dim_y: str,
    dim_z: str,
    dim_time: str,
    T: xr.DataArray,
    P: xr.DataArray,
    U: xr.DataArray,
    V: xr.DataArray,
    QV: xr.DataArray,
    U_anomaly: xr.DataArray | None = None,
    P0: float | None = 1e5,
    Rd: float | None = 287,
    Cp: float | None = 1006,
    zmax_hmix: float | None = 5e3,
    threshold_hmix: float | None = 0.2,
    zmax_hcp: float | None = 0,
    gust_by_convergence: bool = False,
    hadv_thtv_mix_threshold: float = -1e-3,
    divUV_mix_threshold: float = -2e-3,
    gust_percentile: float | None = 0.25,
    cp_hmix_threshold: float | None = 400,
    method_advanced: bool | None = True,
    merge: bool | None = True,
    periodic: bool | None = False,
    edge: bool | None = False,
    interpolate: bool | None = True,
    filter_hcp: bool | None = True,
    verbose: bool | None = True,
    progress_bar: bool | None = True
    ):
    """
    Launches cold pool detection algorithm for all timesteps.
    Saves all variables in a dataset.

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
    
    T : xr.DataArray
        Temperature [K].
    
    P : xr.DataArray
        Pressure [Pa].
    
    U : xr.DataArray
        X wind component [m/s].

    V : xr.DataArray
        Y wind component [m/s].

    QV : xr.DataArray
        Water vapor mixing ratio [kg/kg].
    
    U_anomaly : xr.DataArray, optional
        X wind component [m/s] offset by the forced
        wind shear profile. For the DENS detection method
        if the wind is forced it can lead to errors, this
        input makes it possible to work in that case. The
        detection method will use this wind field instead of U
        if given.

    P0 : float, default 1e5
        Standard pressure [Pa]
    
    Rd : float, default = 289
        Dry air constant [J/K].

    Cp : float, default = 1006
        Dry air specific heat capacity [J/kg/K].

    zmax_hmix : float, default = 3000
        Maximum altitude for the computing of theta_v_mix.
        Default hmix value if not found. 
    
    threshold_hmix : float, default = 0.2
        Threshold to detect hmix (cf Touzé-Peffier et al. 2022).

    zmax_hcp : float, default = 0
        if hcp not found, default to this value.

    gust_by_convergence : bool, default True
        If True detect gust by threshold on absolute
        value of horizontal advection of θv mass-weighted 
        average in the mixed layer and by a threshold on convergence.
        If False revert to threshold on horizontal advection 
        of θv mass-weighted average in the mixed layer
        (cf Rochetin et al. 2021).

    hadv_thtv_mix_threshold : float, default = -1e-3
        Threshold to detect gust as h_adv < h_adv_threshold
        (cf Rochetin et al. 2021).

    divUV_mix_threshold : float, default = 0
        Threshold to detect gust as divUV < divUV_mix_threshold.
    
    gust_percentile : float, default = 0.25,
        Percentile on theta_v_mix distribution inside GUST 
        region to detect cold pools.                 
    
    cp_hmix_threshold : float, default = 400,
        Threshold on hmix to detect cold pool
        by the "simple" method which is sensitive to
        domain size [m].
        Mandatory if method_advanced is set to False.

    method_advanced : bool, default True
        False to detect cold pools by a threshold on hmix
        (sensitive to cold pool size/domain size).
        True to detect cold pools by a more robust
        method based on gust fronts distribution of theta_v_mix.

    merge : bool, default False
        Set to True to merge adjacent objects.
        
    periodic : bool, default False
        Set to True if periodic array.
    
    edge : bool, default False
        False if x/y are cell centers (edges inferred by midpoints)
        True  if x/y are cell edges (no approximation)

    interpolate : bool, default = True
        Set to True to interpolate vertical values as hmix, theta_v_mix.
    
    filter_hcp : bool, default = True
        Set to True to filter DENS by keeping only those which 
        dstrat > dmix on average.
    
    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.

    Returns
    -------
    ds : xr.Dataset
        Dataset containing all variables.
    """
    start_time = timeit.time()

    rho = _density(
        T = T,
        P = P,
        Rd = Rd,
        verbose = verbose
    )
    theta =  _potential_temperature(
        T = T,
        P = P,
        P0 = P0,
        Rd = Rd,
        Cp = Cp,
        verbose = verbose
    )
    theta_v = _virtual_potential_temperature(
        QV = QV,
        theta = theta,
        verbose = verbose
    )
    theta_v_tilde = _theta_v_tilde(
        dim_z = dim_z,
        rho = rho,
        theta_v = theta_v, 
        zmax = zmax_hmix,
        verbose = verbose
    )
    hmix = _hmix_alltimes(
        dim_x = dim_x, 
        dim_y = dim_y, 
        dim_z = dim_z, 
        dim_time = dim_time, 
        theta_v = theta_v, 
        theta_v_tilde = theta_v_tilde, 
        threshold_hmix=threshold_hmix, 
        zmax = zmax_hmix, 
        interpolate = interpolate, 
        verbose = verbose, 
        progress_bar = progress_bar
    )
    U_at_hmix, V_at_hmix = _UV_at_hmix_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time,
        hmix = hmix,
        U = U_anomaly if (U_anomaly is not None and not gust_by_convergence) else U,
        V = V,
        interpolate = interpolate,
        verbose = verbose,
        progress_bar = progress_bar
    )
    Umix, Vmix = _UV_mix_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time, 
        U=U_anomaly if (U_anomaly is not None and not gust_by_convergence) else U,
        V = V,
        rho = rho,
        hmix = hmix, 
        interpolate = interpolate,
        verbose = verbose,
        progress_bar = progress_bar
    )
    theta_v_mix = _theta_v_mix_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time,
        hmix = hmix,
        theta_v_tilde = theta_v_tilde, 
        interpolate = interpolate,
        verbose = verbose,
        progress_bar = progress_bar
    )
    h_adv = _hadv_thtv_mix_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_time = dim_time,
        Umix = Umix,
        Vmix = Vmix,
        theta_v_mix = theta_v_mix,
        periodic = periodic,
        verbose = verbose,
        progress_bar = progress_bar
    )
    divUV, divUV_mix = _divUV_mix_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time,
        U = U,
        V = V,
        rho = rho,
        hmix = hmix,
        interpolate = interpolate,
        verbose = verbose,
        progress_bar = progress_bar,
    )
    (GUST, nGUST, dGUST, sGUSTtot, sGUSTavg, sGUSTstd) = _GUST_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_time = dim_time,
        hadv_thtv_mix = h_adv,
        hadv_thtv_mix_threshold = hadv_thtv_mix_threshold,
        divUV_mix = divUV_mix if gust_by_convergence else None,
        divUV_mix_threshold = divUV_mix_threshold if gust_by_convergence else None,
        merge = merge,
        periodic = periodic,
        edge = edge,
        verbose = verbose,
        progress_bar = progress_bar
    )
    ENV = _ENV_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_time = dim_time,
        theta_v_mix = theta_v_mix,
        GUST = GUST, 
        gust_percentile = gust_percentile,
        verbose = verbose, 
        progress_bar = progress_bar
    )
    (COLD, nCOLD, dCOLD, sCOLDtot, sCOLDavg, sCOLDstd) = _COLD_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_time = dim_time,
        method_advanced = method_advanced,
        hmix = hmix,
        hmix_threshold = cp_hmix_threshold,
        theta_v_mix = theta_v_mix,
        GUST = GUST,
        gust_percentile = gust_percentile,
        periodic = periodic,
        edge = edge,
        verbose = verbose,
        progress_bar = progress_bar
    )
    hcp = _hcp_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time,
        hmix = hmix,
        theta_v = theta_v,
        theta_v_mix = theta_v_mix, 
        ENV = ENV,
        COLD = COLD,
        zmax = zmax_hcp,
        interpolate = interpolate,
        verbose = verbose,
        progress_bar = progress_bar
    )
    (dstrat, DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd) = _DENS_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_time = dim_time,
        theta_v_mix = theta_v_mix,
        GUST = GUST,
        COLD = COLD,
        hmix = hmix,
        hcp = hcp,
        filter_hcp = filter_hcp,
        periodic = periodic,
        edge = edge,
        verbose = verbose,
        progress_bar = progress_bar
    )
    OUT = _OUT_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_time = dim_time, 
        theta_v_mix = theta_v_mix,
        GUST = GUST, 
        verbose = verbose,
        progress_bar = progress_bar
    )
    dataset = xr.merge([rho, theta, theta_v, theta_v_tilde, hmix, Umix, 
                        Vmix, U_at_hmix, V_at_hmix, theta_v_mix, h_adv,
                        divUV, divUV_mix, 
                        GUST, nGUST, dGUST, sGUSTtot, sGUSTavg, sGUSTstd,
                        COLD, nCOLD, dCOLD, sCOLDtot, sCOLDavg, sCOLDstd,
                        DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd,
                        OUT, ENV, hcp, dstrat],
                        join="outer")
    
    end_time = timeit.time()
    print(f"Total time: ({end_time - start_time:.2f}s)")
    return dataset


def _fields(
    dim_x: str,
    dim_y: str,
    dim_z: str,
    P: xr.DataArray,
    U: xr.DataArray,
    V: xr.DataArray,
    W: xr.DataArray,
    rho: xr.DataArray,
    theta_v: xr.DataArray,
    hmix: xr.DataArray,
    hcp: xr.DataArray,
    GUST: xr.DataArray,
    DENS: xr.DataArray,
    g : float = 9.81,
    kstar: float = 1,
    kenv: float = 1,
    ksteer: float = 1,
    Pmin_steer: float = 60000,
    Pmax_steer: float = 90000,
    interpolate: bool = True,
    verbose: bool = True
    ):
    """
    Compute fields linked to cold pool detection.
    Saves all variables in a dataset.

    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    dim_z : str
        Name of the z dimension.
    
    P : xr.DataArray, shape(z, y, x)
        Pressure [Pa].
    
    U : xr.DataArray, shape(z, y, x)
        X wind component [m/s].

    V : xr.DataArray, shape(z, y, x)
        Y wind component [m/s].

    W : xr.DataArray, shape(z, y, x)
        Z wind component [m/s].

    rho : xr.DataArray, shape (z, y, x)
        Density [kg/m3].

    theta_v : xr.DataArray, shape(z, y, x)
        Virtual potential temperature [K].

    hmix : xr.DataArray, shape (y, x)
        Mixed layer height [m].

    hcp : xr.DataArray, shape(y, x)
        Altitude [m] where the virtual potential temperature 
        "theta_v" in cold pools is equal to the virtual potential 
        temperature mass-weighted average in the environment 
        mixed layer "theta_v_env_mix".

    GUST : xr.DataArray, shape(y, x)
        Gust front mask, can be labeled or not.

    DENS : xr.DataArray, shape(y, x)
        Density currents mask, can be labeled or not.

    g : float, default = 9.81
        Gravitationnal constant [m/s2].

    kstar : float, default = 0.6
        Cstar constant.

    kenv : float, default = 0.7, between 0 and 1
        Imported momentum from environment speed factor, 
        from Parker 1996.
    
    ksteer : float, default = 0.65, between 0 and 1
        Imported momentum from steering speed factor, 
        from Pantillon et al. 2015.
    
    Pmin_steer : float, default 60000
        Steering level upper pressure boundary [Pa].
        
    Pmax_steer : float, default 90000
        Steering level lower pressure boundary [Pa].

    interpolate : bool, default = True
        Set to True to interpolate vertical values as hmix, theta_v_mix.
    
    verbose : bool, default True
        If True print details.

    Returns
    -------
    ds : xr.Dataset
        Dataset containing all variables.
    """
    start_time = timeit.time()
    WAPE = _WAPE(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        theta_v = theta_v,
        DENS = DENS,
        hcp = hcp.mean(dim=[dim_y, dim_x]),
        g = g,
        interpolate = interpolate,
        verbose = verbose
    )
    Cstar = _Cstar(
        WAPE = WAPE,
        kstar = kstar,
        verbose = verbose
    )
    CDENS = _CDENS( 
        U = U.isel({dim_z: 0}),
        V = V.isel({dim_z: 0}),
        DENS = DENS,
        GUST = GUST,
        verbose = verbose
    )
    Uscl, Vscl = _UVscl(
        dim_x = dim_x, 
        dim_y = dim_y, 
        dim_z = dim_z,
        U = U,
        V = V,
        hcp = hcp, 
        DENS = DENS, 
        verbose = verbose
    )
    Usteer, Vsteer = _UVsteer(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        P = P,
        U = U,
        V = V,
        Pmin = Pmin_steer,
        Pmax = Pmax_steer,
        verbose = verbose
    )
    Ucp, Vcp = _UVcp(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        U = U,
        V = V,
        Cstar = Cstar,
        Usteer = Usteer,
        Vsteer = Vsteer,
        ksteer = ksteer,
        verbose = verbose
    )
    Upropa, Vpropa = _UVpropa(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        U = U,
        V = V,
        Ucp = Ucp,
        Vcp = Vcp,
        Uscl = Uscl.mean(dim=[dim_x, dim_y]),
        Vscl = Vscl.mean(dim=[dim_x, dim_y]),
        kenv = kenv,
        verbose = verbose
    )
    WGUSTmean, WGUSTmax = _WGUST(
        dim_z = dim_z,
        W = W,
        hcp = hcp,
        DENS = DENS,
        GUST = GUST,
        verbose = verbose
    )
    Wlift, dgust = _Wlift(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        U = U,
        V = V,
        GUST = GUST,
        hcp = hcp.mean([dim_x, dim_y]),
        Cstar = Cstar,
        Uscl = Uscl.mean([dim_x, dim_y]),
        Vscl = Vscl.mean([dim_x, dim_y]),
        Usteer = Usteer,
        Vsteer = Vsteer,
        kenv = kenv,
        ksteer = ksteer,
        verbose = verbose
    )
    dataset = xr.merge([
        WAPE, Cstar, CDENS, Uscl, Vscl, 
        Usteer, Vsteer, Ucp, Vcp, Upropa, Vpropa, 
        WGUSTmean, WGUSTmax, Wlift, dgust
        ], join="outer")
    
    end_time = timeit.time()
    print(f"Total time: ({end_time - start_time:.2f}s)")

    return dataset


def _fields_alltimes(
    dim_x: str,
    dim_y: str,
    dim_z: str,
    dim_time: str,
    P: xr.DataArray,
    U: xr.DataArray,
    V: xr.DataArray,
    W: xr.DataArray,
    rho: xr.DataArray,
    theta_v: xr.DataArray,
    hmix: xr.DataArray,
    hcp: xr.DataArray,
    GUST: xr.DataArray,
    DENS: xr.DataArray,
    g: float = 9.81,
    kstar: float = 1,
    kenv: float = 1,
    ksteer: float = 1,
    Pmin_steer : float = 60000,
    Pmax_steer: float = 90000,
    interpolate: bool = True,
    verbose: bool = True,
    progress_bar: bool = True
    ):
    """
    Compute fields linked to cold pool detection.
    Saves all variables in a dataset.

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
    
    P : xr.DataArray, shape(time, z, y, x)
        Pressure [Pa].
    
    U : xr.DataArray, shape(time, z, y, x)
        X wind component [m/s].

    V : xr.DataArray, shape(time, z, y, x)
        Y wind component [m/s].

    W : xr.DataArray, shape(time, z, y, x)
        Z wind component [m/s].

    rho : xr.DataArray, shape (time, z, y, x)
        Density [kg/m3].

    theta_v : xr.DataArray, shape(time, z, y, x)
        Virtual potential temperature [K].

    hmix : xr.DataArray, shape (time, y, x)
        Mixed layer height [m].

    hcp : xr.DataArray, shape(time, y, x)
        Altitude [m] where the virtual potential temperature 
        "theta_v" in cold pools is equal to the virtual potential 
        temperature mass-weighted average in the environment 
        mixed layer "theta_v_env_mix".
        
    GUST : xr.DataArray, shape(time, y, x)
        Gust front mask, can be labeled or not.

    DENS : xr.DataArray, shape(time, y, x)
        Density currents mask, can be labeled or not.

    theta_v : xr.DataArray, shape(time, z, y, x)
        Virtual potential temperature [K].

    hcp : xr.DataArray, shape(time, y, x)
        Altitude [m] where the virtual potential temperature 
        "theta_v" in cold pools is equal to the virtual potential 
        temperature mass-weighted average in the environment 
        mixed layer "theta_v_env_mix".

    g : float, default = 9.81
        Gravitationnal constant [m/s2].

    kstar : float, default = 0.6
        Cstar constant.

    kenv : float, default = 0.7, between 0 and 1
        Imported momentum from environment speed factor, 
        from Parker 1996.
    
    ksteer : float, default = 0.65, between 0 and 1
        Imported momentum from steering speed factor, 
        from Pantillon et al. 2015.
    
    Pmin_steer : float, default 60000
        Steering level upper pressure boundary [Pa].
        
    Pmax_steer : float, default 90000
        Steering level lower pressure boundary [Pa].

    interpolate : bool, default = True
        Set to True to interpolate vertical values as hmix, theta_v_mix.
    
    verbose : bool, default True
        If True print details.

    progress_bar : bool, default True
        If True and verbose True print progress_bar.

    Returns
    -------
    ds : xr.Dataset
        Dataset containing all variables.
    """
    start_time = timeit.time()
    WAPE = _WAPE_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time,
        theta_v = theta_v,
        DENS = DENS,
        hcp = hcp.mean(dim=[dim_y, dim_x]),
        g = g,
        interpolate = interpolate,
        verbose = verbose,
        progress_bar = progress_bar,
    )
    Cstar = _Cstar_alltimes(
        dim_time = dim_time,
        WAPE = WAPE,
        kstar = kstar, 
        verbose = verbose,
        progress_bar = progress_bar,
    )
    Uscl, Vscl = _UVscl_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time, 
        U = U,
        V = V,
        hcp = hcp, 
        DENS = DENS,
        verbose = verbose,
        progress_bar = progress_bar,
    )
    Usteer, Vsteer = _UVsteer_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time,
        P = P,
        U = U,
        V = V,
        Pmin = Pmin_steer,
        Pmax = Pmax_steer,
        verbose = verbose,
        progress_bar = progress_bar,
    )
    Ucp, Vcp = _UVcp_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time,
        U = U,
        V = V,
        Cstar = Cstar,
        Usteer = Usteer,
        Vsteer = Vsteer,
        ksteer = ksteer,
        verbose = verbose,
        progress_bar = progress_bar,
    )
    Upropa, Vpropa = _UVpropa_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time,
        U = U,
        V = V,
        Ucp = Ucp,
        Vcp = Vcp,
        Uscl = Uscl.mean(dim=[dim_x, dim_y]),
        Vscl = Vscl.mean(dim=[dim_x, dim_y]),
        kenv = kenv,
        verbose = verbose,
        progress_bar = progress_bar,
    )
    CDENS = _CDENS_alltimes(
        dim_time = dim_time,
        U = U.isel({dim_z: 0}),
        V = V.isel({dim_z:0}),
        DENS = DENS,
        GUST = GUST, 
        verbose = verbose,
        progress_bar = progress_bar,
    )
    WGUSTmean, WGUSTmax = _WGUST_alltimes(
        dim_time = dim_time,
        dim_z = dim_z,
        W = W,
        hcp = hcp,
        DENS = DENS,
        GUST = GUST,
        verbose = verbose,
        progress_bar = progress_bar,
    )
    Wlift, dgust = _Wlift_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time,
        U = U,
        V = V,
        GUST = GUST,
        hcp = hcp.mean([dim_x, dim_y]),
        Cstar = Cstar,
        Uscl = Uscl.mean([dim_x, dim_y]),
        Vscl = Vscl.mean([dim_x, dim_y]),
        Usteer = Usteer,
        Vsteer = Vsteer,
        kenv = kenv,
        ksteer = ksteer,
        verbose = verbose,
        progress_bar = progress_bar,
    )
    dataset = xr.merge([
        WAPE, Cstar, CDENS, Uscl, Vscl, 
        Usteer, Vsteer, Ucp, Vcp, Upropa, Vpropa, 
        WGUSTmean, WGUSTmax, Wlift, dgust
        ], join="outer")
    
    return dataset
