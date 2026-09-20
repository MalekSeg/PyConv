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
def density(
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
        util.check_dataarray(T, "T")
        util.check_dataarray(P, "P")
        util.check_positive(Rd, "Rd")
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
            print(f"density failed\n{traceback.format_exc()}")
            return
        

def potential_temperature(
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
    util.check_dataarray(T, "T")
    util.check_dataarray(P, "P")
    util.check_positive(P0, "P0")
    util.check_positive(Rd, "Rd")
    util.check_positive(Cp, "Cp")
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
        print(f"potential_temperature failed\n{traceback.format_exc()}")
        return


def virtual_potential_temperature(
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
    util.check_dataarray(QV, "QV")
    util.check_dataarray(theta, "theta")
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
        print(f"virtual_potential_temperature failed\n{traceback.format_exc()}")
        return


def theta_v_tilde(
        dim_z: str, 
        rho: xr.DataArray, 
        theta_v: xr.DataArray, 
        zmax: float = 3e3, 
        zgrid_position: str = "midpoint",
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
    
    zgrid_position : str, default "midpoint"
        "midpoint" if z represents cell centers; "edge" if z represents cell interfaces.

    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    theta_v_tilde : xr.DataArray, shape(z, y, x)
        Virtual potential temperature mass-weighted average
    """
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(rho, "rho", required_dims=[dim_z])
    util.check_dataarray(theta_v, "theta_v", required_dims=[dim_z])
    util.check_positive(zmax, "zmax")
    util.check_option(zgrid_position, ["midpoint", "edge"], "zgrid_position")
    try:
        if verbose:
            start_time = timeit.time()
            print("Virtual potential temperature mass weigthed average...", end="\r")
        
        z = rho[dim_z]
        dz = util.dz(z, zgrid_position=zgrid_position)

        # Clamp zmax to the actual z range
        zmax = min(zmax, float(z[-1].values)) # In case zmax > z.max()

        # We only compute between z0 and zmax to save computing time
        zmax_i = util.find_nearest_index(z, zmax, dim=dim_z)
        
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
        print(f"theta_v_tilde failed\n{traceback.format_exc()}")
        return      


def hmix_interpolate(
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
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(theta_v, "theta_v", required_dims=[dim_z])
    util.check_dataarray(threshold_theta_v, "threshold_theta_v")
    util.check_positive(zmax, "zmax")
    try:
        z = theta_v[dim_z]

        # Clamp zmax to actual z range so fallback stays within 
        # bounds for interp_z2D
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
        print(f"hmix_interpolate failed\n{traceback.format_exc()}")
        return


def hmix(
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
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(theta_v, "theta_v", required_dims=[dim_z])
    util.check_dataarray(theta_v_tilde, "theta_v_tilde")
    util.check_positive(zmax, "zmax")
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
            
            hmix = hmix_interpolate(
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
        print(f"hmix failed\n{traceback.format_exc()}")
        return
    

def hmix_alltimes(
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
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"), (dim_time, "dim_time"))
    util.check_dataarray(theta_v, "theta_v", required_dims=[dim_time, dim_z])
    util.check_dataarray(theta_v_tilde, "theta_v_tilde", required_dims=[dim_time])
    util.check_positive(zmax, "zmax")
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
        
        hmix_da = xr.DataArray(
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
            hmix_da[{dim_time: t}] = hmix(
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
            
        return hmix_da
    except Exception:
        print(f"hmix_alltimes failed\n{traceback.format_exc()}")
        return


def interp_z1D(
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
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(variable, "variable", required_dims=[dim_z])
    util.check_type(z_interp, (int, float, np.number), "z_interp")
    try:
        z = variable[dim_z]

        z_min = min(float(z[0].values), float(z[-1].values))
        z_max = max(float(z[0].values), float(z[-1].values))
        z_interp = float(np.clip(z_interp, z_min, z_max))
        
        # Find [zlower; zupper] indexes around z_interp
        is_ascending = bool(float(z[-1].values) >= float(z[0].values))
        if is_ascending:
            z_index_upper = int((z >= z_interp).argmax(dim=dim_z).item())  # First z >= z_interp
        else:
            z_index_upper = int((z <= z_interp).argmax(dim=dim_z).item())  # First z <= z_interp
        if z_index_upper == 0:
            return variable.isel({dim_z: 0})
        z_index_lower = z_index_upper - 1  # First lower z 
        
        # Select variable and z values corresponding
        z_upper = z.isel({dim_z: z_index_upper})
        z_lower = z.isel({dim_z: z_index_lower})
        var_upper = variable.isel({dim_z: z_index_upper})
        var_lower = variable.isel({dim_z: z_index_lower})
        
        denom = (z_upper - z_lower)
        if denom == 0:
            return var_upper
        # Linear interpolation: var_interp = var_low + (z_interp - z1) * (var_up - var_low) / (zup - zlow) 
        interp_var = var_lower + (z_interp - z_lower) * (var_upper - var_lower) / denom
        
        return interp_var
    except Exception:
        print(f"interp_z1D failed\n{traceback.format_exc()}")
        return


def interp_z2D(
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
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(variable, "variable", required_dims=[dim_z])
    util.check_dataarray(z_interp, "z_interp")
    try:
        z = variable[dim_z]

        # Clip z_interp to valid z range (handles cases where hmix = zmax > z[-1])
        z_min = min(float(z[0].values), float(z[-1].values))
        z_max = max(float(z[0].values), float(z[-1].values))
        z_interp = np.clip(z_interp, z_min, z_max)
        
        # Find [zlower; zupper] indexes around z_interp
        is_ascending = bool(float(z[-1].values) >= float(z[0].values))
        if is_ascending:
            z_index_upper = (z >= z_interp).argmax(dim=dim_z)  # First index z >= altitude
        else:
            z_index_upper = (z <= z_interp).argmax(dim=dim_z)  # First index z <= altitude
        z_index_lower = (z_index_upper - 1).clip(min=0)  # First lower z index 
        
        # Select variable and z values corresponding
        z_upper = z.isel({dim_z: z_index_upper})
        z_lower = z.isel({dim_z: z_index_lower})
        var_upper = variable.isel({dim_z: z_index_upper})
        var_lower = variable.isel({dim_z: z_index_lower})
        
        denom = (z_upper - z_lower)
        denom_safe = xr.where(denom == 0, 1.0, denom)
        # Linear interpolation: var_interp = var_low + (z_interp - z1) * (var_up - var_low) / (zup - zlow) 
        interp_var = xr.where(
            z_index_upper == 0,
            var_upper,
            var_lower + (z_interp - z_lower) * (var_upper - var_lower) / denom_safe
        )
        
        return interp_var
    except Exception:
        print(f"interp_z2D failed\n{traceback.format_exc()}")
        return


def differentiate_yx_linear(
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
    util.check_ndarray(variable, "variable", ndim=2)
    util.check_ndarray(y, "y", ndim=1)
    util.check_ndarray(x, "x", ndim=1)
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


def differentiate_yx_periodic_linear(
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
    util.check_ndarray(variable, "variable", ndim=2)
    util.check_ndarray(y, "y", ndim=1)
    util.check_ndarray(x, "x", ndim=1)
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


def UV_at_hmix(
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
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(hmix, "hmix")
    util.check_dataarray(U, "U", required_dims=[dim_z])
    util.check_dataarray(V, "V", required_dims=[dim_z])
    try:
        if verbose:
                start_time = timeit.time()
                print(f"U_at_hmix, V_at_hmix (interpolate {interpolate})...", end="\r")

        z = U[dim_z]
        
        if interpolate:
            U_at_hmix = interp_z2D(dim_z = dim_z, 
                                    variable = U, 
                                    z_interp = hmix)
            V_at_hmix = interp_z2D(dim_z = dim_z,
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
        print(f"UV_at_hmix failed\n{traceback.format_exc()}")
        return None, None
    

def UV_at_hmix_alltimes(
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
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"), (dim_time, "dim_time"))
    util.check_dataarray(hmix, "hmix", required_dims=[dim_time])
    util.check_dataarray(U, "U", required_dims=[dim_time, dim_z])
    util.check_dataarray(V, "V", required_dims=[dim_time, dim_z])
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
             V_at_hmix[{dim_time: t}]) = UV_at_hmix(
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
        print(f"UV_at_hmix_alltimes failed\n{traceback.format_exc()}")
        return None, None


def UV_mix(
        dim_z: str,
        U: xr.DataArray, 
        V: xr.DataArray, 
        rho: xr.DataArray, 
        hmix: xr.DataArray, 
        interpolate: bool = True, 
        zgrid_position: str = "midpoint",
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
    
    zgrid_position : str, default "midpoint"
        "midpoint" if z represents cell centers; "edge" if z represents cell interfaces.

    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    Umix : xr.DataArray, shape (x,y)
        Mass-weighted average X-wind component between z0 and hmix.
    
    Vmix : xr.DataArray, shape (x,y)
        Mass-weighted average Y-wind component between z0 and hmix.
    """
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(U, "U", required_dims=[dim_z])
    util.check_dataarray(V, "V", required_dims=[dim_z])
    util.check_dataarray(rho, "rho", required_dims=[dim_z])
    util.check_dataarray(hmix, "hmix")
    util.check_option(zgrid_position, ["midpoint", "edge"], "zgrid_position")
    try:
        if verbose:
            start_time = timeit.time()
            print(f"Umix, Vmix (interpolate {interpolate})...", end="\r")
        
        z = U[dim_z]
        dz = util.dz(z, zgrid_position=zgrid_position)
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
            U_at_hmix = interp_z2D(
                dim_z = dim_z,
                variable = U,
                z_interp = hmix
            )
            V_at_hmix = interp_z2D(
                dim_z = dim_z,
                variable = V,
                z_interp = hmix
            )
            rho_at_hmix = interp_z2D(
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
        print(f"UV_mix failed\n{traceback.format_exc()}")
        return None, None


def UV_mix_alltimes(
        dim_x:str,
        dim_y: str,
        dim_z: str, 
        dim_time: str, 
        U: xr.DataArray, 
        V: xr.DataArray, 
        rho: xr.DataArray, 
        hmix: xr.DataArray, 
        interpolate: bool = True,
        zgrid_position: str = "midpoint",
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
    
    zgrid_position : str, default "midpoint"
        "midpoint" if z represents cell centers; "edge" if z represents cell interfaces.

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
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"), (dim_time, "dim_time"))
    util.check_dataarray(U, "U", required_dims=[dim_time, dim_z])
    util.check_dataarray(V, "V", required_dims=[dim_time, dim_z])
    util.check_dataarray(rho, "rho", required_dims=[dim_time, dim_z])
    util.check_dataarray(hmix, "hmix", required_dims=[dim_time])
    util.check_option(zgrid_position, ["midpoint", "edge"], "zgrid_position")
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
             Vmix[{dim_time: t}]) = UV_mix(
                 dim_z = dim_z, 
                 U = U.isel({dim_time: t}),
                 V = V.isel({dim_time: t}),
                 rho = rho.isel({dim_time: t}),
                 hmix= hmix.isel({dim_time: t}),
                 interpolate=interpolate,
                 zgrid_position=zgrid_position,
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
        print(f"UV_mix_alltimes failed\n{traceback.format_exc()}")
        return None, None


def theta_v_mix(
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
    util.check_dim_names((dim_z, "dim_z"))
    util.check_dataarray(hmix, "hmix")
    util.check_dataarray(theta_v_tilde, "theta_v_tilde", required_dims=[dim_z])
    try:
        if verbose:
            start_time = timeit.time()
            print(f"theta_v_mix (interpolate {interpolate})...", end="\r")

        z = theta_v_tilde[dim_z]
        
        if interpolate:
            theta_v_mix = interp_z2D(dim_z = dim_z, 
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
        print(f"theta_v_mix failed\n{traceback.format_exc()}")
        return
    

def theta_v_mix_alltimes(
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
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"), (dim_time, "dim_time"))
    util.check_dataarray(hmix, "hmix", required_dims=[dim_time])
    util.check_dataarray(theta_v_tilde, "theta_v_tilde", required_dims=[dim_time, dim_z])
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
        
        theta_v_mix_da = xr.DataArray(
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
            theta_v_mix_da[{dim_time: t}] = theta_v_mix(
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
        
        return theta_v_mix_da
    except Exception:
        print(f"theta_v_mix_alltimes failed\n{traceback.format_exc()}")
        return


def hadv_flux_yx_periodic(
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
    util.check_ndarray(theta, "theta", ndim=2)
    util.check_ndarray(U, "U", ndim=2)
    util.check_ndarray(V, "V", ndim=2)
    util.check_ndarray(y, "y", ndim=1)
    util.check_ndarray(x, "x", ndim=1)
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


def hadv_thtv_mix(
        dim_x: str, 
        dim_y: str,
        Umix: xr.DataArray, 
        Vmix: xr.DataArray, 
        theta_v_mix: xr.DataArray, 
        periodic: bool, 
        grid_staggered: bool = True,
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

    grid_staggered : bool, default True
        Set to True if winds are staggered on cell interfaces (C-grid).
    
    test : bool, optional
        If True, returns additional variables for testing/debugging. Default is False.
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    hadv_thtv_mix : xr.DataArray
        Horizontal advection of θv_mix, in K/s.
    """
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"))
    util.check_dataarray(Umix, "Umix", required_dims=[dim_y, dim_x])
    util.check_dataarray(Vmix, "Vmix", required_dims=[dim_y, dim_x])
    util.check_dataarray(theta_v_mix, "theta_v_mix", required_dims=[dim_y, dim_x])
    try:
        if verbose:
            start_time = timeit.time()
            print(f"Horizontal advection of theta_v_mix...", end="\r")

        x = theta_v_mix[dim_x]
        y = theta_v_mix[dim_y]
        
        if grid_staggered:
            if periodic:
                U_center = 0.5 * (Umix + Umix.roll({dim_x: -1}, roll_coords=False))
                V_center = 0.5 * (Vmix + Vmix.roll({dim_y: -1}, roll_coords=False))
            else:
                U_center = 0.5 * (Umix + Umix.shift({dim_x: -1}))
                V_center = 0.5 * (Vmix + Vmix.shift({dim_y: -1}))
                U_center[{dim_x: -1}] = Umix[{dim_x: -1}]
                V_center[{dim_y: -1}] = Vmix[{dim_y: -1}]
        else:
            U_center = Umix
            V_center = Vmix

        if periodic:
            dtht_dy, dtht_dx = differentiate_yx_periodic_linear(
                variable = theta_v_mix.values,
                y = y.values,
                x = x.values
            )
            dtheta_dy = xr.DataArray(dtht_dy, dims=theta_v_mix.dims, coords=theta_v_mix.coords)
            dtheta_dx = xr.DataArray(dtht_dx, dims=theta_v_mix.dims, coords=theta_v_mix.coords)
            hadv_thtv_mix = U_center * dtheta_dx + V_center * dtheta_dy
        else:
            dtheta_dx = theta_v_mix.differentiate(dim_x)
            dtheta_dy = theta_v_mix.differentiate(dim_y)
            hadv_thtv_mix = U_center * dtheta_dx + V_center * dtheta_dy
        
        hadv_thtv_mix.attrs = {
            "long_name": "Horizontal advection of theta_v_mix",
            "units": "K/s",
        }
        hadv_thtv_mix = hadv_thtv_mix.rename("hadv_thtv_mix")
        
        if verbose:
            end_time = timeit.time()
            print(f"Horizontal advection of theta_v_mix... Done "
                  f"\t({end_time - start_time:.2f}s)")
        
        if test:
            return dtheta_dx, dtheta_dy, hadv_thtv_mix
        else:
            return hadv_thtv_mix
    except Exception:
        print(f"hadv_thtv_mix failed\n{traceback.format_exc()}")
        return (None, None, None) if test else None
    

def hadv_thtv_mix_alltimes(
        dim_x: str, 
        dim_y: str, 
        dim_time: str,
        Umix: xr.DataArray, 
        Vmix: xr.DataArray, 
        theta_v_mix: xr.DataArray, 
        periodic: bool,
        grid_staggered: bool = True,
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

    grid_staggered : bool, default True
        Set to True if winds are staggered on cell interfaces (C-grid).
    
    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.
    
    Returns
    -------
    h_adv_theta_v_mix : xr.DataArray, shape (t,x,y)
        Horizontal advection of θv_mix, in K/s.
    """
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_time, "dim_time"))
    util.check_dataarray(Umix, "Umix", required_dims=[dim_time, dim_y, dim_x])
    util.check_dataarray(Vmix, "Vmix", required_dims=[dim_time, dim_y, dim_x])
    util.check_dataarray(theta_v_mix, "theta_v_mix", required_dims=[dim_time, dim_y, dim_x])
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

        hadv_thtv_mix_da = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=float),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "hadv_thtv_mix",
            attrs = {"long_name": "Horizontal advection of theta_v_mix",
                    "units": "K/s"}
        )
        for t in range(len(time)):
            hadv_thtv_mix_da[{dim_time: t}] = hadv_thtv_mix(
                dim_x = dim_x,
                dim_y = dim_y,
                Umix = Umix.isel({dim_time: t}),
                Vmix = Vmix.isel({dim_time: t}),
                theta_v_mix = theta_v_mix.isel({dim_time: t}),
                periodic = periodic,
                grid_staggered = grid_staggered,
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
                
        return hadv_thtv_mix_da
    except Exception:
        print(f"hadv_thtv_mix_alltimes failed\n{traceback.format_exc()}")
        return


def divUV_mix(
    dim_x: str,
    dim_y: str,
    dim_z: str,
    U: xr.DataArray,
    V: xr.DataArray,
    rho: xr.DataArray,
    hmix: xr.DataArray,
    interpolate: bool = True,
    grid_staggered: bool = True,
    zgrid_position: str = "midpoint",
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

    grid_staggered : bool, default True
        Set to True if winds are staggered on cell interfaces (C-grid).

    zgrid_position : str, default "midpoint"
        Vertical grid position ('midpoint' or 'edge').
    
    verbose : bool, default True
        If True print details.

    Returns
    -------
    divUV : xr.DataArray, shape (x,y,z)
        Horizontal wind divergence.

    divUV_mix : xr.DataArray, shape (x,y)
        Mass-weighted average horizontal wind divergence in hmix.
    """
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"))
    util.check_dataarray(U, "U", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(V, "V", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(rho, "rho", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(hmix, "hmix", required_dims=[dim_y, dim_x])
    util.check_option(zgrid_position, ["midpoint", "edge"], "zgrid_position")
    try:
        if verbose:
            start_time = timeit.time()
            print(f"divUV_mix (interpolate {interpolate})...", end="\r")
        
        z = U[dim_z]
        dz = util.dz(z, zgrid_position=zgrid_position)
        dz_3d = dz.broadcast_like(U) # Broadcast to match U dims

        if grid_staggered:
            dx = float(np.abs(U[dim_x][1] - U[dim_x][0]).item())
            dy = float(np.abs(V[dim_y][1] - V[dim_y][0]).item())
            divUV = (U - U.roll({dim_x: 1}, roll_coords=False)) / dx + (V - V.roll({dim_y: 1}, roll_coords=False)) / dy
        else:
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
            divUV_at_hmix = interp_z2D(
                dim_z = dim_z,
                variable = divUV,
                z_interp = hmix
            )
            rho_at_hmix = interp_z2D(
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
        print(f"divUV_mix failed\n{traceback.format_exc()}")
        return None, None


def divUV_mix_alltimes(
        dim_x:str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        U: xr.DataArray,
        V: xr.DataArray,
        rho: xr.DataArray,
        hmix: xr.DataArray,
        interpolate: bool = True,
        grid_staggered: bool = True,
        zgrid_position: str = "midpoint",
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

    grid_staggered : bool, default True
        Set to True if winds are staggered on cell interfaces (C-grid).

    zgrid_position : str, default "midpoint"
        Vertical grid position ('midpoint' or 'edge').
    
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
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"), (dim_time, "dim_time"))
    util.check_dataarray(U, "U", required_dims=[dim_time, dim_z, dim_y, dim_x])
    util.check_dataarray(V, "V", required_dims=[dim_time, dim_z, dim_y, dim_x])
    util.check_dataarray(rho, "rho", required_dims=[dim_time, dim_z, dim_y, dim_x])
    util.check_dataarray(hmix, "hmix", required_dims=[dim_time, dim_y, dim_x])
    util.check_option(zgrid_position, ["midpoint", "edge"], "zgrid_position")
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
        divUV_mix_da = xr.DataArray(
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
             divUV_mix_da[{dim_time: t}]) = divUV_mix(
                dim_x = dim_x,
                dim_y = dim_y,
                dim_z = dim_z,
                U = U.isel({dim_time: t}),
                V = V.isel({dim_time: t}),
                rho = rho.isel({dim_time: t}),
                hmix = hmix.isel({dim_time: t}),
                interpolate = interpolate,
                grid_staggered = grid_staggered,
                zgrid_position = zgrid_position,
                verbose = False,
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
        
        return divUV, divUV_mix_da
    except Exception:
        print(f"divUV_mix_alltimes failed\n{traceback.format_exc()}")
        return None, None


def _empty_gust_result(ref_da, hadv_thtv_mix_threshold=0.0, dim_y="y", dim_x="x"):
    if ref_da is not None and isinstance(ref_da, xr.DataArray):
        empty_data = np.zeros(ref_da.shape, dtype=int)
        empty_dims = ref_da.dims
        empty_coords = ref_da.coords
    else:
        empty_data = np.zeros((0, 0), dtype=int)
        empty_dims = (dim_y, dim_x)
        empty_coords = None
    GUST = xr.DataArray(
        data=empty_data,
        dims=empty_dims,
        coords=empty_coords,
        name="GUST",
        attrs={
            "long_name": "Gusts labeled mask",
            "units": "",
            "hadv_threshold": f"{hadv_thtv_mix_threshold} K/s"
        }
    )
    nGUST = xr.DataArray(data=0, name="nGUST", attrs={"long_name": "Gust fronts number", "units": ""})
    dGUST = xr.DataArray(data=0.0, name="dGUST", attrs={"long_name": "Gust fronts spatial density", "units": "/m2"})
    sGUSTtot = xr.DataArray(data=0.0, name="sGUSTtot", attrs={"long_name": "Total GUST area", "units": "m2"})
    sGUSTavg = xr.DataArray(data=0.0, name="sGUSTavg", attrs={"long_name": "Mean area per GUST", "units": "m2"})
    sGUSTstd = xr.DataArray(data=0.0, name="sGUSTstd", attrs={"long_name": "Standard deviation of area per GUST", "units": "m2"})
    return GUST, nGUST, dGUST, sGUSTtot, sGUSTavg, sGUSTstd


def GUST(
    dim_x                   : str, 
    dim_y                   : str,
    hadv_thtv_mix           : xr.DataArray, 
    hadv_thtv_mix_threshold : float,
    divUV_mix               : xr.DataArray | None = None,
    divUV_mix_threshold     : float | None = None, 
    merge                   : bool | None = True,
    periodic                : bool | None = False,
    xgrid_position          : str = "edge",
    ygrid_position          : str = "edge",
    verbose                 : bool | None = True,
    progress_bar            : bool | None = True,
    plot                    : bool | None = False,
    ):
    """
    Detect gust fronts based on Rochetin et al. (2021) 
    2 options:
    
    - hadv_thtv_mix > hadv_thtv_mix_threshold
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
    
    xgrid_position : str, default "edge"
        Grid position for x ('edge' or 'midpoint').

    ygrid_position : str, default "edge"
        Grid position for y ('edge' or 'midpoint').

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
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"))
    util.check_dataarray(hadv_thtv_mix, "hadv_thtv_mix", required_dims=[dim_y, dim_x])
    if divUV_mix is not None:
        util.check_dataarray(divUV_mix, "divUV_mix", required_dims=[dim_y, dim_x])
    util.check_option(xgrid_position, ["edge", "midpoint"], "xgrid_position")
    util.check_option(ygrid_position, ["edge", "midpoint"], "ygrid_position")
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
            GUST_mask = hadv_thtv_mix > hadv_thtv_mix_threshold

            if plot:
                fig, ax = plt.subplots(1,2,figsize=(25,10))
                ax1, ax2 = ax
                sc1 = ax1.pcolormesh(hadv_thtv_mix, cmap="RdBu_r", vmin=-2e-3, vmax=2e-3)
                # ax1.pcolormesh(np.ma.masked_where(~GUST_mask, GUST_mask), cmap="Greens", vmin=0, vmax=1)
                ax1.pcolormesh(np.ma.masked_where(GUST_mask, np.ones_like(GUST_mask)), 
                cmap="gray", vmin=0, vmax=1, alpha=0.5)
                cbar1 = fig.colorbar(sc1, ax=ax1, label="K/s")
                ax1.set_title(f"advection thtv_mix & > {hadv_thtv_mix_threshold}")
                ax2.pcolormesh(GUST_mask > 0)
                ax2.set_title("GUST")
                fig.tight_layout()
                plt.show()

        # Identify & count gusts
        GUST_labeled, _ = label(GUST_mask.values)
        
        # Merge adjacent objects
        if merge:
            GUST = util.merge_labels(GUST_labeled)
            if periodic:
                GUST = util.merge_labels_periodic(GUST)
        else:
            GUST = GUST_labeled
        
        # xr.DataArray
        GUST = xr.DataArray(
            data = GUST,
            dims = hadv_thtv_mix.dims,
            coords = hadv_thtv_mix.coords,
            name = "GUST",
            attrs = {
                "long_name": "Gusts labeled mask",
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
        cell_area = util.compute_cell_area(x=x, y=y, xgrid_position=xgrid_position, ygrid_position=ygrid_position)
        domain_area = max(float(cell_area.sum()), 1e-12)
        
        dGUST = nGUST / domain_area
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
        print(f"GUST failed\n{traceback.format_exc()}")
        return _empty_gust_result(hadv_thtv_mix, hadv_thtv_mix_threshold=hadv_thtv_mix_threshold, dim_y=dim_y, dim_x=dim_x)


def GUST_alltimes(
    dim_x                   : str, 
    dim_y                   : str, 
    dim_time                : str, 
    hadv_thtv_mix           : xr.DataArray, 
    hadv_thtv_mix_threshold : float,
    divUV_mix               : xr.DataArray | None = None,
    divUV_mix_threshold     : float | None = None, 
    merge                   : bool | None = True,
    periodic                : bool | None = False,
    xgrid_position          : str = "edge",
    ygrid_position          : str = "edge",
    verbose                 : bool | None = True,
    progress_bar            : bool | None = True
    ):
    """
    Detect gust fronts based on Rochetin et al. (2021) 
    2 options:
    
    - hadv_thtv_mix > hadv_thtv_mix_threshold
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
    
    merge : bool, default True
        Set to True to merge adjacent objects.
        
    periodic : bool, default False
        Set to True if periodic array.
    
    xgrid_position : str, default "edge"
        Grid position for x ('edge' or 'midpoint').

    ygrid_position : str, default "edge"
        Grid position for y ('edge' or 'midpoint').
    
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
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_time, "dim_time"))
    util.check_dataarray(hadv_thtv_mix, "hadv_thtv_mix", required_dims=[dim_time, dim_y, dim_x])
    if divUV_mix is not None:
        util.check_dataarray(divUV_mix, "divUV_mix", required_dims=[dim_time, dim_y, dim_x])
    util.check_option(xgrid_position, ["edge", "midpoint"], "xgrid_position")
    util.check_option(ygrid_position, ["edge", "midpoint"], "ygrid_position")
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
        GUST_da = xr.DataArray(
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
            (GUST_da[{dim_time: t}],
            nGUST[{dim_time: t}],
            dGUST[{dim_time: t}],
            sGUSTtot[{dim_time: t}],
            sGUSTavg[{dim_time: t}],
            sGUSTstd[{dim_time: t}]) = GUST(
                dim_x = dim_x,
                dim_y = dim_y,
                hadv_thtv_mix = hadv_thtv_mix.isel({dim_time: t}),
                hadv_thtv_mix_threshold = hadv_thtv_mix_threshold,
                divUV_mix = divUV_mix.isel({dim_time: t}) if divUV_mix is not None else None,
                divUV_mix_threshold = divUV_mix_threshold if divUV_mix is not None else None,
                merge = merge,
                periodic = periodic,
                xgrid_position = xgrid_position,
                ygrid_position = ygrid_position,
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
        
        return GUST_da, nGUST, dGUST, sGUSTtot, sGUSTavg, sGUSTstd
    except Exception:
        print(f"GUST_alltimes failed\n{traceback.format_exc()}")
        return None, None, None, None, None, None


def ENV(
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
    util.check_dim_names([dim_x, dim_y], ["dim_x", "dim_y"])
    util.check_dataarray(theta_v_mix, "theta_v_mix")
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST")
    util.check_range(gust_percentile, "gust_percentile", 0.0, 1.0)
    util.check_type(verbose, "verbose", bool)

    try:
        if verbose:
            start_time = timeit.time()
            print("ENV...", end="\r")

        if (isinstance(GUST, (int, float)) and GUST == 0) or bool((GUST == 0).all()):
            if verbose:
                print("GUST mask is empty, no object to compute (ENV), returns empty mask")
            ref_da = theta_v_mix if isinstance(theta_v_mix, xr.DataArray) else (GUST if isinstance(GUST, xr.DataArray) else None)
            empty_data = np.zeros(ref_da.shape, dtype=bool) if ref_da is not None else np.zeros((0, 0), dtype=bool)
            empty_dims = ref_da.dims if ref_da is not None else (dim_y, dim_x)
            empty_coords = ref_da.coords if ref_da is not None else None
            return xr.DataArray(
                data=empty_data,
                dims=empty_dims,
                coords=empty_coords,
                name="ENV",
                attrs={"long_name": "Environment mask", "units": ""}
            )
        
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
        print(f"ENV failed\n{traceback.format_exc()}")
        ref_da = theta_v_mix if isinstance(theta_v_mix, xr.DataArray) else (GUST if isinstance(GUST, xr.DataArray) else None)
        empty_data = np.zeros(ref_da.shape, dtype=bool) if ref_da is not None else np.zeros((0, 0), dtype=bool)
        empty_dims = ref_da.dims if ref_da is not None else (dim_y, dim_x)
        empty_coords = ref_da.coords if ref_da is not None else None
        return xr.DataArray(
            data=empty_data,
            dims=empty_dims,
            coords=empty_coords,
            name="ENV",
            attrs={"long_name": "Environment mask", "units": ""}
        )
    

def ENV_alltimes(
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
    util.check_dim_names([dim_x, dim_y, dim_time], ["dim_x", "dim_y", "dim_time"])
    util.check_dataarray(theta_v_mix, "theta_v_mix")
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST")
    util.check_range(gust_percentile, "gust_percentile", 0.0, 1.0)
    util.check_type(verbose, "verbose", bool)
    util.check_type(progress_bar, "progress_bar", bool)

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
        
        ENV_da = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=int),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "ENV",
            attrs = {"long_name": "Environment mask", "units":""}
            )
        
        for t in range(len(time)):
            GUST_t = GUST.isel({dim_time: t}) if isinstance(GUST, xr.DataArray) else GUST
            ENV_da[{dim_time: t}] = ENV(
                dim_x = dim_x,
                dim_y = dim_y,
                GUST = GUST_t,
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
        
        return ENV_da
    except Exception:
        print(f"ENV_alltimes failed\n{traceback.format_exc()}")
        return


def _empty_cold_result(ref_da, dim_y="y", dim_x="x"):
    if ref_da is not None and isinstance(ref_da, xr.DataArray):
        empty_data = np.zeros(ref_da.shape, dtype=int)
        empty_dims = ref_da.dims
        empty_coords = ref_da.coords
    else:
        empty_data = np.zeros((0, 0), dtype=int)
        empty_dims = (dim_y, dim_x)
        empty_coords = None
    COLD = xr.DataArray(
        data=empty_data,
        dims=empty_dims,
        coords=empty_coords,
        name="COLD",
        attrs={"long_name": "Cold pools masks", "units": ""}
    )
    nCOLD = xr.DataArray(
        data=0,
        name="nCOLD",
        attrs={"long_name": "Cold pools number", "units": ""}
    )
    dCOLD = xr.DataArray(
        data=0.0,
        name="dCOLD",
        attrs={"long_name": "Cold pools spatial density", "units": "/m2"}
    )
    sCOLDtot = xr.DataArray(
        data=0.0,
        name="sCOLDtot",
        attrs={"long_name": "Total COLD area", "units": "m2"}
    )
    sCOLDavg = xr.DataArray(
        data=0.0,
        name="sCOLDavg",
        attrs={"long_name": "Mean area per COLD", "units": "m2"}
    )
    sCOLDstd = xr.DataArray(
        data=0.0,
        name="sCOLDstd",
        attrs={"long_name": "Standard deviation of area per COLD", "units": "m2"}
    )
    return COLD, nCOLD, dCOLD, sCOLDtot, sCOLDavg, sCOLDstd


def COLD(
        dim_x: str,
        dim_y: str,
        method_advanced: bool = True,
        hmix: xr.DataArray | None = None,
        hmix_threshold: float | None = None,
        GUST: xr.DataArray | None = None,
        theta_v_mix: xr.DataArray | None = None,
        gust_percentile: float = 0.25,
        periodic: bool = False,
        xgrid_position: str = "edge",
        ygrid_position: str = "edge",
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
    
    xgrid_position : str, default "edge"
        Grid position for x ('edge' or 'midpoint').

    ygrid_position : str, default "edge"
        Grid position for y ('edge' or 'midpoint').
    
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
    util.check_dim_names([dim_x, dim_y], ["dim_x", "dim_y"])
    util.check_type(method_advanced, "method_advanced", bool)
    util.check_type(periodic, "periodic", bool)
    util.check_option(xgrid_position, "xgrid_position", ["edge", "midpoint"])
    util.check_option(ygrid_position, "ygrid_position", ["edge", "midpoint"])
    util.check_type(verbose, "verbose", bool)
    if method_advanced:
        if not (isinstance(GUST, (int, float)) and GUST == 0):
            util.check_dataarray(GUST, "GUST")
        util.check_dataarray(theta_v_mix, "theta_v_mix")
        util.check_range(gust_percentile, "gust_percentile", 0.0, 1.0)
    else:
        util.check_dataarray(hmix, "hmix")
        util.check_type(hmix_threshold, "hmix_threshold", (int, float))

    try:
        if verbose:
            start_time = timeit.time()
            print("COLD...", end="\r")

        ref_da = GUST if (GUST is not None and isinstance(GUST, xr.DataArray)) else (theta_v_mix if theta_v_mix is not None else hmix)
        if method_advanced:
            if (isinstance(GUST, (int, float)) and GUST == 0) or bool((GUST == 0).all()):
                if verbose:
                    print("GUST mask is empty, no object to compute (COLD), returns empty cold pool metrics")
                return _empty_cold_result(ref_da, dim_y=dim_y, dim_x=dim_x)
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
        COLD = util.merge_labels(COLD_labeled)

        # Handle periodic boundaries if periodic domain
        if periodic:
            COLD = util.merge_labels_periodic(COLD)
        
        ref_da = GUST if (GUST is not None and isinstance(GUST, xr.DataArray)) else (theta_v_mix if theta_v_mix is not None else hmix)
        # xr.DataArray
        COLD = xr.DataArray(
            data    = COLD,
            dims    = ref_da.dims,
            coords  = ref_da.coords,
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
        cell_area = util.compute_cell_area(x=x, y=y, xgrid_position=xgrid_position, ygrid_position=ygrid_position)
        domain_area = max(float(cell_area.sum()), 1e-12)
        
        dCOLD = nCOLD / domain_area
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
        print(f"COLD failed\n{traceback.format_exc()}")
        ref_da = GUST if (GUST is not None and isinstance(GUST, xr.DataArray)) else (theta_v_mix if theta_v_mix is not None else hmix)
        return _empty_cold_result(ref_da, dim_y=dim_y, dim_x=dim_x)
    

def COLD_alltimes(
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
        xgrid_position: str = "edge",
        ygrid_position: str = "edge",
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
    
    xgrid_position : str, default "edge"
        Grid position for x ('edge' or 'midpoint').

    ygrid_position : str, default "edge"
        Grid position for y ('edge' or 'midpoint').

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
    util.check_dim_names([dim_x, dim_y, dim_time], ["dim_x", "dim_y", "dim_time"])
    util.check_type(method_advanced, "method_advanced", bool)
    util.check_type(periodic, "periodic", bool)
    util.check_option(xgrid_position, "xgrid_position", ["edge", "midpoint"])
    util.check_option(ygrid_position, "ygrid_position", ["edge", "midpoint"])
    util.check_type(verbose, "verbose", bool)
    util.check_type(progress_bar, "progress_bar", bool)
    if method_advanced:
        if not (isinstance(GUST, (int, float)) and GUST == 0):
            util.check_dataarray(GUST, "GUST")
        util.check_dataarray(theta_v_mix, "theta_v_mix")
        util.check_range(gust_percentile, "gust_percentile", 0.0, 1.0)
    else:
        util.check_dataarray(hmix, "hmix")
        util.check_type(hmix_threshold, "hmix_threshold", (int, float))

    try:
        ref_da = theta_v_mix if theta_v_mix is not None else hmix
        x = ref_da[dim_x]
        y = ref_da[dim_y]
        time = ref_da[dim_time]
        
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc="COLD")
            else:
                start_time = timeit.time()
                print("COLD...", end="\r")
                
        # Initializing DataArrays
        COLD_da = xr.DataArray(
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
            attrs = {"long_name": "Cold pools spatial density", "units": "/km2"}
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
            hmix_t = hmix.isel({dim_time: t}) if isinstance(hmix, xr.DataArray) else hmix
            GUST_t = GUST.isel({dim_time: t}) if isinstance(GUST, xr.DataArray) else GUST
            thtv_t = theta_v_mix.isel({dim_time: t}) if isinstance(theta_v_mix, xr.DataArray) else theta_v_mix
            # Get Density current mask & number on current timetep
            (COLD_da[{dim_time: t}], 
            nCOLD[{dim_time: t}],
            dCOLD[{dim_time: t}],
            sCOLDtot[{dim_time: t}],
            sCOLDavg[{dim_time: t}],
            sCOLDstd[{dim_time: t}]) = COLD(
                dim_x = dim_x,
                dim_y = dim_y,
                method_advanced = method_advanced,
                hmix = hmix_t,
                hmix_threshold = hmix_threshold,
                GUST = GUST_t,
                theta_v_mix = thtv_t,
                gust_percentile = gust_percentile,
                periodic = periodic,
                xgrid_position = xgrid_position,
                ygrid_position = ygrid_position,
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
        
        return COLD_da, nCOLD, dCOLD, sCOLDtot, sCOLDavg, sCOLDstd
    except Exception:
        print(f"COLD_alltimes failed\n{traceback.format_exc()}")
        return None, None, None, None, None, None


def hcp_interpolate(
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
    util.check_dim_names([dim_z], ["dim_z"])
    util.check_type(zmax, "zmax", (int, float, xr.DataArray))
    util.check_dataarray(theta_v, "theta_v")
    util.check_type(threshold_theta_v, "threshold_theta_v", (int, float, xr.DataArray))
    if not (isinstance(COLD, (int, float)) and COLD == 0):
        util.check_dataarray(COLD, "COLD")
    util.check_dataarray(hmix, "hmix")
    util.check_type(test, "test", bool)

    try:
        if isinstance(COLD, (int, float)) and COLD == 0:
            COLD = xr.zeros_like(hmix, dtype=bool)
        elif COLD.dtype != bool:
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
        print(f"hcp_interpolate failed\n{traceback.format_exc()}")
        return (None, None, None, None, None, None) if test else None


def hcp(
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
    util.check_dim_names([dim_x, dim_y, dim_z], ["dim_x", "dim_y", "dim_z"])
    util.check_dataarray(hmix, "hmix")
    util.check_dataarray(theta_v, "theta_v")
    util.check_dataarray(theta_v_mix, "theta_v_mix")
    if not (isinstance(ENV, (int, float)) and ENV == 0):
        util.check_dataarray(ENV, "ENV")
    if not (isinstance(COLD, (int, float)) and COLD == 0):
        util.check_dataarray(COLD, "COLD")
    util.check_type(zmax, "zmax", (int, float))
    util.check_type(interpolate, "interpolate", bool)
    util.check_type(verbose, "verbose", bool)

    try:
        z = theta_v[dim_z]
        
        if verbose:
            start_time = timeit.time()
            print(f"hcp (interpolate {interpolate})...", end="\r")

        # Get theta_v_mix (y,x) in the ENV region
        # Assumed to just be ~COLD in case COLD was not
        # Computed by advanced method but only by hmix
        if isinstance(COLD, (int, float)) and COLD == 0:
            COLD_mask = xr.zeros_like(hmix, dtype=bool)
        else:
            COLD_mask = COLD > 0
        ENV_mask = ~COLD_mask
        theta_v_mix_env = theta_v_mix.where(ENV_mask)
        
        # Mean theta_v_mix in the ENV region
        theta_v_mix_env_mean = theta_v_mix_env.mean(dim=[dim_y, dim_x])
        
        if interpolate:
            hcp = hcp_interpolate(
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
            print(f"hcp (interpolate {interpolate})... Done "
                  f"\t({end_time - start_time:.2f}s)")
        
        return hcp.round(2)
    except Exception:
        print(f"hcp failed\n{traceback.format_exc()}")
        ref_da = hmix if isinstance(hmix, xr.DataArray) else (theta_v_mix if isinstance(theta_v_mix, xr.DataArray) else None)
        if ref_da is not None and isinstance(ref_da, xr.DataArray):
            empty_data = np.zeros(ref_da.shape, dtype=float)
            empty_dims = ref_da.dims
            empty_coords = ref_da.coords
        else:
            empty_data = np.zeros((0, 0), dtype=float)
            empty_dims = (dim_y, dim_x)
            empty_coords = None
        return xr.DataArray(
            data=empty_data,
            dims=empty_dims,
            coords=empty_coords,
            name="hcp",
            attrs={"long_name": "DENS upper limit", "units": "m", "interpolated": interpolate}
        )


def hcp_alltimes(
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
    util.check_dim_names([dim_x, dim_y, dim_z, dim_time], ["dim_x", "dim_y", "dim_z", "dim_time"])
    util.check_dataarray(hmix, "hmix")
    util.check_dataarray(theta_v, "theta_v")
    util.check_dataarray(theta_v_mix, "theta_v_mix")
    if not (isinstance(ENV, (int, float)) and ENV == 0):
        util.check_dataarray(ENV, "ENV")
    if not (isinstance(COLD, (int, float)) and COLD == 0):
        util.check_dataarray(COLD, "COLD")
    util.check_type(zmax, "zmax", (int, float))
    util.check_type(interpolate, "interpolate", bool)
    util.check_type(verbose, "verbose", bool)
    util.check_type(progress_bar, "progress_bar", bool)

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

        hcp_da = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=float),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "hcp",
            attrs = {"long_name": f"DENS upper limit (interpolate {interpolate})", 
                     "units":"m"})
        
        for t in range(len(time)):
            ENV_t = ENV.isel({dim_time: t}) if isinstance(ENV, xr.DataArray) else ENV
            COLD_t = COLD.isel({dim_time: t}) if isinstance(COLD, xr.DataArray) else COLD
            hcp_da[{dim_time: t}] = hcp(
                dim_x = dim_x,
                dim_y = dim_y,
                dim_z = dim_z,
                hmix = hmix.isel({dim_time: t}),
                theta_v = theta_v.isel({dim_time: t}),
                theta_v_mix = theta_v_mix.isel({dim_time: t}),
                ENV = ENV_t,
                COLD = COLD_t,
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
        
        return hcp_da
    except Exception:
        print(f"hcp_alltimes failed\n{traceback.format_exc()}")
        return


def _empty_dens_result(ref_da, dim_y="y", dim_x="x"):
    if ref_da is not None and isinstance(ref_da, xr.DataArray):
        empty_data = np.zeros(ref_da.shape, dtype=int)
        empty_dims = ref_da.dims
        empty_coords = ref_da.coords
    else:
        empty_data = np.zeros((0, 0), dtype=int)
        empty_dims = (dim_y, dim_x)
        empty_coords = None
    DENS = xr.DataArray(
        data=empty_data,
        dims=empty_dims,
        coords=empty_coords,
        name="DENS",
        attrs={"long_name": "Density currents labeled mask", "units": ""}
    )
    nDENS = xr.DataArray(
        data=0,
        name="nDENS",
        attrs={"long_name": "Density currents number", "units": ""}
    )
    dDENS = xr.DataArray(
        data=0.0,
        name="dDENS",
        attrs={"long_name": "Density currents spatial density", "units": "/m2"}
    )
    sDENStot = xr.DataArray(
        data=0.0,
        name="sDENStot",
        attrs={"long_name": "Total DENS area", "units": "m2"}
    )
    sDENSavg = xr.DataArray(
        data=0.0,
        name="sDENSavg",
        attrs={"long_name": "Mean area per DENS", "units": "m2"}
    )
    sDENSstd = xr.DataArray(
        data=0.0,
        name="sDENSstd",
        attrs={"long_name": "Standard deviation of area per DENS", "units": "m2"}
    )
    return DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd


def DENS(
        dim_x: str,
        dim_y: str,
        GUST: xr.DataArray,
        COLD: xr.DataArray,
        hmix: xr.DataArray,
        hcp: xr.DataArray,
        filter_hcp: bool = False,
        periodic: bool = False,
        xgrid_position: str = "edge",
        ygrid_position: str = "edge",
        verbose: bool = True
    ):
    """
    Detect density currents in a (periodic or not) (x, y) domain and return labeled labeled mask and count.
    The function identifies density currents (DC) based on overlapping gust and cold pool labeled mask. 
    A density current is formed by the gust fronts that intersect or are adjacent to a cold pool.
    
    Based on Rochetin et al. (2021)
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    GUST : xr.DataArray, shape(y, x)
        Gust front labeled mask.

    COLD : xr.DataArray, shape(y, x)
        Cold pools labeled mask.
    
    hmix : xr.DataArray, shape(y, x)
        Mixed layer height [m].
        Mandatory if filter is set to True.
    
    hcp : xr.DataArray, shape(y, x)
        Altitude [m] where the virtual potential temperature "theta_v" in the cold pool 
        is equal to the virtual potential temperature mass-weighted average 
        in the environment mixed layer "theta_v_env_mix"
        Mandatory if filter is set to True.

    filter_hcp : bool, default False
        If True, filters out density currents where dstrat(mean) < dmix(mean).

    periodic : bool, default False
        Set to True if periodic domain.

    xgrid_position : str, default "edge"
        Grid position for x ('edge' or 'midpoint').

    ygrid_position : str, default "edge"
        Grid position for y ('edge' or 'midpoint').
    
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
    util.check_dim_names([dim_x, dim_y], ["dim_x", "dim_y"])
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST")
    if not (isinstance(COLD, (int, float)) and COLD == 0):
        util.check_dataarray(COLD, "COLD")
    util.check_dataarray(hmix, "hmix")
    if filter_hcp and hcp is not None:
        util.check_dataarray(hcp, "hcp")
    util.check_type(filter_hcp, "filter_hcp", bool)
    util.check_type(periodic, "periodic", bool)
    util.check_option(xgrid_position, "xgrid_position", ["edge", "midpoint"])
    util.check_option(ygrid_position, "ygrid_position", ["edge", "midpoint"])
    util.check_type(verbose, "verbose", bool)

    try:
        if verbose:
            start_time = timeit.time()
            print("DENS...", end="\r")

        ref_da = GUST if (GUST is not None and isinstance(GUST, xr.DataArray)) else (COLD if (COLD is not None and isinstance(COLD, xr.DataArray)) else hmix)
        if (isinstance(COLD, (int, float)) and COLD == 0) or (isinstance(COLD, xr.DataArray) and bool((COLD == 0).all())):
            if verbose:
                print("COLD mask is empty, no object to compute (DENS), returns empty density current metrics")
            return _empty_dens_result(ref_da, dim_y=dim_y, dim_x=dim_x)
        if (isinstance(GUST, (int, float)) and GUST == 0) or (isinstance(GUST, xr.DataArray) and bool((GUST == 0).all())):
            if verbose:
                print("GUST mask is empty, no object to compute (DENS), returns empty density current metrics")
            return _empty_dens_result(ref_da, dim_y=dim_y, dim_x=dim_x)
        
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
        DENS = util.keep_touching_labels(COLD, GUST)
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
        #     DENS = util.merge_labels_periodic(DENS)
        
        # # Merge adjacent objects
        # DENS_labeled_merged = util.merge_labels(DENS)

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
        cell_area = util.compute_cell_area(x=x, y=y, xgrid_position=xgrid_position, ygrid_position=ygrid_position)
        domain_area = max(float(cell_area.sum()), 1e-12)
        
        dDENS = nDENS / domain_area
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
        print(f"DENS failed\n{traceback.format_exc()}")
        ref_da = GUST if (GUST is not None and isinstance(GUST, xr.DataArray)) else (COLD if (COLD is not None and isinstance(COLD, xr.DataArray)) else hmix)
        return _empty_dens_result(ref_da, dim_y=dim_y, dim_x=dim_x)


def DENS_alltimes(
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
        xgrid_position: str = "edge",
        ygrid_position: str = "edge",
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

    xgrid_position : str, default "edge"
        Grid position for x ('edge' or 'midpoint').

    ygrid_position : str, default "edge"
        Grid position for y ('edge' or 'midpoint').

    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar.
    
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
    util.check_dim_names([dim_x, dim_y, dim_time], ["dim_x", "dim_y", "dim_time"])
    util.check_dataarray(theta_v_mix, "theta_v_mix")
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST")
    if not (isinstance(COLD, (int, float)) and COLD == 0):
        util.check_dataarray(COLD, "COLD")
    util.check_dataarray(hmix, "hmix")
    if filter_hcp and hcp is not None:
        util.check_dataarray(hcp, "hcp")
    util.check_type(filter_hcp, "filter_hcp", bool)
    util.check_type(periodic, "periodic", bool)
    util.check_option(xgrid_position, "xgrid_position", ["edge", "midpoint"])
    util.check_option(ygrid_position, "ygrid_position", ["edge", "midpoint"])
    util.check_type(verbose, "verbose", bool)
    util.check_type(progress_bar, "progress_bar", bool)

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

        DENS_da = xr.DataArray(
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
        if hcp is not None:
            dstrat = (hcp - hmix)
            dstrat.attrs = {"long_name": "Stratified layer depth", "units" : "m"}
            dstrat = dstrat.rename("dstrat")
        else:
            dstrat = None

        for t in range(len(time)):
            GUST_t = GUST.isel({dim_time: t}) if isinstance(GUST, xr.DataArray) else GUST
            COLD_t = COLD.isel({dim_time: t}) if isinstance(COLD, xr.DataArray) else COLD
            hmix_t = hmix.isel({dim_time: t}) if isinstance(hmix, xr.DataArray) else hmix
            hcp_t = hcp.isel({dim_time: t}) if isinstance(hcp, xr.DataArray) else hcp
            (DENS_da[{dim_time: t}],
             nDENS[{dim_time: t}],
             dDENS[{dim_time: t}],
             sDENStot[{dim_time: t}],
             sDENSavg[{dim_time: t}],
             sDENSstd[{dim_time: t}]) = DENS(
                 dim_x = dim_x,
                 dim_y = dim_y,
                 GUST = GUST_t,
                 COLD = COLD_t,
                 hmix = hmix_t,
                 hcp = hcp_t,
                 filter_hcp = filter_hcp,
                 periodic = periodic,
                 xgrid_position = xgrid_position,
                 ygrid_position = ygrid_position,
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
        
        return dstrat, DENS_da, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd
    except Exception:
        print(f"DENS_alltimes failed\n{traceback.format_exc()}")
        return None, None, None, None, None, None, None


def OUT(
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
    util.check_dim_names([dim_x, dim_y], ["dim_x", "dim_y"])
    util.check_dataarray(theta_v_mix, "theta_v_mix")
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST")
    util.check_type(verbose, "verbose", bool)

    try:
        if verbose:
            start_time = timeit.time()
            print("OUT...", end="\r")
        
        if (isinstance(GUST, (int, float)) and GUST == 0) or bool((GUST == 0).all()):
            if verbose:
                print("GUST mask is empty, no object to compute (OUT), returns empty mask")
            ref_da = theta_v_mix if isinstance(theta_v_mix, xr.DataArray) else (GUST if isinstance(GUST, xr.DataArray) else None)
            empty_data = np.zeros(ref_da.shape, dtype=bool) if ref_da is not None else np.zeros((0, 0), dtype=bool)
            empty_dims = ref_da.dims if ref_da is not None else (dim_y, dim_x)
            empty_coords = ref_da.coords if ref_da is not None else None
            return xr.DataArray(
                data=empty_data,
                dims=empty_dims,
                coords=empty_coords,
                name="OUT",
                attrs={"long_name": "OUT mask", "units": ""}
            )
        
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
        print(f"OUT failed\n{traceback.format_exc()}")
        ref_da = theta_v_mix if isinstance(theta_v_mix, xr.DataArray) else (GUST if isinstance(GUST, xr.DataArray) else None)
        empty_data = np.zeros(ref_da.shape, dtype=bool) if ref_da is not None else np.zeros((0, 0), dtype=bool)
        empty_dims = ref_da.dims if ref_da is not None else (dim_y, dim_x)
        empty_coords = ref_da.coords if ref_da is not None else None
        return xr.DataArray(
            data=empty_data,
            dims=empty_dims,
            coords=empty_coords,
            name="OUT",
            attrs={"long_name": "OUT mask", "units": ""}
        )


def OUT_alltimes(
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
    util.check_dim_names([dim_x, dim_y, dim_time], ["dim_x", "dim_y", "dim_time"])
    util.check_dataarray(theta_v_mix, "theta_v_mix")
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST")
    util.check_type(verbose, "verbose", bool)
    util.check_type(progress_bar, "progress_bar", bool)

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

        OUT_da = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=bool),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "OUT",
            attrs = {"long_name": "mask region out of algorithm", "units":""}
            )
        
        for t in range(len(time)):
            GUST_t = GUST.isel({dim_time: t}) if isinstance(GUST, xr.DataArray) else GUST
            OUT_da[{dim_time: t}] = OUT(
                dim_x = dim_x,
                dim_y = dim_y,
                GUST = GUST_t,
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
    
        return OUT_da
    except Exception:
        print(f"OUT_alltimes failed\n{traceback.format_exc()}")
        return

##############################################################################
#                               OTHER FIELDS
##############################################################################
def UV_at_hcp(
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
    util.check_dim_names([dim_z], ["dim_z"])
    util.check_dataarray(hcp, "hcp")
    util.check_dataarray(U, "U")
    util.check_dataarray(V, "V")
    util.check_type(interpolate, "interpolate", bool)
    util.check_type(verbose, "verbose", bool)

    try:
        if verbose:
                start_time = timeit.time()
                print(f"U_at_hcp, V_at_hcp (interpolate {interpolate})...", end="\r")

        z = U[dim_z]
        
        if interpolate:
            U_at_hcp = interp_z2D(dim_z = dim_z, 
                                    variable = U, 
                                    z_interp = hcp)
            V_at_hcp = interp_z2D(dim_z = dim_z,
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
        print(f"UV_at_hcp failed\n{traceback.format_exc()}")
        return None, None
    

def UV_at_hcp_alltimes(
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
    util.check_dim_names([dim_x, dim_y, dim_z, dim_time], ["dim_x", "dim_y", "dim_z", "dim_time"])
    util.check_dataarray(U, "U")
    util.check_dataarray(V, "V")
    util.check_dataarray(hcp, "hcp")
    util.check_type(interpolate, "interpolate", bool)
    util.check_type(verbose, "verbose", bool)
    util.check_type(progress_bar, "progress_bar", bool)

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
            hcp_t = hcp.isel({dim_time: t}) if isinstance(hcp, xr.DataArray) else hcp
            (U_at_hcp[{dim_time: t}],
             V_at_hcp[{dim_time: t}]) = UV_at_hcp(
                 dim_z=dim_z, 
                 hcp=hcp_t, 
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
        print(f"UV_at_hcp_alltimes failed\n{traceback.format_exc()}")
        return None, None


def UVscl(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        U: xr.DataArray,
        V: xr.DataArray,
        hcp: xr.DataArray,
        DENS: xr.DataArray,
        zgrid_position: str = "midpoint",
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

    zgrid_position : str, default "midpoint"
        Vertical grid position ('midpoint' or 'edge').

    verbose : bool, default True
        If True print details.

    Returns
    -------
    Uscl : xr.DataArray, shape(x,y)
        X wind averaged on the average DENS height.

    Vscl : xr.DataArray, shape(x,y)
        Y wind averaged on the average DENS height.
    """
    util.check_dim_names([dim_x, dim_y, dim_z], ["dim_x", "dim_y", "dim_z"])
    util.check_dataarray(U, "U")
    util.check_dataarray(V, "V")
    if not (isinstance(hcp, (int, float)) and hcp == 0):
        util.check_dataarray(hcp, "hcp")
    if not (isinstance(DENS, (int, float)) and DENS == 0):
        util.check_dataarray(DENS, "DENS")
    util.check_option(zgrid_position, "zgrid_position", ["edge", "midpoint"])
    util.check_type(verbose, "verbose", bool)

    try:
        if verbose:
            start_time = timeit.time()
            print("Uscl...", end="\r")
        
        if (isinstance(DENS, (int, float)) and DENS == 0) or (isinstance(hcp, (int, float)) and hcp == 0) or bool((DENS == 0).all()):
            print("DENS mask is empty, no object to compute (Uscl,Vscl), returns (None,None)")
            return None, None

        z = U[dim_z]
        dz = util.dz(z, zgrid_position=zgrid_position)
        
        # Average density current top height.
        hcp_avg = hcp.where(DENS).mean(dim=[dim_x, dim_y])
        hcp_val = float(hcp_avg.item()) if hasattr(hcp_avg, "item") else float(hcp_avg)
        z_min = min(float(z[0].values), float(z[-1].values))
        if np.isnan(hcp_val) or hcp_val < z_min:
            print("hcp_avg is NaN or below lowest level, returning (None, None)")
            return None, None
        
        # Closest z index to hcp_avg
        zmax_i = (z.where(z <= hcp_avg).argmax(dim=dim_z)).item()
        
        # U, V, dz between z0 and closest z <= hcp_avg
        U_sliced = U.isel({dim_z: slice(None, zmax_i+1)})
        V_sliced = V.isel({dim_z: slice(None, zmax_i+1)})
        dz_sliced = dz.isel({dim_z: slice(None, zmax_i+1)})

        z0 = float(z.isel({dim_z: 0}).values)
        zN = float(z.isel({dim_z: zmax_i}).values)
        denom = abs(zN - z0)
        if denom <= 0:
            denom = float(dz.isel({dim_z: 0}).values) if float(dz.isel({dim_z: 0}).values) > 0 else 1.0
        
        Uscl = ((U_sliced * dz_sliced).sum(dim=dim_z) / denom)
        Vscl = ((V_sliced * dz_sliced).sum(dim=dim_z) / denom)
        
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
        print(f"UVscl failed\n{traceback.format_exc()}")
        return None, None


def UVscl_alltimes(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        U: xr.DataArray,
        V: xr.DataArray,
        hcp: xr.DataArray,
        DENS: xr.DataArray,
        zgrid_position: str = "midpoint",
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

    zgrid_position : str, default "midpoint"
        Vertical grid position ('midpoint' or 'edge').
    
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
    util.check_dim_names([dim_x, dim_y, dim_z, dim_time], ["dim_x", "dim_y", "dim_z", "dim_time"])
    util.check_dataarray(U, "U")
    util.check_dataarray(V, "V")
    if not (isinstance(hcp, (int, float)) and hcp == 0):
        util.check_dataarray(hcp, "hcp")
    if not (isinstance(DENS, (int, float)) and DENS == 0):
        util.check_dataarray(DENS, "DENS")
    util.check_option(zgrid_position, "zgrid_position", ["edge", "midpoint"])
    util.check_type(verbose, "verbose", bool)
    util.check_type(progress_bar, "progress_bar", bool)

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
            hcp_t = hcp.isel({dim_time: t}) if isinstance(hcp, xr.DataArray) else hcp
            DENS_t = DENS.isel({dim_time: t}) if isinstance(DENS, xr.DataArray) else DENS
            u_t, v_t = UVscl(
                 dim_x = dim_x,
                 dim_y = dim_y,
                 dim_z = dim_z,
                 U = U.isel({dim_time: t}),
                 V = V.isel({dim_time: t}),
                 hcp = hcp_t,
                 DENS = DENS_t,
                 zgrid_position = zgrid_position,
                 verbose = False
                 )
            if u_t is not None and v_t is not None:
                Uscl[{dim_time: t}] = u_t
                Vscl[{dim_time: t}] = v_t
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
        print(f"UVscl_alltimes failed\n{traceback.format_exc()}")
        return None, None


def UVsteer(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        P: xr.DataArray,
        U: xr.DataArray,
        V: xr.DataArray,
        Pmin: float = 60000,
        Pmax: float = 85000,
        zgrid_position: str = "midpoint",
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

    zgrid_position : str, default "midpoint"
        Vertical grid position ('midpoint' or 'edge').

    verbose : bool, default True
        If True print details.
        
    Returns
    -------
    Usteer : xr.DataArray, shape()
        X wind averaged from Pmin to Pmax.

    Vsteer : xr.DataArray, shape()
        Y wind averaged from Pmin to Pmax
    """
    util.check_dim_names([dim_x, dim_y, dim_z], ["dim_x", "dim_y", "dim_z"])
    util.check_dataarray(P, "P")
    util.check_dataarray(U, "U")
    util.check_dataarray(V, "V")
    util.check_positive(Pmin, "Pmin")
    util.check_positive(Pmax, "Pmax")
    util.check_option(zgrid_position, "zgrid_position", ["edge", "midpoint"])
    util.check_type(verbose, "verbose", bool)

    try:
        if verbose:
            start_time = timeit.time()
            print("Usteer...", end="\r")
        
        z = U[dim_z]
        dz = util.dz(z, zgrid_position=zgrid_position)
        dz_4d = dz.broadcast_like(U)   # expand dz to 4D
        
        mask = (P <= Pmax) & (P >= Pmin)
        
        U_masked = U.where(mask)
        V_masked = V.where(mask)
        
        U_dz = (U_masked * dz_4d).sum(dim=dim_z)
        V_dz = (V_masked * dz_4d).sum(dim=dim_z)

        thickness = dz_4d.where(mask).sum(dim=dim_z)
        thickness_total = float(thickness.sum().item())
        if thickness_total == 0 or np.isnan(thickness_total):
            print(f"No points found in pressure range [{Pmin}, {Pmax}], returning (None, None)")
            return None, None

        denom_thick = xr.where(thickness == 0, 1.0, thickness)
        Usteer = (U_dz / denom_thick).where(thickness > 0).mean(dim=[dim_x, dim_y])
        Vsteer = (V_dz / denom_thick).where(thickness > 0).mean(dim=[dim_x, dim_y])
        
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
        print(f"UVsteer failed\n{traceback.format_exc()}")
        return None, None


def UVsteer_alltimes(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        P: xr.DataArray,
        U: xr.DataArray,
        V: xr.DataArray,
        Pmin: float = 60000,
        Pmax: float = 85000,
        zgrid_position: str = "midpoint",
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

    zgrid_position : str, default "midpoint"
        Vertical grid position ('midpoint' or 'edge').
    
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
    util.check_dim_names([dim_x, dim_y, dim_z, dim_time], ["dim_x", "dim_y", "dim_z", "dim_time"])
    util.check_dataarray(P, "P")
    util.check_dataarray(U, "U")
    util.check_dataarray(V, "V")
    util.check_positive(Pmin, "Pmin")
    util.check_positive(Pmax, "Pmax")
    util.check_option(zgrid_position, "zgrid_position", ["edge", "midpoint"])
    util.check_type(verbose, "verbose", bool)
    util.check_type(progress_bar, "progress_bar", bool)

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
             Vsteer[{dim_time: t}]) = UVsteer(
                 dim_x = dim_x,
                 dim_y = dim_y,
                 dim_z = dim_z,
                 P = P.isel({dim_time: t}),
                 U = U.isel({dim_time: t}),
                 V = V.isel({dim_time: t}),
                 Pmin = Pmin,
                 Pmax = Pmax,
                 zgrid_position = zgrid_position,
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
        print(f"UVsteer_alltimes failed\n{traceback.format_exc()}")
        return None, None


def WAPE(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        theta_v: xr.DataArray,
        DENS: xr.DataArray,
        hcp: float,
        g: float = 9.81,
        interpolate: bool = False,
        zgrid_position: str = "midpoint",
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

    zgrid_position : str, default "midpoint"
        Vertical grid position ('midpoint' or 'edge').

    verbose : bool, default True
        If True print details.

    Returns
    -------
    WAPE : xr.DataArray
        Wake available potential energy [J/kg].
    """
    util.check_dim_names([dim_x, dim_y, dim_z], ["dim_x", "dim_y", "dim_z"])
    util.check_dataarray(theta_v, "theta_v")
    if not (isinstance(DENS, (int, float)) and DENS == 0):
        util.check_dataarray(DENS, "DENS")
    util.check_type(hcp, "hcp", (int, float, xr.DataArray))
    util.check_positive(g, "g")
    util.check_type(interpolate, "interpolate", bool)
    util.check_option(zgrid_position, "zgrid_position", ["edge", "midpoint"])
    util.check_type(verbose, "verbose", bool)

    try:
        if verbose:
            start_time = timeit.time()
            print(f"WAPE (interpolate {interpolate})...", end="\r")

        if (isinstance(DENS, (int, float)) and DENS == 0) or bool((DENS == 0).all()):
            print("DENS mask is empty, no object to compute (WAPE), returns (None)")
            return None

        z = theta_v[dim_z]
        dz = util.dz(z, zgrid_position=zgrid_position)
        thtv_w = theta_v.where(DENS)
        
        # Find indices of z > hcp (y,x)
        z_index = (z >= hcp).argmax(dim = dim_z)
        zmax = int(z_index.max().item()) if hasattr(z_index, 'max') else int(z_index) # maximum hcp index in the whole (y,x) domain

        if interpolate:
            # Interpolate values at hcp
            z_at_hcp = z.isel({dim_z: max(0, zmax - 1)}) if (not isinstance(z_index, xr.DataArray) or z_index.ndim == 0) else z.isel({dim_z: (z_index - 1).clip(min=0)})
            dz_at_hcp = hcp - z_at_hcp   # dz at hcp for every (y,x)
            if isinstance(hcp, (int, float, np.number)) or (isinstance(hcp, xr.DataArray) and hcp.ndim == 0):
                hcp_scalar = float(hcp.item() if hasattr(hcp, 'item') else hcp)
                thtv_at_hcp = interp_z1D(dim_z = dim_z,
                                          variable = theta_v,
                                          z_interp = hcp_scalar)
            else:
                thtv_at_hcp = interp_z2D(dim_z = dim_z,   # thtv at hcp for every (y,x)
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
            dz_at_hcp_avg = dz_at_hcp.mean(dim=[dim_y, dim_x], skipna=True) if (isinstance(dz_at_hcp, xr.DataArray) and dz_at_hcp.ndim > 0) else dz_at_hcp
            dthtv_dz = (
                (dtht_v * dz_sliced).sum(dim=dim_z)
                + (dtht_v_hcp * dz_at_hcp_avg)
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
            dthtv_dz = (dtht_v * dz_sliced).sum(dim=dim_z)
        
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
        print(f"WAPE failed\n{traceback.format_exc()}")
        return None


def WAPE_alltimes(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        theta_v: xr.DataArray,
        DENS: xr.DataArray,
        hcp: float,
        g: float = 9.81,
        interpolate: bool = False,
        zgrid_position: str = "midpoint",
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

    zgrid_position : str, default "midpoint"
        Vertical grid position ('midpoint' or 'edge').

    verbose : bool, default True
        If True print details.

    progress_bar : bool, default True
        If True and verbose True print progress_bar.

    Returns
    -------
    WAPE : xr.DataArray (time,y,x)
        Wake available potential energy [J/kg].
    """
    util.check_dim_names([dim_x, dim_y, dim_z, dim_time], ["dim_x", "dim_y", "dim_z", "dim_time"])
    util.check_dataarray(theta_v, "theta_v")
    if not (isinstance(DENS, (int, float)) and DENS == 0):
        util.check_dataarray(DENS, "DENS")
    util.check_type(hcp, "hcp", (int, float, xr.DataArray))
    util.check_positive(g, "g")
    util.check_type(interpolate, "interpolate", bool)
    util.check_option(zgrid_position, "zgrid_position", ["edge", "midpoint"])
    util.check_type(verbose, "verbose", bool)
    util.check_type(progress_bar, "progress_bar", bool)

    try:
        time = theta_v[dim_time]
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc=f"WAPE (interpolate {interpolate})")
            else:
                start_time = timeit.time()
                print(f"WAPE (interpolate {interpolate})...", end="\r")
        
        WAPE_da = xr.DataArray(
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
            DENS_t = DENS.isel({dim_time: t}) if isinstance(DENS, xr.DataArray) else DENS
            hcp_t = hcp.isel({dim_time: t}) if isinstance(hcp, xr.DataArray) else hcp
            w_t = WAPE(
                dim_x = dim_x,
                dim_y = dim_y,
                dim_z = dim_z,
                theta_v = theta_v.isel({dim_time: t}),
                DENS = DENS_t,
                hcp = hcp_t,
                g = g,
                interpolate = interpolate,
                zgrid_position = zgrid_position,
                verbose = False
                )
            if w_t is not None:
                WAPE_da[{dim_time: t}] = w_t
            if verbose and progress_bar:
                pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"WAPE (interpolate {interpolate})... Done "+
                    f"\t({end_time - start_time:.2f}s)")
                
        return WAPE_da
    except Exception:
        print(f"WAPE_alltimes failed\n{traceback.format_exc()}")
        return None


def Cstar(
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
    if WAPE is None:
        return None
    util.check_type(WAPE, "WAPE", (int, float, xr.DataArray))
    util.check_range(kstar, "kstar", 0.0, 1.0)
    util.check_type(verbose, "verbose", bool)

    try:
        if verbose:
            start_time = timeit.time()
            print(f"Cstar...", end="\r")

        Cstar = kstar * np.sqrt(np.maximum(0.0, 2 * WAPE))
        
        Cstar = Cstar.rename("Cstar")
        Cstar.attrs = {"long_name" : "Wake spreading speed",
                       "units" : "m/s"}
        if verbose:
            end_time = timeit.time()
            print(f"Cstar... Done "+
                f"\t({end_time - start_time:.2f}s)")
        
        return Cstar.round(3)
    except Exception:
        print(f"Cstar failed\n{traceback.format_exc()}")
        return None


def Cstar_alltimes(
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
    if WAPE is None:
        return None
    util.check_dim_names([dim_time], ["dim_time"])
    util.check_dataarray(WAPE, "WAPE")
    util.check_range(kstar, "kstar", 0.0, 1.0)
    util.check_type(verbose, "verbose", bool)
    util.check_type(progress_bar, "progress_bar", bool)

    try:
        time = WAPE[dim_time]
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc=f"Cstar")
            else:
                start_time = timeit.time()
                print(f"Cstar...", end="\r")
        
        Cstar_da = xr.DataArray(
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
            c_t = Cstar(
                WAPE = WAPE.isel({dim_time: t}),
                kstar = kstar,
                verbose = False
                )
            if c_t is not None:
                Cstar_da[{dim_time: t}] = c_t
            if verbose and progress_bar:
                pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"Cstar... Done "+
                    f"\t({end_time - start_time:.2f}s)")
                
        return Cstar_da
    except Exception:
        print(f"Cstar_alltimes failed\n{traceback.format_exc()}")
        return


def CDENS(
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
    util.check_dataarray(U, "U")
    util.check_dataarray(V, "V")
    if not (isinstance(DENS, (int, float)) and DENS == 0):
        util.check_dataarray(DENS, "DENS")
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST")
    util.check_type(verbose, "verbose", bool)

    try:
        if verbose:
            start_time = timeit.time()
            print(f"CDENS...", end="\r")

        if (isinstance(DENS, (int, float)) and DENS == 0) or (isinstance(GUST, (int, float)) and GUST == 0) or bool((DENS == 0).all()) or bool((GUST == 0).all()):
            print("GUST or DENS mask is empty, no object to compute (CDENS), returns None")
            return None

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
        if len(touching_ids) == 0:
            return None
        # Final mask : GUST if adjacent to DENS
        GUSTifDENS = np.isin(gust_labels, touching_ids)

        mask = (GUSTifDENS) & (DENS.astype(bool))
        if not mask.any():
            return None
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
        
        return CDENS.round(3)
    except Exception:
        print(f"CDENS failed\n{traceback.format_exc()}")
        return None


def CDENS_alltimes(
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
    util.check_dim_names([dim_time], ["dim_time"])
    util.check_dataarray(U, "U")
    util.check_dataarray(V, "V")
    if not (isinstance(DENS, (int, float)) and DENS == 0):
        util.check_dataarray(DENS, "DENS")
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST")
    util.check_type(verbose, "verbose", bool)
    util.check_type(progress_bar, "progress_bar", bool)

    try:
        time = U[dim_time]
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc=f"CDENS")
            else:
                start_time = timeit.time()
                print(f"CDENS...", end="\r")
        
        CDENS_da = xr.DataArray(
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
            DENS_t = DENS.isel({dim_time: t}) if isinstance(DENS, xr.DataArray) else DENS
            GUST_t = GUST.isel({dim_time: t}) if isinstance(GUST, xr.DataArray) else GUST
            cdens_t = CDENS(
                U = U.isel({dim_time: t}),
                V = V.isel({dim_time: t}),
                DENS = DENS_t,
                GUST = GUST_t,
                verbose = False
                )
            if cdens_t is not None:
                CDENS_da[{dim_time: t}] = cdens_t
            if verbose and progress_bar:
                pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"CDENS... Done "+
                    f"\t({end_time - start_time:.2f}s)")

        return CDENS_da.round(3)
    except Exception:
        print(f"CDENS_alltimes failed\n{traceback.format_exc()}")
        return None


def compute_gust_width(
        dim_x: str, 
        dim_y: str, 
        GUST: xr.DataArray
    ):
    util.check_dim_names([dim_x, dim_y], ["dim_x", "dim_y"])
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST")

    if (isinstance(GUST, (int, float)) and GUST == 0) or bool((GUST == 0).all()):
        width_da = xr.DataArray([], dims="label", coords={"label": []}, name="gust_width", attrs={"units": "m"})
        return np.nan, width_da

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
    mean_width = float(width_da.mean()) if len(widths) > 0 else np.nan
    return mean_width, width_da


def compute_gust_width_alltimes(
        dim_x: str,
        dim_y: str,
        dim_time: str,
        GUST: xr.DataArray,
        verbose: bool = True,
        progress_bar: bool = True,
    ):
    """
    Computes average gust front width across time [m].
    
    Parameters
    ----------
    dim_x : str
        Name of the X dimension.

    dim_y : str
        Name of the Y dimension.

    dim_time : str
        Name of the time dimension.

    GUST : xr.DataArray, shape(time, y, x)
        Gust front mask.

    verbose : bool, default True
        If True print details.

    progress_bar : bool, default True
        If True and verbose True print progress_bar.

    Returns
    -------
    dgust : xr.DataArray, shape(time)
        Average gust front width [m].
    """
    util.check_dim_names([dim_x, dim_y, dim_time], ["dim_x", "dim_y", "dim_time"])
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST")
    util.check_type(verbose, "verbose", bool)
    util.check_type(progress_bar, "progress_bar", bool)

    try:
        time = GUST[dim_time]
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, 
                            desc="dgust")
            else:
                start_time = timeit.time()
                print("dgust...", end="\r")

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
            GUST_t = GUST.isel({dim_time: t}) if isinstance(GUST, xr.DataArray) else GUST
            mean_width, _ = compute_gust_width(
                dim_x = dim_x,
                dim_y = dim_y,
                GUST = GUST_t,
            )
            dgust[{dim_time: t}] = mean_width
            if verbose and progress_bar:
                pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print(f"dgust... Done \t({end_time - start_time:.2f}s)")

        return dgust
    except Exception:
        print(f"compute_gust_width_alltimes failed\n{traceback.format_exc()}")
        return None


def WGUST(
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
    util.check_dim_names([dim_z], ["dim_z"])
    util.check_dataarray(W, "W")
    if not (isinstance(hcp, (int, float)) and hcp == 0):
        util.check_dataarray(hcp, "hcp")
    if not (isinstance(DENS, (int, float)) and DENS == 0):
        util.check_dataarray(DENS, "DENS")
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST")
    util.check_type(verbose, "verbose", bool)
    util.check_type(plot, "plot", bool)

    try:
        if verbose:
            start_time = timeit.time()
            print(f"WGUST...", end="\r")
        
        if (isinstance(DENS, (int, float)) and DENS == 0) or (isinstance(GUST, (int, float)) and GUST == 0) or (isinstance(hcp, (int, float)) and hcp == 0) or bool((DENS == 0).all()) or bool((GUST == 0).all()):
            print("DENS or GUST mask is empty, no object to compute (WGUST), returns (None, None)")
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
        if len(touching_ids) == 0:
            print("No gust front touching density current, returns (None, None)")
            return None, None
        # Keep entire gust objects
        GUSTifDENS = np.isin(gust_labels, touching_ids)
        
        z = W[dim_z]
        hcp_avg = hcp.where(dens_mask).mean(skipna=True)
        hcp_val = float(hcp_avg.item()) if hasattr(hcp_avg, "item") else float(hcp_avg)
        z_min = min(float(z[0].values), float(z[-1].values))
        if np.isnan(hcp_val) or hcp_val < z_min:
            return None, None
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
        print(f"WGUST failed\n{traceback.format_exc()}")
        return None, None


def WGUST_alltimes(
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
    util.check_dim_names([dim_z, dim_time], ["dim_z", "dim_time"])
    util.check_dataarray(W, "W")
    if not (isinstance(hcp, (int, float)) and hcp == 0):
        util.check_dataarray(hcp, "hcp")
    if not (isinstance(DENS, (int, float)) and DENS == 0):
        util.check_dataarray(DENS, "DENS")
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST")
    util.check_type(verbose, "verbose", bool)
    util.check_type(progress_bar, "progress_bar", bool)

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
            hcp_t = hcp.isel({dim_time: t}) if isinstance(hcp, xr.DataArray) else hcp
            DENS_t = DENS.isel({dim_time: t}) if isinstance(DENS, xr.DataArray) else DENS
            GUST_t = GUST.isel({dim_time: t}) if isinstance(GUST, xr.DataArray) else GUST
            wmean_t, wmax_t = WGUST(
                dim_z = dim_z,
                W = W.isel({dim_time: t}),
                hcp = hcp_t,
                DENS = DENS_t,
                GUST = GUST_t,
                verbose = False
                )
            if wmean_t is not None and wmax_t is not None:
                WGUSTmean[{dim_time: t}] = wmean_t
                WGUSTmax[{dim_time: t}] = wmax_t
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
        print(f"WGUST_alltimes failed\n{traceback.format_exc()}")
        return None, None


def vorticity(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        U: xr.DataArray,
        V: xr.DataArray,
        W: xr.DataArray,
        grid_staggered: bool = True,
        periodic: bool = True,
        verbose: bool = True,
    ):
    """
    Computes 3D vorticity components (vortx, vorty, vortz).
    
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

    grid_staggered : bool, default True
        Set to True if winds are staggered on cell interfaces (C-grid).
        If True, W is projected from interfaces to midpoints along dim_z,
        and U, V to cell centers, before taking derivatives.

    periodic : bool, default True
        Set to True if periodic horizontal domain.
    
    verbose : bool, default True
        If True print details.

    Returns
    -------
    vortx : xr.DataArray, shape(z,y,x)
    
    vorty : xr.DataArray, shape(z,y,x)

    vortz : xr.DataArray, shape(z,y,x)
    """
    util.check_dim_names([dim_x, dim_y, dim_z], ["dim_x", "dim_y", "dim_z"])
    util.check_dataarray(U, "U")
    util.check_dataarray(V, "V")
    util.check_dataarray(W, "W")
    util.check_type(grid_staggered, "grid_staggered", bool)
    util.check_type(periodic, "periodic", bool)
    util.check_type(verbose, "verbose", bool)

    try:
        if verbose:
            start_time = timeit.time()
            print(f"vorticity...", end="\r")
        
        U = U.sel({dim_z: slice(None, 2000)})
        V = V.sel({dim_z: slice(None, 2000)})
        W = W.sel({dim_z: slice(None, 2000)})

        if grid_staggered:
            # W is on interface levels; project to cell midpoints along dim_z
            w_next = W.shift({dim_z: -1}).fillna(W.isel({dim_z: -1}))
            W = 0.5 * (W + w_next)
            # U is on x-faces, V is on y-faces; project to cell centers
            if periodic:
                U = 0.5 * (U + U.roll({dim_x: -1}, roll_coords=False))
                V = 0.5 * (V + V.roll({dim_y: -1}, roll_coords=False))
            else:
                u_next = U.shift({dim_x: -1}).fillna(U.isel({dim_x: -1}))
                v_next = V.shift({dim_y: -1}).fillna(V.isel({dim_y: -1}))
                U = 0.5 * (U + u_next)
                V = 0.5 * (V + v_next)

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
        print(f"vorticity failed\n{traceback.format_exc()}")
        return None, None, None
    

def vorticity_alltimes(
        dim_x: str,
        dim_y: str,
        dim_z: str,
        dim_time: str,
        U: xr.DataArray,
        V: xr.DataArray,
        W: xr.DataArray,
        grid_staggered: bool = True,
        periodic: bool = True,
        verbose: bool = True,
        progress_bar: bool = True,
    ):
    """
    Computes 3D vorticity components across all times.
    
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

    grid_staggered : bool, default True
        Set to True if winds are staggered on cell interfaces (C-grid).

    periodic : bool, default True
        Set to True if periodic horizontal domain.
    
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
    util.check_dim_names([dim_x, dim_y, dim_z, dim_time], ["dim_x", "dim_y", "dim_z", "dim_time"])
    util.check_dataarray(U, "U")
    util.check_dataarray(V, "V")
    util.check_dataarray(W, "W")
    util.check_type(grid_staggered, "grid_staggered", bool)
    util.check_type(periodic, "periodic", bool)
    util.check_type(verbose, "verbose", bool)
    util.check_type(progress_bar, "progress_bar", bool)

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
             vortz[{dim_time: t}]) = vorticity(
                dim_x = dim_x,
                dim_y = dim_y,
                dim_z = dim_z,
                U = U.isel({dim_time: t}),
                V = V.isel({dim_time: t}),
                W = W.isel({dim_time: t}),
                grid_staggered = grid_staggered,
                periodic = periodic,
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
        print(f"vorticity_alltimes failed\n{traceback.format_exc()}")
        return None, None, None
    
##############################################################################
#                                 ALGORITHM
##############################################################################
def launch_algorithm(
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
    hadv_thtv_mix_threshold: float = 1e-3,
    divUV_mix_threshold: float = -2e-3,
    gust_percentile: float = 0.25,
    cp_hmix_threshold: float = 400,
    method_advanced: bool = True,
    merge: bool = True,
    periodic: bool = False,
    grid_staggered: bool = True,
    xgrid_position: str = "edge",
    ygrid_position: str = "edge",
    zgrid_position: str = "midpoint",
    interpolate: bool = True,
    filter_hcp: bool = True,
    verbose: bool = True,
    progress_bar: bool = True,
    plot: bool = False
    ):
    """
    Cold Pool algorithm (based on Rochetin et al. 2021).
    Detects cold pools, gust fronts, and their environmental state.
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    dim_z : str
        Name of the z dimension.

    T : xr.DataArray, shape (z,y,x)
        Temperature [K].
    
    P : xr.DataArray, shape (z,y,x)
        Pressure [Pa].
    
    U : xr.DataArray, shape (z,y,x)
        Zonal wind component [m/s].
    
    V : xr.DataArray, shape (z,y,x)
        Meridional wind component [m/s].
    
    QV : xr.DataArray, shape (z,y,x)
        Water vapor mixing ratio [kg/kg].
    
    U_anomaly : xr.DataArray, shape (z,y,x), optional
        Zonal wind component anomaly [m/s].
    
    P0 : float, default = 1e5
        Reference pressure [Pa].
    
    Rd : float, default = 287
        Dry air gas constant [J/kg/K].
    
    Cp : float, default = 1006
        Dry air specific heat capacity [J/kg/K].
    
    zmax_hmix : float, default = 5e3
        Maximum altitude to search for hmix [m].
    
    threshold_hmix : float, default = 0.2
        Threshold above minimum of virtual potential temperature [K] to define hmix.
    
    zmax_hcp : float, default = 0
        Maximum altitude to search for hcp [m].
    
    gust_by_convergence : bool, default = False
        If True detect gust by threshold on absolute
        value of horizontal advection of θv mass-weighted 
        average in the mixed layer and by a threshold on convergence.
        If False revert to threshold on horizontal advection 
        of θv mass-weighted average in the mixed layer
        (cf Rochetin et al. 2021).

    hadv_thtv_mix_threshold : float, default = 1e-3
        Threshold to detect gust as h_adv > h_adv_threshold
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
    
    grid_staggered : bool, default True
        Set to True if winds are staggered on cell interfaces (C-grid).

    xgrid_position : str, default "edge"
        Grid position for x ('edge' or 'midpoint').

    ygrid_position : str, default "edge"
        Grid position for y ('edge' or 'midpoint').

    zgrid_position : str, default "midpoint"
        Vertical grid position ('midpoint' or 'edge').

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
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"))
    if isinstance(P, xr.DataArray) and dim_z in P.dims and (dim_x not in P.dims or dim_y not in P.dims):
        P, _ = xr.broadcast(P, T)
    util.check_dataarray(T, "T", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(P, "P", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(U, "U", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(V, "V", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(QV, "QV", required_dims=[dim_z, dim_y, dim_x])
    if U_anomaly is not None:
        util.check_dataarray(U_anomaly, "U_anomaly", required_dims=[dim_z, dim_y, dim_x])
    util.check_positive(P0=P0, Rd=Rd, Cp=Cp)
    util.check_type(zmax_hmix, (int, float), "zmax_hmix")
    util.check_type(threshold_hmix, (int, float), "threshold_hmix")
    util.check_type(zmax_hcp, (int, float), "zmax_hcp")
    util.check_type(hadv_thtv_mix_threshold, (int, float), "hadv_thtv_mix_threshold")
    util.check_type(divUV_mix_threshold, (int, float), "divUV_mix_threshold")
    util.check_range(gust_percentile, "gust_percentile", 0.0, 1.0)
    util.check_positive(cp_hmix_threshold=cp_hmix_threshold)
    util.check_option(xgrid_position, "xgrid_position", ["edge", "midpoint"])
    util.check_option(ygrid_position, "ygrid_position", ["edge", "midpoint"])
    util.check_option(zgrid_position, "zgrid_position", ["edge", "midpoint"])
    util.check_type(gust_by_convergence, bool, "gust_by_convergence")
    util.check_type(method_advanced, bool, "method_advanced")
    util.check_type(merge, bool, "merge")
    util.check_type(periodic, bool, "periodic")
    util.check_type(grid_staggered, bool, "grid_staggered")
    util.check_type(interpolate, bool, "interpolate")
    util.check_type(filter_hcp, bool, "filter_hcp")
    util.check_type(verbose, bool, "verbose")
    util.check_type(progress_bar, bool, "progress_bar")
    util.check_type(plot, bool, "plot")

    start_time = timeit.time()

    rho = density(
        T = T, 
        P = P, 
        Rd = Rd, 
        verbose = verbose
        )
    theta =  potential_temperature(
        T = T, 
        P = P, 
        P0 = P0, 
        Rd = Rd, 
        Cp = Cp, 
        verbose = verbose
        )
    theta_v = virtual_potential_temperature(
        QV = QV,
        theta = theta,
        verbose = verbose
        )
    theta_v_tilde_val = theta_v_tilde(
        dim_z = dim_z,
        rho = rho,
        theta_v = theta_v,
        zmax = zmax_hmix,
        zgrid_position = zgrid_position,
        verbose = verbose
        )
    hmix_val = hmix(
        dim_z = dim_z,
        theta_v = theta_v,
        theta_v_tilde = theta_v_tilde_val,
        threshold_hmix = threshold_hmix,
        zmax = zmax_hmix, 
        interpolate = interpolate,
        verbose=verbose
        )
    Umix, Vmix = UV_mix(
        dim_z = dim_z, 
        U = U_anomaly if U_anomaly is not None else U,
        V = V, 
        rho = rho, 
        hmix = hmix_val, 
        interpolate = interpolate,
        zgrid_position = zgrid_position,
        verbose = verbose
        )
    U_at_hmix, V_at_hmix = UV_at_hmix(
        dim_z = dim_z,
        hmix = hmix_val,
        U = U_anomaly if U_anomaly is not None else U,
        V = V,
        interpolate = interpolate,
        verbose = verbose
    )
    theta_v_mix_val = theta_v_mix(
        dim_z = dim_z,
        hmix = hmix_val,
        theta_v_tilde = theta_v_tilde_val, 
        interpolate = interpolate,
        verbose = verbose
    )
    h_adv = hadv_thtv_mix(
        dim_x = dim_x,
        dim_y = dim_y,
        Umix = Umix,
        Vmix = Vmix,
        theta_v_mix = theta_v_mix_val,
        periodic = periodic, 
        grid_staggered = grid_staggered,
        test = False,
        verbose = verbose
    )
    divUV, divUV_mix_val = divUV_mix(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        U = U,
        V = V,
        rho = rho,
        hmix = hmix_val,
        interpolate = interpolate,
        grid_staggered = grid_staggered,
        zgrid_position = zgrid_position,
        verbose = verbose,
    )
    (GUST_val, nGUST, dGUST,sGUSTtot, sGUSTavg, sGUSTstd) = GUST(
        dim_x = dim_x,
        dim_y = dim_y,
        hadv_thtv_mix = h_adv,
        hadv_thtv_mix_threshold = hadv_thtv_mix_threshold,
        divUV_mix = divUV_mix_val if gust_by_convergence else None,
        divUV_mix_threshold = divUV_mix_threshold if gust_by_convergence else None,
        merge = merge,
        periodic = periodic,
        xgrid_position = xgrid_position,
        ygrid_position = ygrid_position,
        verbose = verbose,
        plot = plot,
    )
    ENV_val = ENV(
        dim_x = dim_x,
        dim_y = dim_y,
        GUST = GUST_val,
        theta_v_mix = theta_v_mix_val,
        gust_percentile = gust_percentile, 
        verbose = verbose
    )
    (COLD_val, nCOLD, dCOLD, sCOLDtot,sCOLDavg, sCOLDstd) = COLD(
        dim_x = dim_x,
        dim_y = dim_y,
        method_advanced = method_advanced,
        hmix = hmix_val,
        hmix_threshold = cp_hmix_threshold,
        GUST = GUST_val,
        theta_v_mix = theta_v_mix_val,
        gust_percentile = gust_percentile,
        periodic = periodic,
        xgrid_position = xgrid_position,
        ygrid_position = ygrid_position,
        verbose = verbose,
    )
    hcp_val = hcp(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        hmix = hmix_val,
        theta_v = theta_v,
        theta_v_mix = theta_v_mix_val, 
        ENV = ENV_val,
        COLD = COLD_val,
        zmax = zmax_hcp,
        interpolate = interpolate,
        verbose = verbose
    )
    (DENS_val, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd) = DENS(
        dim_x = dim_x,
        dim_y = dim_y,
        GUST = GUST_val,
        COLD = COLD_val,
        hmix = hmix_val,
        hcp = hcp_val, 
        filter_hcp = filter_hcp,
        periodic = periodic,
        xgrid_position = xgrid_position,
        ygrid_position = ygrid_position,
        verbose = verbose,
    )
    OUT_val = OUT(
        dim_x = dim_x,
        dim_y = dim_y,
        GUST = GUST_val,
        theta_v_mix = theta_v_mix_val,
        verbose = verbose
    )

    if isinstance(hcp_val, xr.DataArray) and isinstance(hmix_val, xr.DataArray):
        dstrat = (hcp_val - hmix_val)
        dstrat.attrs = {"long_name": "Stratified layer depth", "units": "m"}
        dstrat = dstrat.rename("dstrat")
    else:
        dstrat = None

    vars_to_merge = [
        rho, theta, theta_v, theta_v_tilde_val, hmix_val, Umix, Vmix, 
        U_at_hmix, V_at_hmix, theta_v_mix_val, h_adv, divUV, divUV_mix_val,
        GUST_val, nGUST, dGUST, sGUSTtot, sGUSTavg, sGUSTstd,
        ENV_val, COLD_val, nCOLD, dCOLD, sCOLDtot, sCOLDavg, sCOLDstd,
        hcp_val, dstrat, OUT_val, DENS_val, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd
    ]
    dataset = xr.merge([v for v in vars_to_merge if isinstance(v, (xr.DataArray, xr.Dataset))], join="outer")
    
    end_time = timeit.time()
    print(f"Total time: ({end_time - start_time:.2f}s)")
    
    return dataset


def launch_algorithm_alltimes(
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
    hadv_thtv_mix_threshold: float = 1e-3,
    divUV_mix_threshold: float = -2e-3,
    gust_percentile: float | None = 0.25,
    cp_hmix_threshold: float | None = 400,
    method_advanced: bool | None = True,
    merge: bool | None = True,
    periodic: bool | None = False,
    grid_staggered: bool = True,
    xgrid_position: str = "edge",
    ygrid_position: str = "edge",
    zgrid_position: str = "midpoint",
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

    hadv_thtv_mix_threshold : float, default = 1e-3
        Threshold to detect gust as h_adv > h_adv_threshold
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
    
    grid_staggered : bool, default True
        Set to True if winds are staggered on cell interfaces (C-grid).

    xgrid_position : str, default "edge"
        Grid position for x ('edge' or 'midpoint').

    ygrid_position : str, default "edge"
        Grid position for y ('edge' or 'midpoint').

    zgrid_position : str, default "midpoint"
        Vertical grid position ('midpoint' or 'edge').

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
    if P0 is None: P0 = 1e5
    if Rd is None: Rd = 287
    if Cp is None: Cp = 1006
    if zmax_hmix is None: zmax_hmix = 5e3
    if threshold_hmix is None: threshold_hmix = 0.2
    if zmax_hcp is None: zmax_hcp = 0
    if gust_percentile is None: gust_percentile = 0.25
    if cp_hmix_threshold is None: cp_hmix_threshold = 400
    if method_advanced is None: method_advanced = True
    if merge is None: merge = True
    if periodic is None: periodic = False
    if interpolate is None: interpolate = True
    if filter_hcp is None: filter_hcp = True
    if verbose is None: verbose = True
    if progress_bar is None: progress_bar = True

    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"), (dim_time, "dim_time"))
    if isinstance(P, xr.DataArray) and dim_z in P.dims and (dim_x not in P.dims or dim_y not in P.dims or dim_time not in P.dims):
        P, _ = xr.broadcast(P, T)
    util.check_dataarray(T, "T", required_dims=[dim_time, dim_z, dim_y, dim_x])
    util.check_dataarray(P, "P", required_dims=[dim_time, dim_z, dim_y, dim_x])
    util.check_dataarray(U, "U", required_dims=[dim_time, dim_z, dim_y, dim_x])
    util.check_dataarray(V, "V", required_dims=[dim_time, dim_z, dim_y, dim_x])
    util.check_dataarray(QV, "QV", required_dims=[dim_time, dim_z, dim_y, dim_x])
    if U_anomaly is not None:
        util.check_dataarray(U_anomaly, "U_anomaly", required_dims=[dim_time, dim_z, dim_y, dim_x])
    util.check_positive(P0=P0, Rd=Rd, Cp=Cp)
    util.check_type(zmax_hmix, (int, float), "zmax_hmix")
    util.check_type(threshold_hmix, (int, float), "threshold_hmix")
    util.check_type(zmax_hcp, (int, float), "zmax_hcp")
    util.check_type(hadv_thtv_mix_threshold, (int, float), "hadv_thtv_mix_threshold")
    util.check_type(divUV_mix_threshold, (int, float), "divUV_mix_threshold")
    util.check_range(gust_percentile, "gust_percentile", 0.0, 1.0)
    util.check_positive(cp_hmix_threshold=cp_hmix_threshold)
    util.check_option(xgrid_position, "xgrid_position", ["edge", "midpoint"])
    util.check_option(ygrid_position, "ygrid_position", ["edge", "midpoint"])
    util.check_option(zgrid_position, "zgrid_position", ["edge", "midpoint"])
    util.check_type(gust_by_convergence, bool, "gust_by_convergence")
    util.check_type(method_advanced, bool, "method_advanced")
    util.check_type(merge, bool, "merge")
    util.check_type(periodic, bool, "periodic")
    util.check_type(grid_staggered, bool, "grid_staggered")
    util.check_type(interpolate, bool, "interpolate")
    util.check_type(filter_hcp, bool, "filter_hcp")
    util.check_type(verbose, bool, "verbose")
    util.check_type(progress_bar, bool, "progress_bar")

    start_time = timeit.time()

    rho = density(
        T = T,
        P = P,
        Rd = Rd,
        verbose = verbose
    )
    theta =  potential_temperature(
        T = T,
        P = P,
        P0 = P0,
        Rd = Rd,
        Cp = Cp,
        verbose = verbose
    )
    theta_v = virtual_potential_temperature(
        QV = QV,
        theta = theta,
        verbose = verbose
    )
    theta_v_tilde_val = theta_v_tilde(
        dim_z = dim_z,
        rho = rho,
        theta_v = theta_v, 
        zmax = zmax_hmix,
        zgrid_position = zgrid_position,
        verbose = verbose
    )
    hmix = hmix_alltimes(
        dim_x = dim_x, 
        dim_y = dim_y, 
        dim_z = dim_z, 
        dim_time = dim_time, 
        theta_v = theta_v, 
        theta_v_tilde = theta_v_tilde_val, 
        threshold_hmix=threshold_hmix, 
        zmax = zmax_hmix, 
        interpolate = interpolate, 
        verbose = verbose, 
        progress_bar = progress_bar
    )
    U_at_hmix, V_at_hmix = UV_at_hmix_alltimes(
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
    Umix, Vmix = UV_mix_alltimes(
        dim_x = dim_x, 
        dim_y = dim_y, 
        dim_z = dim_z, 
        dim_time = dim_time, 
        U=U_anomaly if (U_anomaly is not None and not gust_by_convergence) else U,
        V = V,
        rho = rho,
        hmix = hmix, 
        interpolate = interpolate,
        zgrid_position = zgrid_position,
        verbose = verbose,
        progress_bar = progress_bar
    )
    theta_v_mix = theta_v_mix_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time,
        hmix = hmix,
        theta_v_tilde = theta_v_tilde_val, 
        interpolate = interpolate,
        verbose = verbose,
        progress_bar = progress_bar
    )
    h_adv = hadv_thtv_mix_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_time = dim_time,
        Umix = Umix,
        Vmix = Vmix,
        theta_v_mix = theta_v_mix,
        periodic = periodic,
        grid_staggered = grid_staggered,
        verbose = verbose,
        progress_bar = progress_bar
    )
    divUV, divUV_mix = divUV_mix_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time,
        U = U,
        V = V,
        rho = rho,
        hmix = hmix,
        interpolate = interpolate,
        grid_staggered = grid_staggered,
        zgrid_position = zgrid_position,
        verbose = verbose,
        progress_bar = progress_bar,
    )
    (GUST, nGUST, dGUST, sGUSTtot, sGUSTavg, sGUSTstd) = GUST_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_time = dim_time,
        hadv_thtv_mix = h_adv,
        hadv_thtv_mix_threshold = hadv_thtv_mix_threshold,
        divUV_mix = divUV_mix if gust_by_convergence else None,
        divUV_mix_threshold = divUV_mix_threshold if gust_by_convergence else None,
        merge = merge,
        periodic = periodic,
        xgrid_position = xgrid_position,
        ygrid_position = ygrid_position,
        verbose = verbose,
        progress_bar = progress_bar
    )
    ENV = ENV_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_time = dim_time,
        theta_v_mix = theta_v_mix,
        GUST = GUST, 
        gust_percentile = gust_percentile,
        verbose = verbose, 
        progress_bar = progress_bar
    )
    (COLD, nCOLD, dCOLD, sCOLDtot, sCOLDavg, sCOLDstd) = COLD_alltimes(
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
        xgrid_position = xgrid_position,
        ygrid_position = ygrid_position,
        verbose = verbose,
        progress_bar = progress_bar
    )
    hcp = hcp_alltimes(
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
    (dstrat, DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd) = DENS_alltimes(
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
        xgrid_position = xgrid_position,
        ygrid_position = ygrid_position,
        verbose = verbose,
        progress_bar = progress_bar
    )
    OUT = OUT_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_time = dim_time, 
        theta_v_mix = theta_v_mix,
        GUST = GUST, 
        verbose = verbose,
        progress_bar = progress_bar
    )
    vars_to_merge = [
        rho, theta, theta_v, theta_v_tilde_val, hmix, Umix, 
        Vmix, U_at_hmix, V_at_hmix, theta_v_mix, h_adv,
        divUV, divUV_mix, 
        GUST, nGUST, dGUST, sGUSTtot, sGUSTavg, sGUSTstd,
        COLD, nCOLD, dCOLD, sCOLDtot, sCOLDavg, sCOLDstd,
        DENS, nDENS, dDENS, sDENStot, sDENSavg, sDENSstd,
        OUT, ENV, hcp, dstrat
    ]
    dataset = xr.merge([v for v in vars_to_merge if isinstance(v, (xr.DataArray, xr.Dataset))], join="outer")
    
    end_time = timeit.time()
    print(f"Total time: ({end_time - start_time:.2f}s)")
    return dataset


def fields(
    dim_x: str,
    dim_y: str,
    dim_z: str,
    P: xr.DataArray,
    U: xr.DataArray,
    V: xr.DataArray,
    W: xr.DataArray,
    theta_v: xr.DataArray,
    hcp: xr.DataArray,
    GUST: xr.DataArray,
    DENS: xr.DataArray,
    g : float = 9.81,
    kstar: float = 1,
    Pmin_steer: float = 60000,
    Pmax_steer: float = 90000,
    interpolate: bool = True,
    zgrid_position: str = "midpoint",
    grid_staggered: bool = True,
    periodic: bool = True,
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

    theta_v : xr.DataArray, shape(z, y, x)
        Virtual potential temperature [K].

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

    Pmin_steer : float, default 60000
        Steering level upper pressure boundary [Pa].
        
    Pmax_steer : float, default 90000
        Steering level lower pressure boundary [Pa].

    interpolate : bool, default = True
        Set to True to interpolate vertical values as theta_v_mix.

    zgrid_position : str, default "midpoint"
        Vertical grid position ('midpoint' or 'edge').
    
    verbose : bool, default True
        If True print details.

    Returns
    -------
    ds : xr.Dataset
        Dataset containing all variables.
    """
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"))
    util.check_dataarray(P, "P", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(U, "U", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(V, "V", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(W, "W", required_dims=[dim_z, dim_y, dim_x])
    util.check_dataarray(theta_v, "theta_v", required_dims=[dim_z, dim_y, dim_x])
    if not (isinstance(hcp, (int, float)) and hcp == 0):
        util.check_dataarray(hcp, "hcp", required_dims=[dim_y, dim_x])
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST", required_dims=[dim_y, dim_x])
    if not (isinstance(DENS, (int, float)) and DENS == 0):
        util.check_dataarray(DENS, "DENS", required_dims=[dim_y, dim_x])
    util.check_positive(g=g, kstar=kstar)
    util.check_positive(Pmin_steer=Pmin_steer, Pmax_steer=Pmax_steer)
    if Pmin_steer >= Pmax_steer:
        raise ValueError(f"Pmin_steer ({Pmin_steer}) must be less than Pmax_steer ({Pmax_steer}).")
    util.check_type(interpolate, bool, "interpolate")
    util.check_option(zgrid_position, "zgrid_position", ["edge", "midpoint"])
    util.check_type(grid_staggered, bool, "grid_staggered")
    util.check_type(periodic, bool, "periodic")
    util.check_type(verbose, bool, "verbose")

    start_time = timeit.time()
    hcp_wape = hcp.mean(dim=[dim_y, dim_x]) if isinstance(hcp, xr.DataArray) else hcp
    WAPE_val = WAPE(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        theta_v = theta_v,
        DENS = DENS,
        hcp = hcp_wape,
        g = g,
        interpolate = interpolate,
        zgrid_position = zgrid_position,
        verbose = verbose
    )
    Cstar_val = Cstar(
        WAPE = WAPE_val,
        kstar = kstar,
        verbose = verbose
    )
    CDENS_val = CDENS( 
        U = U.isel({dim_z: 0}),
        V = V.isel({dim_z: 0}),
        DENS = DENS,
        GUST = GUST,
        verbose = verbose
    )
    Uscl, Vscl = UVscl(
        dim_x = dim_x, 
        dim_y = dim_y, 
        dim_z = dim_z, 
        U = U,
        V = V,
        hcp = hcp, 
        DENS = DENS, 
        zgrid_position = zgrid_position,
        verbose = verbose
    )
    Usteer, Vsteer = UVsteer(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        P = P,
        U = U,
        V = V,
        Pmin = Pmin_steer,
        Pmax = Pmax_steer,
        zgrid_position = zgrid_position,
        verbose = verbose
    )
    WGUSTmean, WGUSTmax = WGUST(
        dim_z = dim_z,
        W = W,
        hcp = hcp,
        DENS = DENS,
        GUST = GUST,
        verbose = verbose
    )
    dgust, _ = compute_gust_width(
        dim_x = dim_x,
        dim_y = dim_y,
        GUST = GUST,
    )
    if isinstance(dgust, xr.DataArray):
        dgust.attrs = {"long_name": "Average gust width", "units": "m"}
        dgust = dgust.rename("dgust")
    elif dgust is not None and not isinstance(dgust, xr.DataArray):
        dgust = xr.DataArray(
            data = dgust,
            name = "dgust",
            attrs = {
                "long_name": "Average gust width",
                "units" : "m"
            }
        )
    vortx, vorty, vortz = vorticity(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        U = U,
        V = V,
        W = W,
        grid_staggered = grid_staggered,
        periodic = periodic,
        verbose = verbose,
    )
    vars_to_merge = [
        WAPE_val, Cstar_val, CDENS_val, Uscl, Vscl, 
        Usteer, Vsteer,
        WGUSTmean, WGUSTmax, dgust,
        vortx, vorty, vortz
    ]
    dataset = xr.merge([v for v in vars_to_merge if isinstance(v, (xr.DataArray, xr.Dataset))], join="outer")
    
    end_time = timeit.time()
    print(f"Total time: ({end_time - start_time:.2f}s)")

    return dataset


def fields_alltimes(
    dim_x: str,
    dim_y: str,
    dim_z: str,
    dim_time: str,
    P: xr.DataArray,
    U: xr.DataArray,
    V: xr.DataArray,
    W: xr.DataArray,
    theta_v: xr.DataArray,
    hcp: xr.DataArray,
    GUST: xr.DataArray,
    DENS: xr.DataArray,
    g: float = 9.81,
    kstar: float = 1,
    Pmin_steer : float = 60000,
    Pmax_steer: float = 90000,
    interpolate: bool = True,
    zgrid_position: str = "midpoint",
    grid_staggered: bool = True,
    periodic: bool = True,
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

    theta_v : xr.DataArray, shape(time, z, y, x)
        Virtual potential temperature [K].

    hcp : xr.DataArray, shape(time, y, x)
        Altitude [m] where the virtual potential temperature 
        "theta_v" in cold pools is equal to the virtual potential 
        temperature mass-weighted average in the environment 
        mixed layer "theta_v_env_mix".
        
    GUST : xr.DataArray, shape(time, y, x)
        Gust front mask, can be labeled or not.

    DENS : xr.DataArray, shape(time, y, x)
        Density currents mask, can be labeled or not.

    g : float, default = 9.81
        Gravitationnal constant [m/s2].

    kstar : float, default = 0.6
        Cstar constant.

    Pmin_steer : float, default 60000
        Steering level upper pressure boundary [Pa].
        
    Pmax_steer : float, default 90000
        Steering level lower pressure boundary [Pa].

    interpolate : bool, default = True
        Set to True to interpolate vertical values as theta_v_mix.

    zgrid_position : str, default "midpoint"
        Vertical grid position ('midpoint' or 'edge').
    
    verbose : bool, default True
        If True print details.

    progress_bar : bool, default True
        If True and verbose True print progress_bar.

    Returns
    -------
    ds : xr.Dataset
        Dataset containing all variables.
    """
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"), (dim_time, "dim_time"))
    util.check_dataarray(P, "P", required_dims=[dim_time, dim_z, dim_y, dim_x])
    util.check_dataarray(U, "U", required_dims=[dim_time, dim_z, dim_y, dim_x])
    util.check_dataarray(V, "V", required_dims=[dim_time, dim_z, dim_y, dim_x])
    util.check_dataarray(W, "W", required_dims=[dim_time, dim_z, dim_y, dim_x])
    util.check_dataarray(theta_v, "theta_v", required_dims=[dim_time, dim_z, dim_y, dim_x])
    if not (isinstance(hcp, (int, float)) and hcp == 0):
        util.check_dataarray(hcp, "hcp", required_dims=[dim_time, dim_y, dim_x])
    if not (isinstance(GUST, (int, float)) and GUST == 0):
        util.check_dataarray(GUST, "GUST", required_dims=[dim_time, dim_y, dim_x])
    if not (isinstance(DENS, (int, float)) and DENS == 0):
        util.check_dataarray(DENS, "DENS", required_dims=[dim_time, dim_y, dim_x])
    util.check_positive(g=g, kstar=kstar)
    util.check_positive(Pmin_steer=Pmin_steer, Pmax_steer=Pmax_steer)
    if Pmin_steer >= Pmax_steer:
        raise ValueError(f"Pmin_steer ({Pmin_steer}) must be less than Pmax_steer ({Pmax_steer}).")
    util.check_type(interpolate, bool, "interpolate")
    util.check_option(zgrid_position, "zgrid_position", ["edge", "midpoint"])
    util.check_type(grid_staggered, bool, "grid_staggered")
    util.check_type(periodic, bool, "periodic")
    util.check_type(verbose, bool, "verbose")
    util.check_type(progress_bar, bool, "progress_bar")

    start_time = timeit.time()
    hcp_wape = hcp.mean(dim=[dim_y, dim_x]) if isinstance(hcp, xr.DataArray) else hcp
    WAPE = WAPE_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time,
        theta_v = theta_v,
        DENS = DENS,
        hcp = hcp_wape,
        g = g,
        interpolate = interpolate,
        zgrid_position = zgrid_position,
        verbose = verbose,
        progress_bar = progress_bar,
    )
    Cstar = Cstar_alltimes(
        dim_time = dim_time,
        WAPE = WAPE,
        kstar = kstar, 
        verbose = verbose,
        progress_bar = progress_bar,
    )
    Uscl, Vscl = UVscl_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time, 
        U = U,
        V = V,
        hcp = hcp, 
        DENS = DENS, 
        zgrid_position = zgrid_position,
        verbose = verbose,
        progress_bar = progress_bar,
    )
    Usteer, Vsteer = UVsteer_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time,
        P = P,
        U = U,
        V = V,
        Pmin = Pmin_steer,
        Pmax = Pmax_steer,
        zgrid_position = zgrid_position,
        verbose = verbose,
        progress_bar = progress_bar,
    )
    CDENS = CDENS_alltimes(
        dim_time = dim_time,
        U = U.isel({dim_z: 0}),
        V = V.isel({dim_z:0}),
        DENS = DENS,
        GUST = GUST, 
        verbose = verbose,
        progress_bar = progress_bar,
    )
    WGUSTmean, WGUSTmax = WGUST_alltimes(
        dim_time = dim_time,
        dim_z = dim_z,
        W = W,
        hcp = hcp,
        DENS = DENS,
        GUST = GUST,
        verbose = verbose,
        progress_bar = progress_bar,
    )
    dgust = compute_gust_width_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_time = dim_time,
        GUST = GUST,
        verbose = verbose,
        progress_bar = progress_bar,
    )
    vortx, vorty, vortz = vorticity_alltimes(
        dim_x = dim_x,
        dim_y = dim_y,
        dim_z = dim_z,
        dim_time = dim_time,
        U = U,
        V = V,
        W = W,
        grid_staggered = grid_staggered,
        periodic = periodic,
        verbose = verbose,
        progress_bar = progress_bar,
    )
    vars_to_merge = [
        WAPE, Cstar, CDENS, Uscl, Vscl, 
        Usteer, Vsteer,
        WGUSTmean, WGUSTmax, dgust,
        vortx, vorty, vortz
    ]
    dataset = xr.merge([v for v in vars_to_merge if isinstance(v, (xr.DataArray, xr.Dataset))], join="outer")
    
    return dataset
