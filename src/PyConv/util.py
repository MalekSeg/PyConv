import numpy as np
import numba as nb
import xarray as xr
import traceback
from scipy.ndimage import binary_dilation, label
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def log_error(custom_message, exception, file):
    """
    Log an error with a custom message, exception details, and the script file name.

    Parameters
    ----------
    custom_message : str
        The custom error message to log.
    exception : Exception
        The exception instance to log.
    file : str
        The filename of the script where the error occurred.

    Returns
    -------
    None
        This function logs the error but does not return anything.
    """
    try:
        tb = traceback.extract_tb(exception.__traceback__)
        relevant_frame = None

        # Try to find the first occurrence of the file in the traceback
        for frame in tb:
            if file in frame.filename:
                relevant_frame = frame
                break

        if relevant_frame:
            # Log the error with the relevant file and line information
            print(
                f"{custom_message}: {exception} "
                f"(File {relevant_frame.filename}, line {relevant_frame.lineno})"
            )
        else:
            # If the file is not found, log the entire traceback
            print(f"{custom_message}: {exception}")
            print("Full traceback:")
            traceback.print_tb(exception.__traceback__)
    except Exception as e:
        # Handle unexpected errors in logging itself
        print("Error in log_error function:")
        print(e)


# =============================================================================
# Defensive Parameter Validation Helpers
# =============================================================================

def check_type(val, expected_type, name: str = "", allow_none: bool = False):
    """
    Validate that `val` is of type `expected_type` (or tuple of types).
    Raises TypeError if invalid.
    Accepts both (val, expected_type, name) and (val, name, expected_type).
    """
    if isinstance(expected_type, str) and (isinstance(name, (type, tuple)) or hasattr(name, "__origin__")):
        expected_type, name = name, expected_type
    if val is None:
        if allow_none:
            return
        raise TypeError(f"Parameter '{name}' cannot be None.")
    if not isinstance(val, expected_type):
        if isinstance(expected_type, tuple):
            type_names = " or ".join(getattr(t, "__name__", str(t)) for t in expected_type)
        else:
            type_names = getattr(expected_type, "__name__", str(expected_type))
        raise TypeError(f"Parameter '{name}' must be of type {type_names}, got {type(val).__name__}.")


def check_dim_names(*dims):
    """
    Validate that all given dimension arguments are non-empty strings.
    Accepts:
      - check_dim_names((val1, "name1"), (val2, "name2"), ...)
      - check_dim_names([val1, val2], ["name1", "name2"])
    """
    if len(dims) == 2 and isinstance(dims[0], (list, tuple)) and isinstance(dims[1], (list, tuple)):
        dim_vals, param_names = dims
        for dim_val, param_name in zip(dim_vals, param_names):
            if not isinstance(dim_val, str) or not dim_val.strip():
                raise TypeError(f"Dimension parameter '{param_name}' must be a non-empty string, got {dim_val!r}.")
        return

    for item in dims:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            dim_val, param_name = item
            if not isinstance(dim_val, str) or not dim_val.strip():
                raise TypeError(f"Dimension parameter '{param_name}' must be a non-empty string, got {dim_val!r}.")
        else:
            raise TypeError(f"Invalid dimension check argument: {item!r}")


def check_dataarray(
    da,
    name: str,
    required_dims: list[str] | tuple[str, ...] | None = None,
    allow_none: bool = False
):
    """
    Validate that `da` is an xarray.DataArray and contains all `required_dims`.
    Empty or zero-valued masks are treated as valid arrays.
    """
    if da is None:
        if allow_none:
            return
        raise TypeError(f"Parameter '{name}' cannot be None.")
    if not isinstance(da, xr.DataArray):
        raise TypeError(f"Parameter '{name}' must be an xarray.DataArray, got {type(da).__name__}.")
    if required_dims:
        missing = [d for d in required_dims if d not in da.dims]
        if missing:
            raise ValueError(
                f"DataArray '{name}' is missing required dimension(s): {missing}. "
                f"Available dimensions: {list(da.dims)}."
            )


def check_dataset(
    ds,
    name: str,
    required_vars: list[str] | tuple[str, ...] | None = None,
    allow_none: bool = False
):
    """
    Validate that `ds` is an xarray.Dataset and contains all `required_vars`.
    """
    if ds is None:
        if allow_none:
            return
        raise TypeError(f"Parameter '{name}' cannot be None.")
    if not isinstance(ds, xr.Dataset):
        raise TypeError(f"Parameter '{name}' must be an xarray.Dataset, got {type(ds).__name__}.")
    if required_vars:
        missing = [v for v in required_vars if v not in ds.data_vars and v not in ds.coords]
        if missing:
            raise ValueError(
                f"Dataset '{name}' is missing required variable(s): {missing}. "
                f"Available variables: {list(ds.data_vars.keys())}."
            )


def check_ndarray(
    arr,
    name: str,
    min_ndim: int | None = None,
    max_ndim: int | None = None,
    ndim: int | None = None,
    allow_none: bool = False
):
    """
    Validate that `arr` is a numpy ndarray (or convertible array-like) with expected ndim.
    """
    if arr is None:
        if allow_none:
            return
        raise TypeError(f"Parameter '{name}' cannot be None.")
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"Parameter '{name}' must be a numpy.ndarray, got {type(arr).__name__}.")
    if ndim is not None:
        if arr.ndim != ndim:
            raise ValueError(f"Array '{name}' must have {ndim} dimension(s), got {arr.ndim}.")
    if min_ndim is not None and arr.ndim < min_ndim:
        raise ValueError(f"Array '{name}' must have at least {min_ndim} dimension(s), got {arr.ndim}.")
    if max_ndim is not None and arr.ndim > max_ndim:
        raise ValueError(f"Array '{name}' must have at most {max_ndim} dimension(s), got {arr.ndim}.")


def check_option(val, allowed, name: str = ""):
    """
    Validate that `val` is one of the `allowed` options.
    Accepts:
      - check_option(val, allowed, name)
      - check_option(val, name, allowed)
    """
    if isinstance(allowed, str) and isinstance(name, (list, tuple, set)):
        allowed, name = name, allowed
    if val not in allowed:
        raise ValueError(f"Invalid value for '{name}': {val!r}. Expected one of: {tuple(allowed)}.")


def check_positive(*args, allow_zero: bool = False, **kwargs):
    """
    Validate that numeric parameter(s) are strictly positive (or non-negative if allow_zero=True).
    Supports:
      - check_positive(val, name, allow_zero=False)
      - check_positive(param1=val1, param2=val2, allow_zero=False)
    """
    items = []
    if len(args) == 2 and isinstance(args[1], str):
        items.append((args[0], args[1]))
    elif len(args) == 1 and isinstance(args[0], (int, float, np.number)):
        items.append((args[0], "value"))
    for name, val in kwargs.items():
        items.append((val, name))

    for val, name in items:
        if val is None:
            raise TypeError(f"Parameter '{name}' cannot be None.")
        if isinstance(val, np.ndarray) and val.ndim == 0:
            val = val.item()
        if not isinstance(val, (int, float, np.number)):
            raise TypeError(f"Parameter '{name}' must be a numeric value, got {type(val).__name__}.")
        if allow_zero:
            if val < 0:
                raise ValueError(f"Parameter '{name}' must be non-negative (>= 0), got {val}.")
        else:
            if val <= 0:
                raise ValueError(f"Parameter '{name}' must be strictly positive (> 0), got {val}.")


def check_range(val, *args, **kwargs):
    """
    Validate that `val` is within the range [min_val, max_val].
    Supports:
      - check_range(val, min_val, max_val, name)
      - check_range(val, name, min_val, max_val)
    """
    name = "value"
    min_val, max_val = None, None
    if len(args) == 3:
        if isinstance(args[0], (int, float, np.number)) and isinstance(args[1], (int, float, np.number)):
            min_val, max_val, name = args[0], args[1], str(args[2])
        elif isinstance(args[0], str) and isinstance(args[1], (int, float, np.number)):
            name, min_val, max_val = args[0], args[1], args[2]
    elif len(args) == 2:
        min_val, max_val = args[0], args[1]
    name = kwargs.get("name", name)

    if val is None:
        raise TypeError(f"Parameter '{name}' cannot be None.")
    if isinstance(val, np.ndarray) and val.ndim == 0:
        val = val.item()
    if isinstance(min_val, np.ndarray) and min_val.ndim == 0:
        min_val = min_val.item()
    if isinstance(max_val, np.ndarray) and max_val.ndim == 0:
        max_val = max_val.item()
    if not isinstance(val, (int, float, np.number)):
        raise TypeError(f"Parameter '{name}' must be a numeric value, got {type(val).__name__}.")
    if min_val is not None and max_val is not None:
        if not (min_val <= val <= max_val):
            raise ValueError(f"Parameter '{name}' must be between {min_val} and {max_val}, got {val}.")


# =============================================================================
# High-Performance Label Merging (Numba Disjoint Set Union)
# =============================================================================

@nb.njit(fastmath=True)
def dsu_find_nb(parent, i):
    """Finds the representative root of label `i` with path compression."""
    root = i
    while root != parent[root]:
        root = parent[root]
    # Path compression: point all traversed nodes directly to root
    curr = i
    while curr != root:
        nxt = parent[curr]
        parent[curr] = root
        curr = nxt
    return root


@nb.njit(fastmath=True)
def dsu_union_nb(parent, i, j):
    """Unites sets containing labels `i` and `j`."""
    ri = dsu_find_nb(parent, i)
    rj = dsu_find_nb(parent, j)
    if ri != rj:
        parent[rj] = ri


@nb.njit(fastmath=True)
def numba_merge_labels_nb(labels):
    """Fast 8-connectivity adjacent label merger using Numba DSU."""
    ny, nx = labels.shape
    max_lbl = 0
    for y in range(ny):
        for x in range(nx):
            if labels[y, x] > max_lbl:
                max_lbl = labels[y, x]

    if max_lbl <= 1:
        return labels.copy()

    parent = np.arange(max_lbl + 1, dtype=np.int32)

    # Traverse and union 8-connected neighbors (right, down, down-right, down-left)
    for y in range(ny):
        for x in range(nx):
            cur = labels[y, x]
            if cur == 0:
                continue
            # Right neighbor
            if x + 1 < nx and labels[y, x + 1] != 0:
                dsu_union_nb(parent, cur, labels[y, x + 1])
            # Downward neighbors
            if y + 1 < ny:
                if labels[y + 1, x] != 0:
                    dsu_union_nb(parent, cur, labels[y + 1, x])
                if x + 1 < nx and labels[y + 1, x + 1] != 0:
                    dsu_union_nb(parent, cur, labels[y + 1, x + 1])
                if x - 1 >= 0 and labels[y + 1, x - 1] != 0:
                    dsu_union_nb(parent, cur, labels[y + 1, x - 1])

    # Apply root labels to all pixels
    new_labels = np.empty((ny, nx), dtype=labels.dtype)
    for y in range(ny):
        for x in range(nx):
            if labels[y, x] != 0:
                new_labels[y, x] = dsu_find_nb(parent, labels[y, x])
            else:
                new_labels[y, x] = 0

    return new_labels


@nb.njit(fastmath=True)
def numba_merge_labels_periodic_nb(labels):
    """Fast periodic boundary label merger using Numba DSU."""
    ny, nx = labels.shape
    max_lbl = 0
    for y in range(ny):
        for x in range(nx):
            if labels[y, x] > max_lbl:
                max_lbl = labels[y, x]

    if max_lbl <= 1:
        return labels.copy()

    parent = np.arange(max_lbl + 1, dtype=np.int32)

    # Connect left (x=0) and right (x=nx-1) edges
    for y in range(ny):
        l_lbl = labels[y, 0]
        r_lbl = labels[y, nx - 1]
        if l_lbl != 0 and r_lbl != 0:
            dsu_union_nb(parent, l_lbl, r_lbl)

    # Connect top (y=0) and bottom (y=ny-1) edges
    for x in range(nx):
        t_lbl = labels[0, x]
        b_lbl = labels[ny - 1, x]
        if t_lbl != 0 and b_lbl != 0:
            dsu_union_nb(parent, t_lbl, b_lbl)

    # Apply root labels
    new_labels = np.empty((ny, nx), dtype=labels.dtype)
    for y in range(ny):
        for x in range(nx):
            if labels[y, x] != 0:
                new_labels[y, x] = dsu_find_nb(parent, labels[y, x])
            else:
                new_labels[y, x] = 0

    return new_labels


def merge_labels(labels):
    """
    Merge diagonally and directly adjacent labels within the domain.
    Accelerated with Numba Disjoint Set Union (DSU) algorithm.

    Parameters
    ----------
    labels : np.ndarray, shape (x,y)
        2D array of labeled regions where "0" indicates no region identified.

    Returns
    -------
    new_labels : np.ndarray, shape (x,y)
        2D array with merged labels for all adjacent regions.
    """
    check_type(labels, (np.ndarray, xr.DataArray, list, tuple), "labels")
    try:
        # High-performance Numba implementation
        labels_np = np.asarray(labels)
        if labels_np.ndim == 2:
            return numba_merge_labels_nb(labels_np)
        elif labels_np.ndim == 3:
            out = np.empty_like(labels_np)
            for t in range(labels_np.shape[0]):
                out[t] = numba_merge_labels_nb(labels_np[t])
            return out
        return labels_np
    except Exception:
        print(f"merge_labels failed\n{traceback.format_exc()}")
        return


def merge_labels_periodic(labels):
    """
    Merge labels across periodic boundaries to ensure continuity.
    This prevents counting objects multiple times at the periodic boundaries.
    Accelerated with Numba Disjoint Set Union (DSU) algorithm.

    Parameters
    ----------
    labels : np.ndarray, shape (x,y)
        2D array of labeled regions where "0" indicates background.

    Returns
    -------
    new_labels : np.ndarray, shape (x,y)
        2D array with merged labels, ensuring continuity across periodic boundaries.
    """
    check_type(labels, (np.ndarray, xr.DataArray, list, tuple), "labels")
    try:
        # High-performance Numba implementation
        labels_np = np.asarray(labels)
        if labels_np.ndim == 2:
            return numba_merge_labels_periodic_nb(labels_np)
        elif labels_np.ndim == 3:
            out = np.empty_like(labels_np)
            for t in range(labels_np.shape[0]):
                out[t] = numba_merge_labels_periodic_nb(labels_np[t])
            return out
        return labels_np
    except Exception:
        print(f"__merge_labels_periodic failed\n{traceback.format_exc()}")
        return


def keep_touching_labels(A: xr.DataArray, B: xr.DataArray):
    """
    Filter labels in A to keep only those that are touching labels in B.
    A and B must have the same dimensions and must be labeled arrays.

    Parameters
    ----------
    A : xr.DataArray or np.ndarray
        Labeled array A from which to filter labels.
    B : xr.DataArray or np.ndarray
        Labeled array B used for filtering. Only labels touching those in B will be kept in A.

    Returns
    -------
    A_filtered : np.ndarray
        Labeled array containing only the labels from A that are touching labels from B.
    """
    check_type(A, (xr.DataArray, np.ndarray), "A")
    check_type(B, (xr.DataArray, np.ndarray), "B")
    # Checks A and B dims
    if A.shape != B.shape:
        raise ValueError(f"Shape mismatch: 'A' has shape {A.shape} but 'B' has shape {B.shape}.")

    if isinstance(A, xr.DataArray):
        A_np = A.values
    else:
        A_np = A
    
    if isinstance(B, xr.DataArray):
        B_np = B.values
    else:
        B_np = B
    
    # Initialize filtered array (label 0 = background)
    A_filtered = np.zeros_like(A_np)
    
    # Initialize empty ensemble that will save A labels touching B labels
    labels_to_keep = set()

    # Define a 3x3 structuring element to check adjacency in 2D
    structure = np.array([[1, 1, 1],
                          [1, 1, 1],
                          [1, 1, 1]])
    
    # Loop on every B unique labels
    for label_b in np.unique(B_np):
        if label_b == 0:
            continue  # Ignore label 0 (background)

        # Boolean mask on current B label
        mask_b = B_np == label_b
        
        # Dilate mask_b to include adjacent pixels
        mask_b_dilated = binary_dilation(mask_b, structure=structure)

        # Find A labels touching current B label
        touching_labels = np.unique(A_np[mask_b_dilated])
        labels_to_keep.update(touching_labels)  # Save A labels touching B labels only
        
    # Checks if A values are part of the labels to keep
    # if True then keeps the value as it is
    # if False replaces the value by 0 (= background)
    A_filtered = np.where(np.isin(A_np, list(labels_to_keep)), A_np, 0)
    
    return A_filtered


def create_discrete_colormap(cmap="coolwarm", num_colors=10):
    """
    Create a discrete colormap from a continuous colormap.

    Parameters
    ----------
    cmap : str, optional
        The name of the continuous colormap to use. Default is "coolwarm".
    num_colors : int, optional
        The number of discrete colors to generate. Default is 10.

    Returns
    -------
    discrete_cmap : matplotlib.colors.ListedColormap
        The discrete colormap created from the specified continuous colormap.
    """
    check_type(cmap, str, "cmap")
    check_type(num_colors, (int, np.integer), "num_colors")
    check_positive(num_colors, "num_colors")
    if cmap not in plt.colormaps:
        raise ValueError(f"Colormap '{cmap}' is not registered in matplotlib.colormaps.")
    base = plt.colormaps[cmap]
    colors = base(np.linspace(0, 1, num_colors))
    return LinearSegmentedColormap.from_list(f"{cmap}_discrete", colors, N=num_colors)


def dz(
    z: xr.DataArray | np.ndarray,
    zgrid_position: str = "midpoint",
    z_bottom: float | None = 0.0,
    units: str = ""
) -> xr.DataArray | np.ndarray:
    """
    Compute vertical layer thicknesses (dz).

    Parameters
    ----------
    z : xr.DataArray or np.ndarray
        Altitude values.

    zgrid_position : str, default "midpoint"
        "midpoint" if z represents cell centers (layer interfaces are reconstructed).
        "edge" if z represents cell interfaces (layer thicknesses are computed via diff).

    z_bottom : float or None, default 0.0
        Surface altitude of the ground for the lowest cell interface when zgrid_position is "midpoint".
        If None or if z[0] < z_bottom, extrapolated from first layer spacing.

    units : str, default ""
        Default units for dz.attrs if not present in z.attrs.

    Returns
    -------
    dz : xr.DataArray or np.ndarray
        Layer thicknesses matching layer count.
    """
    check_type(z, (xr.DataArray, np.ndarray, list, tuple), "z")
    check_option(zgrid_position, ("midpoint", "edge"), "zgrid_position")
    if z_bottom is not None:
        check_type(z_bottom, (int, float, np.number), "z_bottom")

    is_xr = isinstance(z, xr.DataArray)
    z_vals = z.values if is_xr else np.asarray(z)

    if zgrid_position == "edge":
        # z already defines layer interfaces (N+1 points -> N layers)
        dz_vals = np.diff(z_vals)
    elif zgrid_position == "midpoint":
        # z defines layer centers (N points -> N layers)
        # Reconstruct layer interfaces between centers
        if len(z_vals) == 1:
            dz_vals = np.array([2.0 * z_vals[0]]) if z_bottom == 0.0 else np.array([z_vals[0]])
        else:
            if z_bottom is not None and z_vals[0] >= z_bottom:
                z_bot = z_bottom
            else:
                z_bot = z_vals[0] - (z_vals[1] - z_vals[0]) / 2.0

            z_edges = np.concatenate([
                [z_bot],
                (z_vals[1:] + z_vals[:-1]) / 2.0,
                [z_vals[-1] + (z_vals[-1] - z_vals[-2]) / 2.0]
            ])
            dz_vals = np.diff(z_edges)
    else:
        raise ValueError(f"Unknown zgrid_position '{zgrid_position}'. Expected 'midpoint' or 'edge'.")

    dz_vals = np.round(dz_vals, 3)

    if is_xr:
        return xr.DataArray(
            data    = dz_vals,
            dims    = z.dims,
            coords  = z.coords if len(dz_vals) == len(z_vals) else None,
            attrs   = {"units": z.attrs.get("units", units)},
            name    = "dz",
        )

    return dz_vals


def compute_cell_area(
    x: xr.DataArray | np.ndarray,
    y: xr.DataArray | np.ndarray,
    xgrid_position: str = "edge",
    ygrid_position: str = "edge"
) -> np.ndarray:
    """
    Compute 2D grid cell area array for a uniform or non-uniform grid.

    Parameters
    ----------
    x : xr.DataArray or np.ndarray
        1D coordinate array along x [m].

    y : xr.DataArray or np.ndarray
        1D coordinate array along y [m].

    xgrid_position : str, default "edge"
        "midpoint" if x represents cell centers (edges are reconstructed).
        "edge" if x represents cell interfaces.

    ygrid_position : str, default "edge"
        "midpoint" if y represents cell centers (edges are reconstructed).
        "edge" if y represents cell interfaces.

    Returns
    -------
    cell_area : np.ndarray, shape (ny, nx)
        2D array of cell areas [m²].
    """
    check_type(x, (xr.DataArray, np.ndarray, list, tuple), "x")
    check_type(y, (xr.DataArray, np.ndarray, list, tuple), "y")
    check_option(xgrid_position, ("edge", "midpoint"), "xgrid_position")
    check_option(ygrid_position, ("edge", "midpoint"), "ygrid_position")

    x_vals = x.values if isinstance(x, xr.DataArray) else np.asarray(x)
    y_vals = y.values if isinstance(y, xr.DataArray) else np.asarray(y)

    # Compute dx along x
    if xgrid_position == "edge":
        if len(x_vals) <= 1:
            dx = np.asarray(x_vals)
        else:
            diff_x = np.diff(x_vals)
            dx = np.append(diff_x, diff_x[-1])
    elif xgrid_position == "midpoint":
        if len(x_vals) <= 1:
            dx = np.asarray(x_vals)
        else:
            x_edges = np.concatenate([
                [x_vals[0] - (x_vals[1] - x_vals[0]) / 2.0],
                (x_vals[1:] + x_vals[:-1]) / 2.0,
                [x_vals[-1] + (x_vals[-1] - x_vals[-2]) / 2.0]
            ])
            dx = np.diff(x_edges)
    else:
        raise ValueError(f"Unknown xgrid_position '{xgrid_position}'. Expected 'midpoint' or 'edge'.")

    # Compute dy along y
    if ygrid_position == "edge":
        if len(y_vals) <= 1:
            dy = np.asarray(y_vals)
        else:
            diff_y = np.diff(y_vals)
            dy = np.append(diff_y, diff_y[-1])
    elif ygrid_position == "midpoint":
        if len(y_vals) <= 1:
            dy = np.asarray(y_vals)
        else:
            y_edges = np.concatenate([
                [y_vals[0] - (y_vals[1] - y_vals[0]) / 2.0],
                (y_vals[1:] + y_vals[:-1]) / 2.0,
                [y_vals[-1] + (y_vals[-1] - y_vals[-2]) / 2.0]
            ])
            dy = np.diff(y_edges)
    else:
        raise ValueError(f"Unknown ygrid_position '{ygrid_position}'. Expected 'midpoint' or 'edge'.")

    return np.abs(dy[:, np.newaxis] * dx[np.newaxis, :])  # (ny, nx)


def find_nearest_index(
    coord: xr.DataArray | np.ndarray,
    target: float,
    dim: str | None = None
) -> int:
    """
    Find the index of the nearest value in a coordinate array.
    Uses xarray argmin with dim if available, otherwise falls back to numpy.

    Parameters
    ----------
    coord : xr.DataArray or np.ndarray
        1D coordinate array.

    target : float
        Target value to find closest index for.

    dim : str or None, default None
        Dimension name if coord is an xr.DataArray with named dimension.
        If None or not in coord.dims, falls back to numpy.argmin directly.

    Returns
    -------
    idx : int
        Index of the closest value.
    """
    check_type(coord, (xr.DataArray, np.ndarray, list, tuple), "coord")
    check_type(target, (int, float, np.number), "target")
    if dim is not None:
        check_type(dim, str, "dim")

    if isinstance(coord, xr.DataArray) and dim is not None and dim in coord.dims:
        return int(np.abs(coord - target).argmin(dim=dim).item())

    vals = coord.values if isinstance(coord, xr.DataArray) else np.asarray(coord)
    return int(np.argmin(np.abs(vals - target)))



