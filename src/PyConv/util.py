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

        # =====================================================================
        # ANCIENT CODE (Kept for reference)
        # =====================================================================
        # ny, nx = labels.shape
        # new_labels = np.copy(labels)
        #
        # # Union-Find structure
        # parent = {}
        #
        # def find(label):    # Search label's root
        #     if parent[label] != label:
        #         parent[label] = find(parent[label])
        #     return parent[label]
        #
        # def union(label1, label2):  # Merge label1 & label2 if they share the same root
        #     root1, root2 = find(label1), find(label2)
        #     if root1 != root2:
        #         parent[root2] = root1
        #
        # # Initialize each label as its root (except 0 = background)
        # unique_labels = np.unique(labels)
        # for label_id in unique_labels:
        #     if label_id != 0:
        #         parent[label_id] = label_id
        #
        # # Define 8-connected neighbor offsets
        # neighbors = [(-1, -1), (-1, 0), (-1, 1),
        #              ( 0, -1),          ( 0, 1),
        #              ( 1, -1), ( 1, 0), ( 1, 1)]
        #
        # # Traverse each pixel and check 8-connected neighbors
        # for y in range(ny):
        #     for x in range(nx):
        #         current_label = labels[y, x]
        #         if current_label == 0:
        #             continue
        #         for dy, dx in neighbors:
        #             ny_idx = y + dy
        #             nx_idx = x + dx
        #             if 0 <= ny_idx < ny and 0 <= nx_idx < nx:
        #                 neighbor_label = labels[ny_idx, nx_idx]
        #                 if neighbor_label != 0: # If neighbor has label =! 0, union
        #                     union(current_label, neighbor_label)
        #
        # # Apply the merged labels
        # for y in range(ny):
        #     for x in range(nx):
        #         if labels[y, x] != 0:
        #             new_labels[y, x] = find(labels[y, x])
        #
        # return new_labels
        # =====================================================================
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

        # =====================================================================
        # ANCIENT CODE (Kept for reference)
        # =====================================================================
        # ny, nx = labels.shape
        #
        # # Copy of the input labels array
        # new_labels = np.copy(labels)
        #
        # # Union-Find structure
        # parent = {}
        #
        # def find(label):
        #     """Finds the root label of the given label with path compression."""
        #     if parent[label] != label:
        #         parent[label] = find(parent[label])
        #     return parent[label]
        #
        # def union(label1, label2):
        #     """Unites two labels under the same root."""
        #     root1, root2 = find(label1), find(label2)
        #     if root1 != root2:
        #         parent[root2] = root1
        #
        # # Initialize parent dictionary
        # unique_labels = np.unique(labels)
        # for label in unique_labels:
        #     if label != 0:
        #         parent[label] = label  # Each label is its own root at the start
        #
        # # Connect left and right edges
        # for y in range(ny):
        #     left_label, right_label = labels[y, 0], labels[y, -1]
        #     if left_label != 0 and right_label != 0:
        #         union(left_label, right_label)
        #
        # # Connect top and bottom edges
        # for x in range(nx):
        #     top_label, bottom_label = labels[0, x], labels[-1, x]
        #     if top_label != 0 and bottom_label != 0:
        #         union(top_label, bottom_label)
        #
        # # Apply the updated label mapping
        # for y in range(ny):
        #     for x in range(nx):
        #         if labels[y, x] != 0:
        #             new_labels[y, x] = find(labels[y, x])
        #
        # return new_labels
        # =====================================================================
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
    # Checks A and B dims
    if A.shape != B.shape:
        raise ValueError("A and B must have same dims.")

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

    return dy[:, np.newaxis] * dx[np.newaxis, :]  # (ny, nx)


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
    if isinstance(coord, xr.DataArray) and dim is not None and dim in coord.dims:
        return int(np.abs(coord - target).argmin(dim=dim).item())

    vals = coord.values if isinstance(coord, xr.DataArray) else np.asarray(coord)
    return int(np.argmin(np.abs(vals - target)))



