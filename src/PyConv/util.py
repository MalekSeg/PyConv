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
def _dsu_find_nb(parent, i):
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
def _dsu_union_nb(parent, i, j):
    """Unites sets containing labels `i` and `j`."""
    ri = _dsu_find_nb(parent, i)
    rj = _dsu_find_nb(parent, j)
    if ri != rj:
        parent[rj] = ri


@nb.njit(fastmath=True)
def _numba_merge_labels_nb(labels):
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
                _dsu_union_nb(parent, cur, labels[y, x + 1])
            # Downward neighbors
            if y + 1 < ny:
                if labels[y + 1, x] != 0:
                    _dsu_union_nb(parent, cur, labels[y + 1, x])
                if x + 1 < nx and labels[y + 1, x + 1] != 0:
                    _dsu_union_nb(parent, cur, labels[y + 1, x + 1])
                if x - 1 >= 0 and labels[y + 1, x - 1] != 0:
                    _dsu_union_nb(parent, cur, labels[y + 1, x - 1])

    # Apply root labels to all pixels
    new_labels = np.empty((ny, nx), dtype=labels.dtype)
    for y in range(ny):
        for x in range(nx):
            if labels[y, x] != 0:
                new_labels[y, x] = _dsu_find_nb(parent, labels[y, x])
            else:
                new_labels[y, x] = 0

    return new_labels


@nb.njit(fastmath=True)
def _numba_merge_labels_periodic_nb(labels):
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
            _dsu_union_nb(parent, l_lbl, r_lbl)

    # Connect top (y=0) and bottom (y=ny-1) edges
    for x in range(nx):
        t_lbl = labels[0, x]
        b_lbl = labels[ny - 1, x]
        if t_lbl != 0 and b_lbl != 0:
            _dsu_union_nb(parent, t_lbl, b_lbl)

    # Apply root labels
    new_labels = np.empty((ny, nx), dtype=labels.dtype)
    for y in range(ny):
        for x in range(nx):
            if labels[y, x] != 0:
                new_labels[y, x] = _dsu_find_nb(parent, labels[y, x])
            else:
                new_labels[y, x] = 0

    return new_labels


def _merge_labels(labels):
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
        return _numba_merge_labels_nb(labels_np)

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
        print(f"_merge_labels failed\n{traceback.format_exc()}")
        return


def _merge_labels_periodic(labels):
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
        return _numba_merge_labels_periodic_nb(labels_np)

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


def _keep_touching_labels(A: xr.DataArray, B: xr.DataArray):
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


def _dz(z: xr.DataArray, add_0: bool = True, units: str = ""):
    """
    Compute height difference between each altitude, accounting for the first layer z0 != 0.

    Parameters
    ----------
    z : xr.DataArray shape(z)
        Altitude values.
    
    add_0 : bool, default True
        If True and array first value isn't 0 then concatenate the 0 value.

    units : str
        Set dz.attrs.units to "units" if not given in z.attrs
    
    Returns
    -------
    dz : xr.DataArray, shape(z)
        Height difference between each altitude, accounting for the first layer z0 =/= 0
    """
    if isinstance(z, xr.DataArray):
        dz_tmp = z.diff(dim=z.name)

        if (z[0] != 0) and (add_0 is True):
            dz_vals = np.concatenate(([0.0], dz_tmp.values))
        else:
            dz_vals = dz_tmp

        return xr.DataArray(
            data    = dz_vals,
            dims    = z.dims,
            attrs   = {"units": z.attrs.get("units", units)},
            name    = "dz",
        ).round(3)

    z = np.asarray(z)
    dz_tmp = np.diff(z)

    if (z[0] != 0) and (add_0 is True):
        dz_vals = np.concatenate(([0.0], dz_tmp))
    else:
        dz_vals = dz_tmp

    return np.round(dz_vals, 3)


