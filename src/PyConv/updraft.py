import time as timeit
import traceback
import numpy as np
import xarray as xr
from scipy.ndimage import label
from PyConv import util


def _updraft_2d(
    mask_2d: np.ndarray,
    cell_area: np.ndarray | None = None,
    domain_area: float | None = None,
    merge: bool = False,
    periodic: bool = False,
) -> tuple[np.ndarray, int, float, float, float, float]:
    """Label a 2D updraft binary mask and compute cluster counts and area statistics."""
    if not np.any(mask_2d):
        return np.zeros(mask_2d.shape, dtype=np.int32), 0, 0.0, 0.0, 0.0, 0.0

    updraft_labeled, _ = label(mask_2d)
    if merge:
        up_arr = util.merge_labels(updraft_labeled)
        if periodic:
            up_arr = util.merge_labels_periodic(up_arr)
    else:
        up_arr = updraft_labeled

    up_np = np.asarray(up_arr, dtype=np.int32)
    labels = np.unique(up_np)
    labels = labels[labels != 0]
    nUP = int(len(labels))
    if nUP == 0:
        return up_np, 0, 0.0, 0.0, 0.0, 0.0

    if cell_area is not None:
        tot_area = max(float(domain_area), 1e-12) if domain_area is not None else max(float(cell_area.sum()), 1e-12)
        sUP = np.bincount(up_np.ravel(), weights=cell_area.ravel())[labels]
    else:
        tot_area = max(float(mask_2d.size), 1e-12)
        sUP = np.bincount(up_np.ravel())[labels]

    dUP = float(nUP / tot_area)
    return up_np, nUP, dUP, float(sUP.sum()), float(sUP.mean()), float(sUP.std())


def _extract_at_pressure_block(p_z: np.ndarray, *fields_z: np.ndarray, target_pressure: float):
    """NumPy block kernel extracting variable(s) along trailing z-axis at closest P level."""
    k = np.argmin(np.abs(p_z - target_pressure), axis=-1)
    idx = k[..., np.newaxis]
    out = [np.take_along_axis(fld, idx, axis=-1)[..., 0] for fld in fields_z]
    # xr.apply_ufunc expects a plain ndarray when output_core_dims has length 1, or a tuple for >1
    return out[0] if len(out) == 1 else tuple(out)


def _extract_at_pressure(dim_z: str, P: xr.DataArray, fields: list[xr.DataArray], target_pressure: float):
    """
    Lazily extract each field at the vertical level closest to ``target_pressure``.

    Fast path: if ``P`` is a 1D vertical profile ``P(dim_z)``, index directly instead of
    scanning the full 3D/4D volume. Otherwise use ``xr.apply_ufunc`` with ``dim_z`` as the
    sole core dimension so horizontal and time Dask chunks remain parallel.
    """
    if P.ndim == 1 and dim_z in P.dims:
        k_idx = int(np.abs(P.values - target_pressure).argmin())
        return tuple(f.isel({dim_z: k_idx}, drop=True) for f in fields)

    p_c = util.ensure_core_dim_unchunked(P, [dim_z])
    fields_c = [util.ensure_core_dim_unchunked(f, [dim_z]) for f in fields]
    res = xr.apply_ufunc(
        lambda p_arr, *f_arrs: _extract_at_pressure_block(p_arr, *f_arrs, target_pressure=target_pressure),
        p_c,
        *fields_c,
        input_core_dims=[[dim_z]] + [[dim_z]] * len(fields_c),
        output_core_dims=[[]] * len(fields_c),
        dask="parallelized",
        output_dtypes=[f.dtype if np.issubdtype(f.dtype, np.floating) else float for f in fields_c],
        dask_gufunc_kwargs={"allow_rechunk": True},
    )
    return (res,) if len(fields_c) == 1 else res


def updraft(
    dim_x: str | None = None,
    dim_y: str | None = None,
    dim_z: str | None = None,
    P: xr.DataArray | None = None,
    W: xr.DataArray | None = None,
    method: str = "Tompkins",
    periodic: bool = False,
    merge: bool = False,
    xgrid_position: str = "edge",
    ygrid_position: str = "edge",
    verbose: bool = True,
    test: bool = False,
    mask_updraft: xr.DataArray | np.ndarray | None = None,
    x: np.ndarray | xr.DataArray | None = None,
    y: np.ndarray | xr.DataArray | None = None,
):
    """
    Detect and label convective updraft objects for single-timestep (2D/3D) or
    multi-timestep (3D/4D) fields, lazily with Dask when inputs are chunked.

    Two input modes are supported:
    1. From 3D/4D vertical velocity ``W`` (and pressure ``P`` when ``method="Tompkins"``):
       - ``method="Tompkins"`` (Tompkins & Semie 2017): ``W > 1.0 m/s`` at 730 hPa
       - ``method="W"``: ``W >= 1.0 m/s`` at 2000 m
    2. From a precomputed 2D ``(y, x)`` or batched ``(time, y, x)`` ``mask_updraft``.

    Returns
    -------
    UP : xr.DataArray or np.ndarray
        Labeled updraft contours (0 = background).
    nUP, dUP, sUPtot, sUPavg, sUPstd : xr.DataArray or float
        Cluster count, spatial density [/m2 or /px], total area, mean area, and std area.
    """
    util.check_type(periodic, bool, "periodic")
    util.check_type(merge, bool, "merge")
    util.check_option(xgrid_position, ("edge", "midpoint"), "xgrid_position")
    util.check_option(ygrid_position, ("edge", "midpoint"), "ygrid_position")
    util.check_type(verbose, bool, "verbose")
    try:
        # Mode 2: precomputed binary mask (2D np.ndarray or 2D/N-D xr.DataArray)
        if mask_updraft is not None and W is None:
            util.check_type(mask_updraft, (np.ndarray, xr.DataArray, list), "mask_updraft")
            if x is not None:
                util.check_type(x, (xr.DataArray, np.ndarray, list, tuple), "x")
            if y is not None:
                util.check_type(y, (xr.DataArray, np.ndarray, list, tuple), "y")

            if isinstance(mask_updraft, (np.ndarray, list)):
                mask_np = np.asarray(mask_updraft)
                if x is not None and y is not None:
                    cell_area = util.compute_cell_area(x=x, y=y, xgrid_position=xgrid_position, ygrid_position=ygrid_position)
                    domain_area = max(float(cell_area.sum()), 1e-12)
                else:
                    cell_area, domain_area = None, float(mask_np.size)
                return _updraft_2d(mask_np, cell_area=cell_area, domain_area=domain_area, merge=merge, periodic=periodic)

            core_y = dim_y if dim_y is not None else mask_updraft.dims[-2]
            core_x = dim_x if dim_x is not None else mask_updraft.dims[-1]
            x_coord = x if x is not None else (mask_updraft[core_x].values if core_x in mask_updraft.coords else None)
            y_coord = y if y is not None else (mask_updraft[core_y].values if core_y in mask_updraft.coords else None)
            if x_coord is not None and y_coord is not None:
                cell_area = util.compute_cell_area(
                    x=x_coord, y=y_coord, xgrid_position=xgrid_position, ygrid_position=ygrid_position
                )
                domain_area = max(float(cell_area.sum()), 1e-12)
                area_unit, dens_unit = "m2", "/m2"
            else:
                cell_area, domain_area = None, None
                area_unit, dens_unit = "px", "/px"

            mask_ready = util.ensure_core_dim_unchunked(mask_updraft, [core_y, core_x])
            UP, nUP, dUP, sUPtot, sUPavg, sUPstd = xr.apply_ufunc(
                lambda m: _updraft_2d(m, cell_area=cell_area, domain_area=domain_area, merge=merge, periodic=periodic),
                mask_ready,
                input_core_dims=[[core_y, core_x]],
                output_core_dims=[[core_y, core_x], [], [], [], [], []],
                dask="parallelized",
                vectorize=True,
                output_dtypes=[np.int32, int, float, float, float, float],
                dask_gufunc_kwargs={"allow_rechunk": True},
            )
            UP = UP.rename("UP").assign_attrs({"long_name": "Updrafts contours", "units": ""})
            nUP = nUP.rename("nUP").assign_attrs({"long_name": "Number of updrafts", "units": ""})
            dUP = dUP.rename("dUP").assign_attrs({"long_name": "Updrafts spatial density", "units": dens_unit})
            sUPtot = sUPtot.rename("sUPtot").assign_attrs({"long_name": "Total area of updrafts", "units": area_unit})
            sUPavg = sUPavg.rename("sUPavg").assign_attrs({"long_name": "Mean area per updraft", "units": area_unit})
            sUPstd = sUPstd.rename("sUPstd").assign_attrs({"long_name": "Standard deviation of area per updraft", "units": area_unit})
            return UP, nUP, dUP, sUPtot, sUPavg, sUPstd

        # Mode 1: detect updrafts from 3D/4D W (and P for Tompkins method)
        util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"))
        util.check_dataarray(W, "W", required_dims=[dim_x, dim_y, dim_z])
        util.check_option(method, ("Tompkins", "W"), "method")
        if method == "Tompkins":
            util.check_dataarray(P, "P", required_dims=[dim_z])

        show_timer = util.should_log_time(verbose, P, W)
        if show_timer:
            start_time = timeit.time()
            print(f"Updrafts ({method})...", end="\r")

        x_da = W[dim_x]
        y_da = W[dim_y]
        z_da = W[dim_z]

        if method == "Tompkins":
            pressure = 73000.0  # [Pa]
            (W_level,) = _extract_at_pressure(dim_z, P, [W], pressure)
            mask_da = W_level > 1.0  # [m/s]
            if test:
                return mask_da
            if util.is_dask(P):
                level_desc = f"{pressure / 100:.0f} hPa"
            else:
                z_index = np.abs(P - pressure).argmin(dim=dim_z)
                level_desc = f"mean altitude: {float(np.mean(z_da.isel({dim_z: z_index}))):.2f}m"
        else:
            altitude = 2000.0
            mask_da = W.sel({dim_z: altitude}, method="nearest") >= 1.0
            method = "W at 2000m"
            if test:
                return mask_da
            level_desc = f"mean altitude: {altitude:.2f}m"

        cell_area = util.compute_cell_area(
            x=x_da.values, y=y_da.values, xgrid_position=xgrid_position, ygrid_position=ygrid_position
        )
        domain_area = max(float(cell_area.sum()), 1e-12)

        mask_ready = util.ensure_core_dim_unchunked(mask_da, [dim_y, dim_x])
        UP, nUP, dUP, sUPtot, sUPavg, sUPstd = xr.apply_ufunc(
            lambda m: _updraft_2d(m, cell_area=cell_area, domain_area=domain_area, merge=merge, periodic=periodic),
            mask_ready,
            input_core_dims=[[dim_y, dim_x]],
            output_core_dims=[[dim_y, dim_x], [], [], [], [], []],
            dask="parallelized",
            vectorize=True,
            output_dtypes=[np.int32, int, float, float, float, float],
            dask_gufunc_kwargs={"allow_rechunk": True},
        )

        UP = UP.rename("UP").assign_attrs({"long_name": f"Updrafts contours ({method}, {level_desc})", "units": ""})
        nUP = nUP.rename("nUP").assign_attrs({"long_name": f"Number of updrafts ({method}, {level_desc})", "units": ""})
        dUP = dUP.rename("dUP").assign_attrs({"long_name": f"Updrafts spatial density ({method}, {level_desc})", "units": "/m2"})
        sUPtot = sUPtot.rename("sUPtot").assign_attrs({"long_name": f"Total area of updrafts ({method}, {level_desc})", "units": "m2"})
        sUPavg = sUPavg.rename("sUPavg").assign_attrs({"long_name": f"Mean area per updraft ({method}, {level_desc})", "units": "m2"})
        sUPstd = sUPstd.rename("sUPstd").assign_attrs({"long_name": f"Standard deviation of area per updraft ({method}, {level_desc})", "units": "m2"})

        if show_timer:
            print(f"Updrafts ({method}, {level_desc})... Done \t({timeit.time() - start_time:.2f}s)")

        return UP, nUP, dUP, sUPtot, sUPavg, sUPstd
    except Exception:
        print(f"updraft failed\n{traceback.format_exc()}")
        return None, None, None, None, None, None


def Mb(
    updraft: xr.DataArray,
    rho: xr.DataArray,
    W: xr.DataArray,
    dim_z: str | None = None,
    zmin: float = 0.0,
    zmax: float = 15000.0,
    verbose: bool = True,
):
    """
    Compute convective mass flux ``Mb = rho * W * cell_area`` inside updraft objects
    for single-timestep (3D) or multi-timestep (4D) DataArrays, lazily with Dask.

    When a vertical dimension is present (passed via ``dim_z`` or inferred from
    ``rho.dims`` excluding ``updraft``'s horizontal dims), ``rho`` and ``W`` are sliced
    to ``[zmin, zmax]`` beforehand.
    """
    util.check_dataarray(updraft, "updraft")
    util.check_dataarray(rho, "rho")
    util.check_dataarray(W, "W")
    if dim_z is not None:
        util.check_dim_names((dim_z, "dim_z"))
    util.check_type(verbose, bool, "verbose")
    try:
        show_timer = util.should_log_time(verbose, updraft, rho, W)
        if show_timer:
            start_time = timeit.time()
            print("Mb...", end="\r")

        dim_y = updraft.dims[-2] if len(updraft.dims) >= 2 else "y"
        dim_x = updraft.dims[-1] if len(updraft.dims) >= 1 else "x"

        # Infer vertical dimension if not explicitly supplied
        if dim_z is None:
            for cand in ("z", "zt", "height"):
                if cand in rho.dims and cand in W.dims and cand not in (dim_y, dim_x):
                    dim_z = cand
                    break

        rho_sel, W_sel = rho, W
        if dim_z is not None and dim_z in rho.dims and dim_z in W.dims:
            z_coord = rho[dim_z]
            z0 = float(rho.sel({dim_z: zmin}, method="nearest")[dim_z].values)
            z1 = float(rho.sel({dim_z: zmax}, method="nearest")[dim_z].values)
            z_slice = slice(z0, z1) if float(z_coord[0].values) <= float(z_coord[-1].values) else slice(z1, z0)
            rho_sel = rho.sel({dim_z: z_slice})
            W_sel = W.sel({dim_z: z_slice})

        dx = float(np.abs(updraft.coords[dim_x].diff(dim_x).mean()))
        dy = float(np.abs(updraft.coords[dim_y].diff(dim_y).mean()))
        S = dx * dy

        Mb_out = (rho_sel * W_sel * S).where(updraft != 0, 0.0)
        Mb_out = Mb_out.rename("Mb").assign_attrs({"long_name": "Deep convective mass flux", "units": "kg/s"})

        if show_timer:
            print(f"Mb... Done\t({timeit.time() - start_time:.2f}s)")

        return Mb_out
    except Exception:
        print("Mb failed")
        traceback.print_exc()
        return None
