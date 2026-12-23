import time
from collections import defaultdict
import dask
from dask.delayed import Delayed
from dask.diagnostics import Profiler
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


# =============================================================================
# Dask Detection, Timing & Evaluation Helpers
# =============================================================================

def is_dask(obj) -> bool:
    """
    Return ``True`` if ``obj`` is backed by Dask (lazy xarray or Dask collection).

    Checks ``xarray.DataArray`` and ``xarray.Dataset`` directly via their
    underlying ``.data`` arrays, then falls back to ``dask.is_dask_collection``
    so standalone ``dask.array.Array`` and ``dask.delayed.Delayed`` objects are
    also recognized.

    Parameters
    ----------
    obj : Any
        Object to inspect (e.g., ``xr.DataArray``, ``xr.Dataset``, ``np.ndarray``,
        Dask collection, scalar, or ``None``).

    Returns
    -------
    bool
        ``True`` if ``obj`` carries a Dask task graph, ``False`` otherwise.
    """
    if isinstance(obj, xr.DataArray):
        return hasattr(obj.data, "dask")
    if isinstance(obj, xr.Dataset):
        return any(hasattr(obj[v].data, "dask") for v in obj.data_vars)
    # Catch raw dask.array.Array, dask.delayed.Delayed, and other Dask collections
    return bool(dask.is_dask_collection(obj))


def should_log_time(verbose: bool, *objs) -> bool:
    """
    Decide whether a lazy-capable PyConv function should print its local timer.

    When inputs are Dask-backed, most PyConv functions only build a task graph
    and return in milliseconds; printing ``"... Done (0.00s)"`` for each step
    is misleading and clutters logs. Use :func:`dask_compute` instead to measure real
    execution time when the graph is evaluated. When all inputs are eager
    (in-memory NumPy or xarray arrays), the function runs immediately and its
    per-function timer stays enabled.

    Parameters
    ----------
    verbose : bool
        Caller-supplied verbosity flag. ``False`` always disables the timer.
    *objs : Any
        Input arrays or objects that govern whether execution is lazy.
        ``None`` values and non-array arguments are safely ignored.

    Returns
    -------
    bool
        ``True`` if ``verbose`` is truthy and none of ``objs`` is Dask-backed;
        ``False`` otherwise.
    """
    # Short-circuit before inspecting inputs when verbose output is disabled
    if not verbose:
        return False
    # Suppress per-function timers whenever any input will trigger lazy execution
    return not any(is_dask(obj) for obj in objs if obj is not None)


def _unwrap_xarray_store_finalize(obj):
    """
    Detach xarray's ``_finalize_store(writes, store)`` from a delayed write target.

    xarray's ``to_netcdf(..., compute=False)`` schedules ``store.close()`` inside a
    Dask worker task without acquiring ``NETCDF4_PYTHON_LOCK`` / ``HDF5_LOCK``.
    When evaluated jointly with other NetCDF4/HDF5-backed targets under Dask's
    threaded scheduler against a non-threadsafe libhdf5 build, closing the output
    store concurrently with active NetCDF4 reads can fail with
    ``RuntimeError: NetCDF: HDF error``. Detaching the finalizer lets all writes
    and reads execute fused in one Dask pass and closes the store on the main
    thread once all worker threads have finished.

    Parameters
    ----------
    obj : Any
        Candidate target passed to :func:`dask_compute`.

    Returns
    -------
    tuple
        ``(unwrapped_obj, store)`` where ``store`` is the xarray DataStore whose
        ``close()`` should run after ``dask.compute`` finishes, or ``(obj, None)``
        when ``obj`` is not an xarray delayed store finalizer.
    """
    if not isinstance(obj, Delayed):
        return obj, None
    try:
        from xarray.backends.api import _finalize_store
    except Exception:
        return obj, None

    graph = obj.__dask_graph__()
    try:
        task = graph[obj.key]
    except KeyError:
        return obj, None

    writes_key = None
    store = None
    if getattr(task, "func", None) is _finalize_store:
        task_args = getattr(task, "args", ())
        if len(task_args) == 2:
            writes_ref, store = task_args
            writes_key = getattr(writes_ref, "key", writes_ref)
    elif isinstance(task, tuple) and len(task) == 3 and task[0] is _finalize_store:
        writes_key, store = task[1], task[2]

    if writes_key is None or store is None or not hasattr(store, "close"):
        return obj, None
    if writes_key not in graph:
        return obj, None

    return Delayed(writes_key, graph), store


def _close_store_locked(store) -> None:
    """
    Close an xarray DataStore while holding its lock when available.

    Parameters
    ----------
    store : Any
        xarray DataStore object exposing a ``close()`` method and optional
        ``lock`` context manager.

    Returns
    -------
    None
        Closes the underlying file store in place.
    """
    lock = getattr(store, "lock", None)
    if lock is not None and hasattr(lock, "__enter__") and hasattr(lock, "__exit__"):
        with lock:
            store.close()
    else:
        store.close()


def dask_compute(
    *args,
    label: str = "",
    verbose: bool = True,
    profile: bool = False,
    top_n: int = 12,
    **kwargs,
):
    """
    Evaluate one or more lazy Dask objects in a single pass and log execution time.

    Acts as a drop-in wrapper around ``dask.compute(*args, **kwargs)`` that
    measures true wall-clock duration once, when the task graph actually runs.
    Because PyConv suppresses per-function timers on Dask-backed inputs (see
    :func:`should_log_time`), calling ``util.dask_compute`` at the end of a lazy
    pipeline gives accurate timing without breaking Dask graph fusion or forcing
    extra passes over the input data.

    Parameters
    ----------
    *args : Any
        One or more objects to evaluate jointly (e.g., ``xr.DataArray``,
        ``xr.Dataset``, ``dask.array.Array``, or ``dask.delayed.Delayed``).
        Eager objects and ``None`` are passed through unchanged, matching
        ``dask.compute``.
    label : str, optional
        Optional tag printed in brackets before the timing message to identify
        the simulation, domain, or batch (e.g., an output filename stem).
        Default is ``""``.
    verbose : bool, optional
        If ``True`` (default), print the wall-clock duration after evaluation
        (plus the profile breakdown when ``profile=True``). If ``False``,
        compute silently without printing.
    profile : bool, optional
        If ``True`` (and ``verbose=True``), wrap ``dask.compute`` in
        ``dask.diagnostics.Profiler`` and print the ``top_n`` slowest Dask task
        groups ranked by cumulative worker time, along with total worker time
        and effective parallelism (``worker_time / wall_time``). Default is
        ``False`` to avoid profiling overhead on routine runs.
    top_n : int, optional
        Maximum number of task rows to display when ``profile=True``. Must be
        non-negative; ``0`` prints only the summary line without individual
        rows. Default is ``12``.
    **kwargs : Any
        Extra keyword arguments forwarded directly to ``dask.compute`` (such as
        ``scheduler="threads"`` or ``num_workers=4``).

    Returns
    -------
    Any or tuple
        - If a **single** argument is passed, returns the computed object
          directly (unlike raw ``dask.compute(x)``, which returns a 1-tuple
          ``(x,)``). This lets ``ds = util.dask_compute(ds)`` replace
          ``ds = ds.compute()`` directly.
        - If **multiple** arguments are passed, returns a tuple of computed
          objects in the same order as ``args`` (preserving any ``None``
          entries).
        - If **no** arguments are passed, returns an empty tuple ``()``.

    Notes
    -----
    - ``dask.diagnostics.Profiler`` only records tasks executed by Dask's local
      schedulers (``threads``, ``processes``, ``synchronous``). If a
      ``dask.distributed`` client is active (or all inputs are already eager),
      no task records are collected and only wall-clock time is shown.
    - **Worker time** sums execution durations across all worker threads or
      processes, so it can exceed wall-clock time. The ratio
      ``tot_worker / wall`` gives the effective parallel speedup (values well
      below ``num_workers`` usually indicate I/O stalls, GIL contention, or
      chunks that are too large/few).
    - Tasks are grouped by stripping the trailing Dask hash token (e.g.,
      ``"apply_ufunc-a1b2c3..."`` -> ``"apply_ufunc"``) so all chunks belonging
      to the same logical kernel are summed into one row.
    - Delayed xarray NetCDF write targets (``to_netcdf(..., compute=False)``)
      have their ``_finalize_store`` step detached during threaded evaluation
      and closed under ``store.lock`` after ``dask.compute`` returns, avoiding
      non-threadsafe HDF5 ``RuntimeError: NetCDF: HDF error`` races on close.

    Examples
    --------
    Evaluate a single lazy Dataset (replaces ``ds_out = ds_out.compute()``):

    >>> ds_out = util.dask_compute(ds_out, label="NARVAL2_afr_box")

    Evaluate multiple targets in one fused pass, including a delayed NetCDF
    write and an optional ``None`` placeholder:

    >>> ds_out, t_z0, _ = util.dask_compute(
    ...     ds_out, t_z0_da, nc_delayed,
    ...     label=stem, verbose=verbose, profile=False,
    ... )

    Enable profiling to inspect the slowest Dask kernels:

    >>> ds_out, _ = util.dask_compute(ds_out, nc_delayed, label=stem, profile=True, top_n=10)
    """
    # Validate control parameters before launching a potentially long computation
    check_type(label, str, "label")
    check_type(verbose, bool, "verbose")
    check_type(profile, bool, "profile")
    if isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)):
        raise TypeError(f"Parameter 'top_n' must be an integer, got {type(top_n).__name__}.")
    if top_n < 0:
        raise ValueError(f"Parameter 'top_n' must be non-negative, got {top_n}.")

    # Match dask.compute() when called with no targets
    if not args:
        return ()

    # Show a transient status line matching PyConv's existing verbose convention
    prefix = f"[{label}] " if label else ""
    if verbose:
        print(f"{prefix}Dask compute...", end="\r", flush=True)

    # Detach xarray delayed store finalizers so store.close() runs after all Dask
    # worker threads finish, avoiding unlocked HDF5 close races with concurrent reads.
    compute_args = []
    deferred_stores: list[tuple[int, object]] = []
    for idx, obj in enumerate(args):
        unwrapped, store = _unwrap_xarray_store_finalize(obj)
        compute_args.append(unwrapped)
        if store is not None:
            deferred_stores.append((idx, store))

    # Attach Profiler only when profiling output will actually be displayed
    use_profiler = profile and verbose
    t0 = time.perf_counter()
    prof = None
    compute_failed = False
    try:
        if use_profiler:
            with Profiler() as prof:
                result = dask.compute(*compute_args, **kwargs)
        else:
            result = dask.compute(*compute_args, **kwargs)
    except BaseException:
        compute_failed = True
        raise
    finally:
        for _, store in deferred_stores:
            if compute_failed:
                try:
                    _close_store_locked(store)
                except Exception:
                    pass
            else:
                _close_store_locked(store)

    if deferred_stores:
        result_list = list(result)
        for idx, _ in deferred_stores:
            result_list[idx] = None
        result = tuple(result_list)

    wall = time.perf_counter() - t0

    if verbose:
        # Flush immediately so redirected batch logs (e.g. SLURM) stay up to date
        print(f"{prefix}Dask compute... Done ({wall:.2f}s)", flush=True)

        if prof is not None:
            if not prof.results:
                # Happens when all inputs are already eager or a distributed client is active
                print(f"{prefix}  (no local Dask task profile recorded)", flush=True)
            else:
                # Sum worker time and task counts by logical operation prefix.
                # Dask keys are usually tuples ("op-<hash>", i, j) or strings "op-<hash>".
                by_name: defaultdict[str, float] = defaultdict(float)
                counts: defaultdict[str, int] = defaultdict(int)
                for rec in prof.results:
                    raw_key = rec.key[0] if isinstance(rec.key, tuple) and rec.key else rec.key
                    key_str = str(raw_key)
                    # Strip trailing "-<hash>" so all chunks of one operation merge into one row
                    name = key_str.rsplit("-", 1)[0] if "-" in key_str else key_str
                    by_name[name] += max(0.0, rec.end_time - rec.start_time)
                    counts[name] += 1

                # Report cumulative worker time and effective parallel speedup over wall time
                tot_worker = sum(by_name.values())
                speedup = tot_worker / wall if wall > 0.0 else 0.0
                print(
                    f"{prefix}  worker={tot_worker:.2f}s, wall={wall:.2f}s "
                    f"(effective speedup {speedup:.2f}x, {len(prof.results)} tasks)",
                    flush=True,
                )

                # Print the slowest top_n task groups in descending worker-time order
                if top_n > 0:
                    ranked = sorted(by_name.items(), key=lambda kv: kv[1], reverse=True)
                    for name, dt in ranked[: int(top_n)]:
                        pct = (100.0 * dt / tot_worker) if tot_worker > 0.0 else 0.0
                        print(
                            f"    {dt:7.2f}s ({pct:5.1f}%)  x{counts[name]:<5d}  {name}",
                            flush=True,
                        )

    # Unwrap 1-element results for convenience (matches obj.compute()); keep tuple for multi-arg calls
    return result[0] if len(args) == 1 else result


def ensure_core_dim_unchunked(
    da: xr.DataArray,
    core_dims,
    max_chunk_bytes: int = 32 * 1024 * 1024,
) -> xr.DataArray:
    """
    Ensure core dimensions for ``xr.apply_ufunc`` reside in a single Dask chunk.

    When merging horizontal/spatial core dimensions (e.g. ``[y, x]``) on a dataset
    that was originally chunked in large time batches (such as Zarr ``time=32``),
    rechunking only the core dims could produce huge multi-timestep blocks and limit
    worker parallelism. To avoid that, non-core batch dimensions with chunk size > 1
    are split when the resulting block would exceed ``max_chunk_bytes``.
    """
    if not is_dask(da):
        return da
    to_rechunk = {
        d: -1
        for d in core_dims
        if d in da.dims and len(da.chunksizes.get(d, ())) > 1
    }
    if len(core_dims) >= 2:
        # Compute memory footprint of a single core-dim slice (e.g. one 2D (y, x) frame)
        core_elems = 1
        for d in core_dims:
            if d in da.sizes:
                core_elems *= int(da.sizes[d])
        itemsize = max(1, int(getattr(da.dtype, "itemsize", 8)))
        slice_bytes = core_elems * itemsize
        # Cap non-core batch dimensions (like 'time') so each Dask task stays cache-friendly
        # and multiple timesteps can execute in parallel across workers.
        for d in da.dims:
            if d in core_dims:
                continue
            chunks_d = da.chunksizes.get(d, ())
            if chunks_d and max(chunks_d) > 1:
                max_batch = max(1, max_chunk_bytes // max(1, slice_bytes))
                if max(chunks_d) > max_batch:
                    to_rechunk[d] = max_batch
    return da.chunk(to_rechunk) if to_rechunk else da


def safe_differentiate(
    da: xr.DataArray,
    dim: str,
    edge_order: int = 1,
) -> xr.DataArray:
    """
    Differentiate `da` along `dim` without failing on length-1 Dask sliver chunks.

    Slicing or midpoint-averaging chunked Zarr/NetCDF arrays often leaves a trailing or
    interior 1-element chunk along `dim`, causing `dask.array.gradient` to raise ValueError.
    Any chunk smaller than `edge_order + 1` is folded into an adjacent chunk along `dim`
    only, preserving chunk parallelism elsewhere.
    """
    min_chunk = edge_order + 1
    if is_dask(da) and dim in da.dims and da.sizes[dim] >= min_chunk:
        chunks = da.chunksizes.get(dim, ())
        if chunks and min(chunks) < min_chunk:
            merged = []
            acc = 0
            for c in chunks:
                acc += c
                if acc >= min_chunk:
                    merged.append(acc)
                    acc = 0
            if acc > 0:
                if merged:
                    merged[-1] += acc
                else:
                    merged.append(acc)
            da = da.chunk({dim: tuple(merged)})
    return da.differentiate(coord=dim, edge_order=edge_order)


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
            val = np.asarray(val).item()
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
        val = np.asarray(val).item()
    if isinstance(min_val, np.ndarray) and min_val.ndim == 0:
        min_val = np.asarray(min_val).item()
    if isinstance(max_val, np.ndarray) and max_val.ndim == 0:
        max_val = np.asarray(max_val).item()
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
    Accelerated with Numba Disjoint Set Union (DSU) algorithm and lazy Dask support.

    Parameters
    ----------
    labels : np.ndarray or xr.DataArray, shape (..., y, x)
        2D/3D array of labeled regions where "0" indicates no region identified.

    Returns
    -------
    new_labels : np.ndarray or xr.DataArray
        Array with merged labels for all adjacent regions.
    """
    check_type(labels, (np.ndarray, xr.DataArray, list, tuple), "labels")
    try:
        # Preserve xr.DataArray type, coordinates, attributes, and Dask laziness
        if isinstance(labels, xr.DataArray):
            core_dims = list(labels.dims[-2:])
            labels_ready = ensure_core_dim_unchunked(labels, core_dims)
            out = xr.apply_ufunc(
                numba_merge_labels_nb,
                labels_ready,
                input_core_dims=[core_dims],
                output_core_dims=[core_dims],
                dask="parallelized",
                vectorize=labels.ndim > 2,
                output_dtypes=[labels.dtype],
                keep_attrs=True,
            )
            if labels.name is not None:
                out = out.rename(labels.name)
            return out
        # High-performance Numba implementation for NumPy arrays
        labels_np = np.asarray(labels)
        if labels_np.ndim == 2:
            return numba_merge_labels_nb(labels_np)
        elif labels_np.ndim > 2:
            flat = labels_np.reshape(-1, labels_np.shape[-2], labels_np.shape[-1])
            out = np.empty_like(flat)
            for t in range(flat.shape[0]):
                out[t] = numba_merge_labels_nb(flat[t])
            return out.reshape(labels_np.shape)
        return labels_np
    except Exception:
        print(f"merge_labels failed\n{traceback.format_exc()}")
        return


def merge_labels_periodic(labels):
    """
    Merge labels across periodic boundaries to ensure continuity.
    This prevents counting objects multiple times at the periodic boundaries.
    Accelerated with Numba Disjoint Set Union (DSU) algorithm and lazy Dask support.

    Parameters
    ----------
    labels : np.ndarray or xr.DataArray, shape (..., y, x)
        2D/3D array of labeled regions where "0" indicates background.

    Returns
    -------
    new_labels : np.ndarray or xr.DataArray
        Array with merged labels, ensuring continuity across periodic boundaries.
    """
    check_type(labels, (np.ndarray, xr.DataArray, list, tuple), "labels")
    try:
        # Preserve xr.DataArray type, coordinates, attributes, and Dask laziness
        if isinstance(labels, xr.DataArray):
            core_dims = list(labels.dims[-2:])
            labels_ready = ensure_core_dim_unchunked(labels, core_dims)
            out = xr.apply_ufunc(
                numba_merge_labels_periodic_nb,
                labels_ready,
                input_core_dims=[core_dims],
                output_core_dims=[core_dims],
                dask="parallelized",
                vectorize=labels.ndim > 2,
                output_dtypes=[labels.dtype],
                keep_attrs=True,
            )
            if labels.name is not None:
                out = out.rename(labels.name)
            return out
        # High-performance Numba implementation for NumPy arrays
        labels_np = np.asarray(labels)
        if labels_np.ndim == 2:
            return numba_merge_labels_periodic_nb(labels_np)
        elif labels_np.ndim > 2:
            flat = labels_np.reshape(-1, labels_np.shape[-2], labels_np.shape[-1])
            out = np.empty_like(flat)
            for t in range(flat.shape[0]):
                out[t] = numba_merge_labels_periodic_nb(flat[t])
            return out.reshape(labels_np.shape)
        return labels_np
    except Exception:
        print(f"__merge_labels_periodic failed\n{traceback.format_exc()}")
        return


def _keep_touching_labels_2d(A_np: np.ndarray, B_np: np.ndarray) -> np.ndarray:
    """Keep only labels in 2D array A_np that touch (8-connected) nonzero labels in B_np."""
    if not np.any(A_np) or not np.any(B_np):
        return np.zeros_like(A_np)

    # Morphological dilation commutes with set union: one dilation replaces O(N_objects) scans
    structure = np.ones((3, 3), dtype=bool)
    mask_b_dilated = binary_dilation(B_np != 0, structure=structure)
    labels_to_keep = np.unique(A_np[mask_b_dilated])
    labels_to_keep = labels_to_keep[labels_to_keep != 0]
    if labels_to_keep.size == 0:
        return np.zeros_like(A_np)

    # Fast O(1)-per-pixel boolean lookup table when labels are small non-negative integers
    max_a = int(A_np.max()) if np.issubdtype(A_np.dtype, np.integer) else -1
    if np.issubdtype(A_np.dtype, np.integer) and A_np.min() >= 0 and max_a < 10_000_000:
        lut = np.zeros(max_a + 1, dtype=bool)
        lut[labels_to_keep] = True
        return np.where(lut[A_np], A_np, 0)
    return np.where(np.isin(A_np, labels_to_keep), A_np, 0)


def keep_touching_labels(
    A: xr.DataArray | np.ndarray,
    B: xr.DataArray | np.ndarray,
    dim_x: str | None = None,
    dim_y: str | None = None,
):
    """
    Filter labels in A to keep only those touching nonzero labels in B (8-connected).

    Works identically on 2D arrays and batched N-D DataArrays (eager or Dask), applying
    the filter lazily per 2D horizontal plane.
    """
    check_type(A, (xr.DataArray, np.ndarray), "A")
    check_type(B, (xr.DataArray, np.ndarray), "B")
    if A.shape != B.shape:
        raise ValueError(f"Shape mismatch: 'A' has shape {A.shape} but 'B' has shape {B.shape}.")

    if isinstance(A, xr.DataArray) and isinstance(B, xr.DataArray):
        if dim_x is not None and dim_y is not None:
            core_dims = [dim_y, dim_x] if A.dims.index(dim_y) < A.dims.index(dim_x) else [dim_x, dim_y]
        else:
            core_dims = list(A.dims[-2:])

        if A.ndim > 2 or is_dask(A) or is_dask(B):
            A_ready = ensure_core_dim_unchunked(A, core_dims)
            B_ready = ensure_core_dim_unchunked(B, core_dims)
            return xr.apply_ufunc(
                _keep_touching_labels_2d,
                A_ready,
                B_ready,
                input_core_dims=[core_dims, core_dims],
                output_core_dims=[core_dims],
                dask="parallelized",
                vectorize=A.ndim > 2,
                output_dtypes=[A.dtype],
            )
        out_np = _keep_touching_labels_2d(A.values, B.values)
        return xr.DataArray(out_np, dims=A.dims, coords=A.coords, name=A.name, attrs=A.attrs)

    A_np = np.asarray(A)
    B_np = np.asarray(B)
    if A_np.ndim > 2:
        out = np.zeros_like(A_np)
        for idx in np.ndindex(A_np.shape[:-2]):
            out[idx] = _keep_touching_labels_2d(A_np[idx], B_np[idx])
        return out
    return _keep_touching_labels_2d(A_np, B_np)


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
        return int(np.abs(coord - target).argmin(dim=dim))

    vals = coord.values if isinstance(coord, xr.DataArray) else np.asarray(coord)
    return int(np.argmin(np.abs(vals - target)))



