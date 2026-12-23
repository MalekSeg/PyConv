import glob
import re
try:
    import resource
except ImportError:
    resource = None
import xarray as xr
import numpy as np
import traceback
from pathlib import Path
import pyproj
from . import util


def check_filename(filepath: Path, extension: str) -> Path:
    """
    Check if the given filepath already exists. If it does, append a number 
    to the filename to avoid overwriting.

    Parameters
    ----------
    filepath : Path or str
        The path of the file.
        If extension is contained in filepath, it is replaced by 'extension' parameter.
    extension : str
        The file extension to use, e.g., ".gif", ".png".

    Returns
    -------
    corrected_filepath : Path
        The corrected filepath with the extension, ensuring it doesn't overwrite an existing file.
    """
    util.check_type(filepath, (str, Path), "filepath")
    util.check_type(extension, str, "extension")
    if isinstance(filepath, str):
        filepath = Path(filepath)
    
    filepath = filepath.with_suffix(extension)
    new_filename = filepath
    counter = 1
    while new_filename.exists():    # Change filename if already exists
        new_filename = filepath.with_stem(f"{filepath.stem}_{counter}").with_suffix(extension)
        counter += 1

    return new_filename


def list_files(path: str, rule: str, verbose=True):
    """
    Show .nc files corresponding to the "rule" in the "path" folder.
    `Zmin`

    Parameters
    ----------
    path : str or Path()
        Path to folder.
    
    rule : str
        Filename filtering rule.
    
    verbose : bool, optional
        Print details.
    
    Returns
    -------
        list_of_filtered_files : list
    """
    util.check_type(path, (str, Path), "path")
    util.check_type(rule, str, "rule")
    path = Path(path)
    print(f"Current directory: {path}")
    # Retrieve file list in the specifier directory
    list_of_files = [f.name for f in path.iterdir() if f.is_file()]
    # Filename filtering
    regex = re.compile(rule)
    list_of_filtered_files = list(filter(regex.match, list_of_files))
    
    # Sort the filtered list alphabetically
    list_of_filtered_files = sorted(list_of_filtered_files)
    
    # Check if no file found
    if len(list_of_filtered_files) == 0:
        raise ValueError(f"No NetCDF file matching the pattern '{rule}' were found in the directory.")
    
    if verbose:
        # Show the user the list of filtered files with indices
        print(f"There are {len(list_of_filtered_files)} filtered files according to the rule:")
        for i, file in enumerate(list_of_filtered_files):
            print(f"{i}: {file}")
    
    return list_of_filtered_files


def _resolve_chunks_arg(chunks: dict | str | int | None):
    """Translate convenience presets ('time1') while leaving standard xarray chunks args untouched."""
    if chunks == "time1":
        # Open with 'auto' first so dimension names are known before applying time=1 chunking
        return "auto"
    return chunks


def _apply_chunk_preset(ds: xr.Dataset, chunks: dict | str | int | None) -> xr.Dataset:
    """
    Rechunk ``ds`` when the user requests PyConv's task-aware 'time1' preset:
    one chunk per timestep and an unchunked vertical column so vertical integrals and
    per-frame 2D morphology kernels require zero cross-chunk z-communication.
    """
    if chunks != "time1":
        return ds
    chunk_map = {}
    for d in ds.dims:
        dl = str(d).lower()
        if "time" in dl or dl == "t":
            chunk_map[d] = 1
        elif dl in ("z", "zt", "zf", "height", "height_2", "lev", "plev"):
            chunk_map[d] = -1
    return ds.chunk(chunk_map) if chunk_map else ds


def open_one(
        file_index: int = None, 
        path: str = '', 
        rule: str = '(.*).nc', 
        decode_times: bool = True,
        chunks: dict | str | int | None = 'auto',
    ):
    """
    Search for .nc files in 'path' directory, opens one chosen or prompt user to choose one
    and return it as a xr.Dataset.
    
    Parameters
    ----------
    file_index : int, optionnal
        Index of the file to open, if None, user input will be requested
    
    path : str or Path
        path to file folder.
    
    rule : str
        Filename filtering rule, by default None.
    
    decode_times : bool, default True
        If True, decode times encoded in the standard NetCDF datetime format 
        into datetime objects. Otherwise, leave them encoded as numbers. 
        This keyword may not be supported by all the backends

    chunks : dict, str, int or None, default 'auto'
        Chunking strategy passed to ``xr.open_dataset`` for lazy Dask loading.
        Also supports ``chunks='time1'`` to chunk by 1 timestep while keeping vertical
        columns unchunked, or ``None`` to load eagerly as NumPy arrays.
    
    Returns
    -------
    data : xr.Dataset
        xr.Dataset containing nc data.
    
    file : str
        filename of the opened nc file.
    """
    util.check_type(file_index, (int, np.integer), "file_index", allow_none=True)
    util.check_type(path, (str, Path), "path")
    util.check_type(rule, str, "rule")
    try:
        path = Path(path)
        # Ask the user for an index to select the file
        if file_index is None:
            list_of_filtered_files = list_files(path=path, rule=rule, verbose=True)
            while True:
                try:
                    file_index = int(input(f"Enter the index of the file to open (0 to "+
                                    f"{len(list_of_filtered_files) - 1}) (-1 to cancel): "))
                    if file_index == -1:
                        print("Operation cancelled.")
                        return None, None
                    elif 0 <= file_index < len(list_of_filtered_files):
                        break
                    else:
                        print(f"Index {file_index} out of range. Select a number between 0 "+
                            f"and {len(list_of_filtered_files) - 1} (-1 to cancel).")
                except ValueError:
                    print("Invalid input. Please enter an integer.")
        else:
            list_of_filtered_files = list_files(path=path, rule=rule, verbose=False)
        
        # File to load
        file = list_of_filtered_files[file_index]
        path_to_variable = path / file
        print(f"\nOpening file: {file}")
        
        # Reading data lazily when chunks is provided ('auto' by default)
        data = xr.open_dataset(path_to_variable, decode_times=decode_times, chunks=_resolve_chunks_arg(chunks))
        data = _apply_chunk_preset(data, chunks)
        
        return data, file
    except Exception:
        print("open_one failed")
        traceback.print_exc()
        return None, None


def open_multiple_and_merge(
        files = {
            'p': 'PP.nc',
            'PP': 'PP.nc',
            'QV': 'QV.nc',
            'QC': 'QC.nc',
            'QI': 'QI.nc',
            'QR': 'QR.nc',
            'TABS': 'TABS.nc',
            'U': 'U.nc',
            'V': 'V.nc',
            'W': 'W.nc',
        },
        decode_times = True,
        chunks: dict | str | int | None = 'auto',
        parallel: bool = False,
    ):
    """
    Open multiple NetCDF files (or file lists / glob patterns) specified in ``files``
    and merge them into one ``xr.Dataset``.
    
    Parameters
    ----------
    files : dict
        Variables and associated filepath, list of filepaths, or glob pattern.
        structure = {
                'var1' : var1_filepath_or_glob,
                'var2' : [var2_t0, var2_t1, ...],
                ...
        }
    
    decode_times : bool, default True
        If True, decode times encoded in the standard NetCDF datetime format 
        into datetime objects. Otherwise, leave them encoded as numbers. 
        This keyword may not be supported by all the backends

    chunks : dict, str, int or None, default 'auto'
        Chunking strategy passed to ``xr.open_dataset`` / ``xr.open_mfdataset``.
        Also supports ``chunks='time1'`` (1 timestep per chunk, full vertical column),
        or ``None`` to load eagerly as NumPy arrays.

    parallel : bool, default False
        Open multi-file variable series in parallel with Dask when ``varfile`` is a
        glob pattern or sequence of paths. Defaults to False because libnetcdf/HDF5
        is not thread-safe under Dask's threaded scheduler.

    Returns
    -------
    ds_full : xr.Dataset
        Dataset containing all variables from files.
    """
    util.check_type(files, dict, "files")
    try:
        # Ensure xarray's global LRU file cache can hold all multi-file handles plus
        # active output files without evicting/reopening NetCDF4 handles mid-compute.
        n_input_files = 0
        for varfile in files.values():
            if isinstance(varfile, (list, tuple)):
                n_input_files += len(varfile)
            elif isinstance(varfile, str) and any(c in varfile for c in "*?["):
                n_input_files += len(glob.glob(varfile))
            else:
                n_input_files += 1
        current_cache = int(xr.core.options.OPTIONS.get("file_cache_maxsize", 128))
        soft_limit = 1024
        if resource is not None:
            try:
                nofile_soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
                if nofile_soft > 0:
                    soft_limit = int(nofile_soft)
            except Exception:
                pass
        safe_cache_cap = max(128, soft_limit // 2)
        needed_cache = min(n_input_files + 64, safe_cache_cap)
        if needed_cache > current_cache:
            xr.set_options(file_cache_maxsize=needed_cache)

        ds_full = xr.Dataset()
        open_chunks = _resolve_chunks_arg(chunks)
        opened_cache: dict[Path, xr.Dataset] = {}
        opened_datasets: list[xr.Dataset] = []
        for var, varfile in files.items():
            # Multi-file path list or glob pattern uses open_mfdataset with minimal metadata overhead
            if isinstance(varfile, (list, tuple)) or (isinstance(varfile, str) and any(c in varfile for c in "*?[")):
                print(f"'{var}' : {varfile}")
                var_ds = xr.open_mfdataset(
                    varfile,
                    decode_times=decode_times,
                    chunks=open_chunks,
                    parallel=parallel,
                    coords="minimal",
                    data_vars="minimal",
                    compat="override",
                )
                opened_datasets.append(var_ds)
                ds_full[var] = _apply_chunk_preset(var_ds, chunks)[var]
            else:
                varfile_path = Path(varfile)
                if varfile_path.is_file():
                    print(f"'{var}' : {varfile_path}")
                    resolved = varfile_path.resolve()
                    if resolved not in opened_cache:
                        opened_cache[resolved] = xr.open_dataset(
                            varfile_path, decode_times=decode_times, chunks=open_chunks
                        )
                        opened_datasets.append(opened_cache[resolved])
                    var_ds = opened_cache[resolved]
                    ds_full[var] = _apply_chunk_preset(var_ds, chunks)[var]
                else:
                    print(f"'{var}' : file not found : {varfile_path}")

        def _close_opened_datasets():
            for child_ds in opened_datasets:
                try:
                    child_ds.close()
                except Exception:
                    pass

        ds_full.set_close(_close_opened_datasets)
        return ds_full
    except Exception:
        print("open_multiple_and_merge failed")
        traceback.print_exc()
        return
    

def write_nc(Dataset: xr.Dataset, filename="history", savepath="", mode="w", 
             erase=True):
    """
    Save xr.dataset in a .nc file in the current directory.
    Any extension given in "filename" is automatically removed by Pathlib.
    If no path given then save in module folder src/deep_conv_org/.
    
    Parameters
    ----------
    Dataset : xr.Dataset
    
    filename : str, optionnal
    
    savepath : str, optionnal
        If None then save to current folder.
    
    mode : str, optional
        If mode='w', any existing file at this location will be overwritten.
        If mode='a', existing variables will be overwritten.
    
    erase : bool, optionnal
        If True then erase previous file having the same filename
    
    Returns
    -------
    NetCDF file : .nc
    """
    util.check_dataset(Dataset, "Dataset")
    util.check_type(filename, str, "filename")
    util.check_type(savepath, (str, Path), "savepath")
    util.check_option(mode, ("w", "a"), "mode")
    print("Saving file..", end="\r")
    # Get folder path
    save_dir = Path(savepath)
    
    # Check filename
    filename = save_dir / Path(filename).stem
    
    if erase:
        filepath = filename.with_suffix(".nc")
    else:
        filepath = check_filename(filepath=filename, extension=".nc")
    # Sanitize boolean attributes for NetCDF4 compatibility
    ds_to_save = Dataset.copy()
    for k, v in list(ds_to_save.attrs.items()):
        if isinstance(v, bool):
            ds_to_save.attrs[k] = str(v)
    for var in list(ds_to_save.variables):
        for k, v in list(ds_to_save[var].attrs.items()):
            if isinstance(v, bool):
                ds_to_save[var].attrs[k] = str(v)

    # Save dataset
    ds_to_save.to_netcdf(filepath, mode=mode)
    print(f"File Saved as {filepath}")
    
    return


def standardize_dim_names(ds: xr.Dataset,
                          dims = {
                             'x': 'ni_v',
                             'y': 'nj_u',
                             'z': 'level',
                             'time': 't',
                             'lon': 'longitude',
                             'lat': 'latitude',
                            }, 
                          verbose=True):
    """
    Convert variables names 'oldname' to given 'newname'.
    Usefull for the algorithm to work, 
    it uses [time, z, y, x] dims and coords.
    
    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing data variables.
    
    dims : dict
        Used to convert names of given dims.
        {'dim1 new name': 'dim1 old name',
        {'dim2 new name': 'dim2 old name',
        ...
        ...
        }
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    ds : xr.Dataset
        Dataset with new variables and dimensions units.
    """
    util.check_dataset(ds, "ds")
    util.check_type(dims, dict, "dims")
    if verbose:
        print("dim name changes:")
    rename_dict = {}
    for newname, oldname in dims.items():
            if oldname in ds.dims or oldname in ds.coords:
                rename_dict[oldname] = newname
                if verbose:
                    print(f"'{oldname}' → '{newname}'")
    
    ds = ds.rename(rename_dict)
    return ds


def standardize_var_names(ds: xr.Dataset,
                          vars = {
                            'U': 'UT',
                            'V': 'VT',
                            'W': 'WT',
                            'p': 'PABST',
                            'TABS': 'T',
                            'QV': 'RVT',
                            'QR': 'RRT',
                            'QC': 'RCT',
                            'QI': 'RIT',
                          },
                          verbose=True):
    """
    Convert variables names 'oldname' to given 'newname'.
    
    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing data variables.
    
    vars : dict
        Used to convert names of given variables.
        {'variable1 new name': 'variable1 old name',
        {'variable2 new name': 'variable2 old name',
        ...
        ...
        }
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    ds : xr.Dataset
        Dataset with new variables and dimensions units.
    """
    util.check_dataset(ds, "ds")
    util.check_type(vars, dict, "vars")
    if verbose:
        print("var name changes:")
    rename_dict = {}
    for newname, oldname in vars.items():
            if oldname in ds.variables:
                rename_dict[oldname] = newname
                if verbose:
                    print(f"'{oldname}' → '{newname}'")
    ds = ds.rename(rename_dict)
    return ds


def standardize_units(ds: xr.Dataset,
                      units = {
                        'p': {'factor': 100, 'to': 'Pa'},
                        'QV': {'factor': 1/1000, 'to': 'kg/kg'},
                        'QR': {'factor': 1/1000, 'to': 'kg/kg'},
                        'QC': {'factor': 1/1000, 'to': 'kg/kg'},
                        'QI': {'factor': 1/1000, 'to': 'kg/kg'},
                        'x': {'factor': 1, 'to': 'm'},
                        'y': {'factor': 1, 'to': 'm'},
                        'lon': {'factor': 1, 'to': '°'},
                        'lat': {'factor': 1, 'to': '°'},
                      },
                      verbose=True):
    """
    Convert given variables and dimensions to given units.
    
    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing data variables.
    
    units : dict
        Used to convert units of given variables.
        {'variable1': {'factor': factor1, 'to': 'new unit1'},
        {'variable2': {'factor': factor2, 'to': 'new unit2'},
        ...
        ...
        }
    
    verbose : bool, default True
        If True print details.
    
    Returns
    -------
    ds : xr.Dataset
        Dataset with new variables and dimensions units.
    """
    util.check_dataset(ds, "ds")
    util.check_type(units, dict, "units")
    if verbose:
        print("unit changes:")
    for name, meta in units.items():
        if name in ds.data_vars:
            var = ds[name]
            is_coord = False
        elif name in ds.coords:
            var = ds.coords[name]
            is_coord = True
        else:
            if verbose:
                print(f"'{name}' not found in dataset")
            continue
        
        # Log
        if verbose:
            print(f"'{name}' from {var.attrs.get('units', 'unknown').strip()} to {meta['to']} (factor={meta['factor']})")
        
        # Save attributes
        attrs = var.attrs.copy()
        
        # Conversion
        var = var * meta["factor"]
        attrs["units"] = meta["to"]
        var.attrs = attrs
        if is_coord:
            ds = ds.assign_coords({name: var})
        else:
            ds[name] = var
    return ds


def lonlat_to_xy(
        ds: xr.Dataset,
        lon: str = "lon",
        lat: str = "lat",
        verbose=True
        ):
    """
    Convert longitude/latitude to x/y [m] coordinates.
    Keeps original lon/lat dimensions in the dataset.
    
    Parameters
    ----------
    ds : xr.Dataset
        dataset dims must contain ('lon', 'lat').
        
    lon : str
        Name of longitude dimension.
    
    lat : str
        Name of latitude dimension.
    
    verbose : bool, optional
        If true print advancements.
    
    Returns
    -------
    ds : xr.Dataset
        new dataset with (lon, lat, x, y) dims
    """
    util.check_dataset(ds, "ds")
    util.check_dim_names((lon, "lon"), (lat, "lat"))
    if lon not in ds.coords or lat not in ds.coords:
        raise ValueError(f"{lon} and {lat} coordinates not found in dataset.")
    
    if verbose:
        print("Projecting lon/lat to x/y [m]:", end="\r")
    
    lon_vals = ds[lon]
    lat_vals = ds[lat]
    
    # Convert longitude {0; 360} to {-180; 180} norm
    if ds[lon].max() > 180:
        new_lon = (((ds[lon] + 180) % 360) - 180)
        new_lon.attrs = ds[lon].attrs
        ds = ds.assign_coords({lon: new_lon})
    
    # Projection WGS84 (geographic coordinates)
    proj_wgs84 = pyproj.CRS("EPSG:4326")
    
    # Determine UTM zone depending on mean coordinates
    lon_mean = float(ds[lon].mean())
    lat_mean = float(ds[lat].mean())
    utm_zone_number = int((lon_mean + 180) / 6) + 1
    utm_epsg = 32600 + utm_zone_number if lat_mean >= 0 else 32700 + utm_zone_number
    proj_utm = pyproj.CRS(f"EPSG:{utm_epsg}")
    
    if verbose:
        print(f"Projecting lon/lat to x/y [m]: UTM {utm_epsg}")
    
    # Create transformer
    transformer = pyproj.Transformer.from_crs(proj_wgs84, proj_utm, always_xy=True)
    
    # Coordinates 2D grid
    lons2d, lats2d = np.meshgrid(ds[lon].values, ds[lat].values)
    
    # Projected coordinates in meters
    x2d, y2d = transformer.transform(lons2d, lats2d)
    x = xr.DataArray(x2d[0, :], dims="x", attrs={'units': 'm'})
    y = xr.DataArray(y2d[:, 0], dims="y", attrs={'units': 'm'})
    ds = ds.rename({lon: "x", lat: "y"})
    ds = ds.assign_coords({"x": x, "y": y})
    ds = ds.assign_coords({
        lon: ("x", lon_vals.values, lon_vals.attrs),
        lat: ("y", lat_vals.values, lat_vals.attrs),
    })

    return ds


def xy_to_lonlat(ds: xr.Dataset):
    """
    Delete xy coordinates and project variables on longitude/latitude grid.
    Only work if lon/lat is available in "ds.coords" .
    
    Parameters
    ----------
    ds : xr.Dataset
        dataset dims must contain ('lon', 'lat', 'x', 'y').
    
    Returns
    -------
    ds : xr.Dataset
        new dataset with (lon, lat) dims
    """
    util.check_dataset(ds, "ds")
    if ('lon' not in ds.coords or 'lat' not in ds.coords 
        or 'x' not in ds.coords or 'y' not in ds.coords):
        raise ValueError("('lon', 'lat', 'x', 'y') coordinates not found in dataset.")
    lon = ds.lon
    lat = ds.lat
    ds = ds.drop_vars(['lon', 'lat'])
    ds = ds.rename({'x': 'lon', 'y': 'lat'})
    ds = ds.assign_coords({
        'lon': ('lon', lon.values, lon.attrs),
        'lat': ('lat', lat.values, lat.attrs),
    })
   
    return ds


def open_choice(
        file_index: int,
        dim_x: str,
        dim_y: str,
        dim_z: str,
        dim_time: str, 
        path: str = "",
        rule: str = "(.*).nc",
        model: str = "SAM/RCE",
        namepart1: str | None = "",
        day: str | None = "",
        namepart2: str | None = "",
        zone: str | None = "",
        LON: slice | None = None,
        LAT: slice | None = None,
        varnames: dict = {
            "P": "p",
            "T": "TABS",
            "U": "U",
            "V": "V",
            "W": "W",
            "QV": "QV",
            "QC": "QC",
            "QI": "QI",
            "QR": "QR",
        },
        doslice: tuple[bool | slice, slice] = (False, slice(None, 2)),
        decode_times: bool = True,
        chunks: dict | str | int | None = 'auto',
    ):
    util.check_option(model, ("SAM/RCE", "ICON/NARVAL", "SAM/DYAMOND"), "model")
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_z, "dim_z"), (dim_time, "dim_time"))
    if model == "SAM/RCE":
        ds, filename = open_one(
            file_index=file_index, path=path, rule=rule,
            decode_times=decode_times, chunks=chunks
        )
        if doslice[0]:
            ds = ds.isel({dim_time: doslice[1]})
        #-------------------------
        #       Convert units
        #-------------------------
        ds = standardize_units(ds, units = {
            varnames["P"]: {'factor': 100, 'to': 'Pa'},
            varnames["QV"]: {'factor': 1/1000, 'to': 'kg/kg'},
            varnames["QR"]: {'factor': 1/1000, 'to': 'kg/kg'},
            varnames["QC"]: {'factor': 1/1000, 'to': 'kg/kg'},
            varnames["QI"]: {'factor': 1/1000, 'to': 'kg/kg'},
            }
        )
    elif model == "ICON/NARVAL":
        base = f"{namepart1}{day}{namepart2}"
        zone = zone
        varnames = varnames
        ds = open_multiple_and_merge(
            files={
                varnames["P"] :  f"{path}{base}{varnames['P']}{zone}.nc",
                varnames["T"] :  f"{path}{base}{varnames['T']}{zone}.nc",
                varnames["U"] :  f"{path}{base}{varnames['U']}{zone}.nc",
                varnames["V"] :  f"{path}{base}{varnames['V']}{zone}.nc",
                varnames["W"] :  f"{path}{base}{varnames['W']}{zone}.nc",
                varnames["QV"] : f"{path}{base}{varnames['QV']}{zone}.nc",
                varnames["QR"] : f"{path}{base}{varnames['QR']}{zone}.nc",
                varnames["QC"] : f"{path}{base}{varnames['QC']}{zone}.nc",
            },
            decode_times=decode_times, chunks=chunks
        )
        lon_str = f"lon{LON.start:g}-{LON.stop:g}" if isinstance(LON, slice) and LON.start is not None and LON.stop is not None else "lon_all"
        lat_str = f"lat{LAT.start:g}-{LAT.stop:g}" if isinstance(LAT, slice) and LAT.start is not None and LAT.stop is not None else "lat_all"
        filename = f"{base}_{zone}_{lon_str}_{lat_str}"
        if doslice[0]:
            ds = ds.isel({dim_time: doslice[1]})
        #-------------------------
        #   Select subregion
        #-------------------------
        sel_dict = {}
        if LON is not None:
            sel_dict[dim_x] = LON
        if LAT is not None:
            sel_dict[dim_y] = LAT
        if sel_dict:
            ds = ds.sel(sel_dict)
        #-------------------------
        #       Reindex z
        #-------------------------
        # Raw ICON height_2 is ordered top-to-bottom (0 = 30 km top, -1 = 0 m ground).
        # Drop the model-top interface before reversing so ground stays at index 0
        # and the last level (top) is deleted in surface-to-top order.
        w_da = ds[varnames["W"]]
        if "height_2" in w_da.dims:
            n_z = ds.sizes[dim_z]
            if w_da.sizes["height_2"] > n_z:
                w_da = w_da.isel(height_2=slice(w_da.sizes["height_2"] - n_z, None))
            w_da = w_da.rename({"height_2": dim_z}).assign_coords({dim_z: ds[dim_z]})
            ds = ds.drop_vars(varnames["W"]).drop_dims("height_2", errors="ignore")
            ds[varnames["W"]] = w_da
        ds.coords[dim_z] = np.array(
            [30000, 28795.119, 27645.499, 26500.66, 25500.824, 
            24500.989, 23546.733, 22636.251, 21767.907, 20940.211, 
            20151.800, 19401.420, 18687.915, 18010.213, 17367.319, 
            16758.310, 16182.321, 15638.545, 15126.227, 14644.658, 
            14193.173, 13793.173, 13393.173, 12993.173, 12593.173,
            12193.173, 11793.173, 11393.173, 10993.173, 10593.173, 
            10193.173, 9793.173, 9393.173, 8995.528, 8607.627, 8229.290, 
            7860.350, 7500.646, 7150.031, 6808.362, 6475.509, 6151.347, 
            5835.760, 5528.640, 5229.886, 4939.405, 4657.110, 4382.922, 
            4116.769, 3858.585, 3608.312, 3365.901, 3131.307, 2904.496, 
            2685.439, 2474.119, 2270.525, 2074.656, 1886.524, 1706.151,
            1533.570, 1368.833, 1212.003, 1063.166, 922.430, 789.928, 665.828, 
            550.338, 443.719, 346.303, 258.520, 180.943, 114.376, 60.027, 
            20.000])
        ds[dim_z].attrs = {'units': 'm'}
        ds = ds.reindex({dim_z: ds[dim_z][::-1]})
    elif model == "SAM/DYAMOND":
        ds = open_multiple_and_merge(
            files={
                "PP"          : f"{path}{day}{varnames['P']}{zone}.nc",
                varnames["P"] : f"{path}{day}{varnames['P']}{zone}.nc",
                varnames["T"] : f"{path}{day}{varnames['T']}{zone}.nc",
                varnames["U"] : f"{path}{day}{varnames['U']}{zone}.nc",
                varnames["V"] : f"{path}{day}{varnames['V']}{zone}.nc",
                varnames["W"] : f"{path}{day}{varnames['W']}{zone}.nc",
                varnames["QV"]: f"{path}{day}{varnames['QV']}{zone}.nc",
                varnames["QR"]: f"{path}{day}{varnames['QR']}{zone}.nc",
                varnames["QC"]: f"{path}{day}{varnames['QC']}{zone}.nc",
                varnames["QI"]: f"{path}{day}{varnames['QI']}{zone}.nc",
            },
            decode_times=decode_times, chunks=chunks
        )
        lon_str = f"lon{LON.start:g}-{LON.stop:g}" if isinstance(LON, slice) and LON.start is not None and LON.stop is not None else "lon_all"
        lat_str = f"lat{LAT.start:g}-{LAT.stop:g}" if isinstance(LAT, slice) and LAT.start is not None and LAT.stop is not None else "lat_all"
        filename = f"{day}_{zone}_{lon_str}_{lat_str}"
        if doslice[0]:
            ds = ds.isel({dim_time: doslice[1]})
        #-------------------------
        #   Select subregion
        #-------------------------
        sel_dict = {}
        if LON is not None:
            sel_dict[dim_x] = LON
        if LAT is not None:
            sel_dict[dim_y] = LAT
        if sel_dict:
            ds = ds.sel(sel_dict)
        #-------------------------
        #       Convert units
        #-------------------------
        ds = standardize_units(ds, units = {
            varnames["P"]: {'factor': 100, 'to': 'Pa'},
            varnames["QV"]: {'factor': 1/1000, 'to': 'kg/kg'},
            varnames["QR"]: {'factor': 1/1000, 'to': 'kg/kg'},
            varnames["QC"]: {'factor': 1/1000, 'to': 'kg/kg'},
            varnames["QI"]: {'factor': 1/1000, 'to': 'kg/kg'},
            }
        )

    return ds, filename


def interp_to_grid(
    da: xr.DataArray,
    dim: str,
    target_coord: xr.DataArray | np.ndarray | None = None,
    target_dim: str | None = None,
    periodic: bool = False,
) -> xr.DataArray:
    """
    Project or interpolate a DataArray from a staggered grid (cell faces)
    onto an unstaggered grid (cell centers), or match a target coordinate.

    On an Arakawa C-grid, vector components (U, V, W) are defined on cell
    faces rather than cell centers. This function projects face values onto
    cell centers via 2-point midpoint arithmetic averaging:
        center[i] = 0.5 * (face[i] + face[i+1])

    Parameters
    ----------
    da : xr.DataArray
        Input DataArray defined on cell faces along dimension `dim`.

    dim : str
        Name of the staggered dimension in `da` to interpolate along.

    target_coord : xr.DataArray or np.ndarray, optional
        1D coordinate values corresponding to the target cell centers.
        If provided, assigned as the coordinate along the unstaggered dimension.

    target_dim : str, optional
        Target dimension name for the unstaggered variable (e.g., 'x', 'y', 'z').
        If not specified and `target_coord` is an xr.DataArray, defaults to
        `target_coord.name` or `target_coord.dims[0]`. Otherwise remains `dim`.

    periodic : bool, default False
        Whether the domain is periodic along dimension `dim`.
        If True, circular roll is used: face[N] = face[0].
        If False, boundary value is held at the domain edge via fillna.

    Returns
    -------
    projected : xr.DataArray
        DataArray with values interpolated to cell centers, with preserved
        attributes and name.

    Notes
    -----
    .. warning::
        2-point arithmetic midpoint averaging acts as a low-pass moving-average
        filter that attenuates peak amplitudes and smooths sharp gradients
        (e.g., gust front edges, convective shear layers).
        Avoid interpolating staggered variables prior to computing spatial
        derivatives when native staggered stencils are available, or prior
        to plotting single variables where native staggered coordinates can
        be passed directly to plotting functions. Use `interp_to_grid` primarily
        when collocated vector operations (such as streamlines or vector
        magnitudes) strictly require collocated components.
    """
    # =========================
    #      INPUT VALIDATION
    # =========================
    util.check_dataarray(da, "da")
    util.check_dim_names((dim, "dim"))
    if target_coord is not None:
        util.check_type(target_coord, (xr.DataArray, np.ndarray, list, tuple), "target_coord")
    if target_dim is not None:
        util.check_dim_names((target_dim, "target_dim"))
    util.check_type(periodic, bool, "periodic")
    if dim not in da.dims:
        raise ValueError(f"Dimension '{dim}' not found in DataArray dimensions: {da.dims}")

    # =========================
    #    MIDPOINT AVERAGING
    # =========================
    n_face = da.sizes[dim]

    # Case 1: Face array has length N + 1 and target centers have length N (e.g. interface W -> midpoints)
    if target_coord is not None and len(target_coord) == n_face - 1:
        da_left = da.isel({dim: slice(0, -1)})
        da_right = da.isel({dim: slice(1, None)})
        # Use underlying .data so Dask arrays remain lazy during midpoint averaging
        projected = da_left.copy(data=0.5 * (da_left.data + da_right.data))
        if util.is_dask(da):
            projected = projected.chunk({dim: da_left.chunksizes[dim]})

    # Case 2: Face array has length N with periodic boundary conditions (circular wrap)
    elif periodic:
        projected = 0.5 * (da + da.roll({dim: -1}, roll_coords=False))
        if util.is_dask(da):
            projected = projected.chunk({dim: da.chunksizes[dim]})

    # Case 3: Face array has length N with non-periodic boundary conditions (edge clamped)
    else:
        da_next = da.shift({dim: -1}).fillna(da.isel({dim: -1}))
        projected = 0.5 * (da + da_next)
        if util.is_dask(da):
            projected = projected.chunk({dim: da.chunksizes[dim]})

    # =========================
    #    COORDINATES & DIMS
    # =========================
    # Determine target dimension name
    if target_dim is None and target_coord is not None:
        if isinstance(target_coord, xr.DataArray):
            target_dim = target_coord.name if target_coord.name is not None else target_coord.dims[0]

    # Rename dimension if target dimension differs from current dimension
    if target_dim is not None and target_dim != dim:
        if dim in projected.dims:
            projected = projected.rename({dim: target_dim})
        dim_name = target_dim
    else:
        dim_name = dim

    # Assign target coordinates if provided
    if target_coord is not None:
        coord_vals = target_coord.values if isinstance(target_coord, xr.DataArray) else target_coord
        projected = projected.assign_coords({dim_name: coord_vals})

    # =========================
    #    PRESERVE METADATA
    # =========================
    projected.name = da.name
    projected.attrs = da.attrs.copy()

    return projected


