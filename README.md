# PyConv

**Python library for convective organization, cold pool diagnostics, and propagation analysis.**

`PyConv` is an `xarray`-based and `numba`-accelerated Python package designed to analyze 2D/3D cloud-resolving model (CRM) simulations (such as **SAM**, **Meso-NH**, **ICON**) and observational datasets. It provides end-to-end workflows for thermodynamic diagnostics, cold pool and gust front tracking, convective updraft clustering, spatial aggregation indices, directional alignment, and space-time propagation velocity estimation.

Special thanks to Giovanni Biagioli for sharing the organization index script : https://github.com/giobiagioli/organization_indices
---

## Table of Contents

1. [Key Features & Modules](#key-features--modules)
2. [Installation](#installation)
   - [Prerequisite: Installing Miniforge (Python & Conda)](#prerequisite-installing-miniforge-python--conda)
   - [Option 1: Using Conda](#option-1-using-conda)
   - [Option 2: Using Pip & Virtualenv](#option-2-using-pip--virtualenv)
3. [Conventions & In-Code Documentation](#conventions--in-code-documentation)
4. [Quick-Start Usage Examples](#quick-start-usage-examples)
   - [1. Data Loading, SI Unit Standardization & Grid Destaggering](#1-data-loading-si-unit-standardization--grid-destaggering)
   - [2. Cold Pool & Gust Front Detection](#2-cold-pool--gust-front-detection)
   - [3. Convective Updrafts, Spatial Aggregation & Anisotropy](#3-convective-updrafts-spatial-aggregation--alignment)
   - [4. Space-Time Hovmöller Composites & Propagation Velocity](#4-space-time-hovmöller-composites--propagation-velocity)
   - [5. Visualization & Interactive Jupyter Widgets](#5-visualization--interactive-jupyter-widgets)
5. [Tutorials](#tutorials)
6. [Scientific References](#scientific-references)
7. [License & Contact](#license--contact)

---

## Key Features & Modules

| Module | Description |
| :--- | :--- |
| **`PyConv.netcdf`** | NetCDF I/O utilities, multi-file merging, variable/dimension renaming, SI unit standardization (`standardize_units`), coordinate projection (`lonlat_to_xy`), and Arakawa C-grid destaggering (`interp_to_grid`). |
| **`PyConv.physics`** | Thermodynamic and microphysical diagnostics: air density ($\rho$), Precipitable Water ($PW$), moisture standard deviation ($\sigma_{\mathrm{PW}}$), Liquid/Ice Water Path ($LWP, IWP$), surface precipitation, condensation rate, dewpoint temperature, LCL, LFC, parcel profiles, and Numba-parallelized 3D/4D `cape_cin`. |
| **`PyConv.coldpool`** | Cold pool and gust front detection algorithm based on *Rochetin et al. (2021)* (`launch_algorithm`, `launch_algorithm_alltimes`). Diagnoses mixed-layer height ($h_{\mathrm{mix}}$), cold pool depth ($h_{\mathrm{cp}}$), gust fronts (`GUST`), cold pool cores (`COLD`), density currents (`DENS`), environmental masks (`ENV`, `OUT`), Wake Available Potential Energy (`WAPE`), theoretical spreading speed ($C^*$), density current speed ($C_{\mathrm{DENS}}$), gust front width, lifting velocity ($W_{\mathrm{GUST}}$), and 3D vorticity. |
| **`PyConv.updraft`** | 3D convective updraft core detection (`updraft`, `updraft_alltimes`) via buoyancy/vertical velocity criteria (*Tompkins 2001*), connected-component clustering across periodic boundaries, and convective mass flux ($M_b$). |
| **`PyConv.aggregation`** & **`PyConv.organization_indices`** | Spatial clustering metrics: Organization Index $I_{\mathrm{org}}$ (*Tompkins & Semie 2017*), characteristic organization length scale $L_{\mathrm{org}}$ (*Biagioli & Tompkins 2023*), and squall-line organization indices (`squallorg`). |
| **`PyConv.autocorrelation`** | Fast FFT-based 2D/3D normalized spatial autocorrelation (`normalized_autocorrelation_alltimes`), Numba-accelerated multi-angle 2D Gaussian convolution (`multi_angle_convolution_alltimes`), and 1D peak fitting (Gaussian, Lorentzian, Voigt) to quantify directional alignment (`anisotropy_alltimes`). |
| **`PyConv.composite`** | 2D/3D/4D spatial compositing around detected centers (`composite`, `composite_times`, `composite_mask`, `composite_mask_times`), cold pool mechanical lifting (`wlift`), space-time Hovmöller compositing (`hovmoller_composite`), and propagation velocity extraction from Hovmöller composites via Multi-Angle 2D Gaussian Convolution (`autocorrelation.multi_angle_convolution`, `autocorrelation.anisotropy`). |
| **`PyConv.plots`** | Publication-ready 2D maps (`map`), vertical cross-sections (`map_transect`), contour overlays (`contour`, `contourf`), PDFs/CDFs (`pdf_cdf`), multi-panel animations (`animate`), 3D interactive surfaces (`plotly_3D`), and interactive Jupyter exploration (`show_map_interactive_Jupyter`). |
| **`PyConv.stats`** | Multi-simulation CSV loading, category grouping, cross-simulation scatter/regression plots (`plot_stat`, `stats_plot_dict`), and multi-simulation PDF/CDF comparisons (`stats_pdf`). |
| **`PyConv.util`** | Grid geometry helpers (`dz`, `compute_cell_area`), Numba Disjoint-Set Union (DSU) 8-connectivity label merging across periodic boundaries (`merge_labels_periodic`), and input validation. |

---

## Installation

`PyConv` requires **Python $\ge$ 3.9**. All required dependencies are specified in [`pyproject.toml`](pyproject.toml) and are installed automatically via `pip`.

### Prerequisite: Installing Python (Miniforge : Python & Conda)

If you do not yet have `conda` or Python installed, we recommend installing **[Miniforge](https://github.com/conda-forge/miniforge)** (a lightweight Conda installer pre-configured with `conda-forge`):

- **Linux / macOS / WSL:**
  ```bash
  curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
  bash "Miniforge3-$(uname)-$(uname -m).sh"
  ```
  Follow the prompts, then restart your terminal (or run `source ~/.bashrc` / `source ~/.zshrc`).

- **Windows:**
  Download and run the [Miniforge3 Windows Installer (.exe)](https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe), or install via PowerShell using `winget`:
  ```powershell
  winget install CondaForge.Miniforge3
  ```
  Once installed, open the **Miniforge Prompt** (or initialize Conda in PowerShell with `conda init powershell`).

---

### Option 1: Using Conda

1. **Create and activate a new Conda environment:**

   ```bash
   conda create -n pyconv python=3.11 -y
   conda activate pyconv
   ```

2. **Install `PyConv` (and all its dependencies) using `pip`:**

   - **Direct installation from GitLab:**
     ```bash
     pip install git+https://gitlab.in2p3.fr/malek.segueni/PyConv.git
     ```

   - **Editable / Developer installation (recommended if running the tutorials or modifying code):**
     ```bash
     git clone https://gitlab.in2p3.fr/malek.segueni/PyConv.git
     cd PyConv
     pip install -e .
     ```

---

### Option 2: Using Pip & Virtualenv

1. **Create and activate a Python virtual environment:**

   ```bash
   # Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate

   # Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Upgrade `pip` and install `PyConv`:**

   - **Direct installation from GitLab:**
     ```bash
     pip install --upgrade pip
     pip install git+https://gitlab.in2p3.fr/malek.segueni/PyConv.git
     ```

   - **Clone and install locally (standard or editable mode):**
     ```bash
     git clone https://gitlab.in2p3.fr/malek.segueni/PyConv.git
     cd PyConv
     pip install --upgrade pip
     pip install -e .
     ```

---

## Conventions & In-Code Documentation

### Accessing Function Docstrings
Every function in `PyConv` includes a comprehensive docstring detailing the physical methodology, mathematical equations, required input dimensions, expected SI units, and returned `xarray.DataArray` / `xarray.Dataset` structures. You can inspect any function directly in Python, IPython, or Jupyter:

```python
from PyConv import coldpool, composite, autocorrelation

# View full documentation in terminal or notebook
help(coldpool.launch_algorithm)
help(autocorrelation.multi_angle_convolution)

# Or in IPython / Jupyter Notebook:
# ?coldpool.launch_algorithm
```

### Core Library Conventions
1. **Strict SI Units**: All physical functions expect inputs in standard SI units:
   - Pressure $P$ in $\mathrm{Pa}$
   - Temperature $T$ in $\mathrm{K}$
   - Mixing ratios ($QV, QC, QR, QI$) in $\mathrm{kg/kg}$
   - Coordinates ($x, y, z$) in $\mathrm{m}$ and velocities ($U, V, W$) in $\mathrm{m/s}$
   - Use `netcdf.standardize_units()` upon loading datasets to convert units automatically.
2. **Single-Timestep vs. Multi-Timestep Functions**:
   - `<function>(...)` operates on a single timestep (2D horizontal or 3D spatial array).
   - `<function>_alltimes(...)` operates across all timesteps (3D or 4D array along `dim_time`), utilizing vectorized FFTs, Numba parallel loops, or `tqdm` progress bars.
3. **Staggered Grids & Periodic Boundaries**:
   - Functions natively account for **Arakawa C-grids** (`grid_staggered=True`, `xgrid_position="edge"`, `ygrid_position="edge"`, `zgrid_position="interface"`) and **doubly periodic domains** (`periodic=True`).

---

## Quick-Start Usage Examples

### 1. Data Loading, SI Unit Standardization & Grid Destaggering

```python
from PyConv import netcdf

# Open the sample NetCDF file from the tutorial directory
ds, filename = netcdf.open(path="tutorial/", rule="tutorial.nc")

# Standardize units to SI (Pa, kg/kg, m, K)
ds = netcdf.standardize_units(
    ds,
    units={
        "p":  {"factor": 100.0,   "to": "Pa"},
        "QV": {"factor": 1e-3,    "to": "kg/kg"},
        "QR": {"factor": 1e-3,    "to": "kg/kg"},
        "QC": {"factor": 1e-3,    "to": "kg/kg"},
        "QI": {"factor": 1e-3,    "to": "kg/kg"},
    },
    verbose=True,
)

# Optional: Project staggered Arakawa C-grid velocities onto cell centers for visualization
ds["U_mid"] = netcdf.interp_to_grid(ds.U, dim="x", periodic=True)
ds["V_mid"] = netcdf.interp_to_grid(ds.V, dim="y", periodic=True)
ds["W_mid"] = netcdf.interp_to_grid(ds.W, dim="z", periodic=False)
```

---

### 2. Cold Pool & Gust Front Detection

Based on *Rochetin et al. (2021)*, `coldpool.launch_algorithm` (single timestep) and `coldpool.launch_algorithm_alltimes` (full time series) compute boundary-layer mixed-layer depth ($h_{\mathrm{mix}}$), cold pool height ($h_{\mathrm{cp}}$), gust front masks (`GUST`), cold pool masks (`COLD`), and labeled density currents (`DENS`):

```python
from PyConv import coldpool, netcdf

# Run the cold pool detection algorithm across all timesteps
algo_all = coldpool.launch_algorithm_alltimes(
    dim_x="x",
    dim_y="y",
    dim_z="z",
    dim_time="time",
    T=ds.TABS,
    P=ds.p + ds.PP,
    U=ds.U,
    V=ds.V,
    QV=ds.QV,
    merge=True,               # Merge connected density current labels
    periodic=True,            # Handle periodic domain boundaries
    grid_staggered=True,      # Arakawa C-grid support
    xgrid_position="edge",
    ygrid_position="edge",
    zgrid_position="midpoint",
    verbose=True,
)

# Inspect output variables: hmix, hcp, theta_v_mix, hadv_thtv_mix, divUV_mix, GUST, ENV, COLD, DENS, nDENS, OUT
print(algo_all)

# Save diagnostics to NetCDF
netcdf.write_nc(Dataset=algo_all, filename="coldpool_diagnostics", savepath="./", erase=True)
```

---

### 3. Convective Updrafts, Spatial Aggregation & Anisotropy

Quantify convective clustering ($I_{\mathrm{org}}$, $L_{\mathrm{org}}$) and directional alignment via 2D FFT autocorrelation, multi-angle rotated 2D Gaussian convolution, and periodic 1D peak fitting:

```python
import numpy as np
from PyConv import updraft, aggregation, physics, autocorrelation

dim_x, dim_y, dim_z, dim_time = "x", "y", "z", "time"
P = ds.p + ds.PP

# 1. Detect 3D convective updraft cores and compute organization indices (Iorg, Lorg)
UP, nUP, dUP, sUPtot, sUPavg, sUPstd = updraft.updraft_alltimes(
    dim_x=dim_x, dim_y=dim_y, dim_z=dim_z, dim_time=dim_time,
    method="Tompkins", P=P, W=ds.W, periodic=True, merge=True
)
Lorg_up, Iorg_up = aggregation.Lorg_alltimes(
    mask=(UP > 0), dim_x=dim_x, dim_time=dim_time,
    periodic_BCs=True, periodic_zonal=False
)

# 2. Compute Precipitable Water (PW) and its normalized 2D spatial autocorrelation
rho = physics.density(T=ds.TABS, P=P)
PW = physics.precipitable_water(dim_z=dim_z, QV=ds.QV, rho=rho)

AC_PW = autocorrelation.normalized_autocorrelation_alltimes(
    image=PW, dim_x=dim_x, dim_y=dim_y, dim_time=dim_time
)

# 3. Multi-angle 2D Gaussian convolution & periodic 1D peak fitting across 180 angles
theta_range_rad = np.linspace(0, np.pi, 180)
mu = np.array([0.0, 0.0])
sigma = np.array([[1.0, -0.985], [-0.985, 1.0]])

gauss_PW, multi_conv_PW = autocorrelation.multi_angle_convolution_alltimes(
    dim_x=dim_x, dim_y=dim_y, dim_time=dim_time,
    autocorrelation=AC_PW, theta_range_rad=theta_range_rad, mu=mu, sigma=sigma
)

multi_conv_offset = multi_conv_PW - multi_conv_PW.min(dim=["angle"])
(fit, fit_R, fit_amp, fit_std_deg,
 fit_mean_deg, convomax, convomax_angle) = autocorrelation.anisotropy_alltimes(
    dim_time=dim_time,
    multi_angle_convolution=multi_conv_offset,
    theta_range_rad=theta_range_rad,
    fit_function="gauss",  # "gauss", "lorentz", or "voigt"
)
```

---

### 4. Space-Time Hovmöller Composites & Propagation Velocity

Track the propagation speed of convective systems around extreme precipitation centers using space-time Hovmöller composites and a velocity estimators (Multi-Angle 2D Gaussian Convolution):

```python
import numpy as np
from PyConv import composite, autocorrelation

# 1. Identify convective extreme centers (e.g., top 0.1% of surface precipitation)
centers = (ds.PREC >= ds.PREC.quantile(0.999, dim=["x", "y"]))

# 2. Build space-time Hovmöller composite (±24 timesteps, ±25 grid points)
hov_pw, count_pw = composite.hovmoller_composite(
    field=ds.PW,
    centers=centers,
    dim_time="time",
    dim_transect="x",
    dim_fixed="y",
    tw=24,
    sw=25,
    periodic=True,
)

# 3. Multi-angle 2D Gaussian convolution on the zero-mean Hovmöller anomaly
hov_anom = hov_pw - hov_pw.mean()
# (optional) exclude the stationary convective core by zeroing it
is_core = (abs(hov_anom["time"]) <= 1.0) & (abs(hov_anom["x"]) <= 15.0)
hov_anom = hov_anom.where(~is_core, 0.0)

mu = np.array([0.0, 0.0])
sigma = np.array([[1.0, -0.985], [-0.985, 1.0]])
theta_range_rad = np.linspace(0, np.pi, 180)

gaussians, multi_conv = autocorrelation.multi_angle_convolution(
    autocorrelation=hov_anom,
    theta_range_rad=theta_range_rad,
    mu=mu,
    sigma=sigma,
)

# 4. Fit the convolution curve vs angle to get the dominant orientation in the (x, time) plane
(fit, fit_R, fit_amplitude,
 fit_std_deg, fit_mean_deg,
 convomax, convomax_angle) = autocorrelation.anisotropy(
    multi_angle_convolution=multi_conv - multi_conv.min(),
    theta_range_rad=theta_range_rad,
    fit_function="gauss",
)

# 5. Convert the angle to a propagation velocity: v = Dx / (Dt * tan(angle))
Dx = abs(float(hov_pw["x"][-1] - hov_pw["x"][0]))        # [km]
Dt = abs(float(hov_pw["time"][-1] - hov_pw["time"][0]))  # [h]
velocity = Dx / (Dt * np.tan(np.radians(fit_mean_deg)))
print(f"Propagation Velocity: {velocity:+.2f} km/h (fit R2: {fit_R:.2f})")
```

---

### 5. Visualization & Interactive Jupyter Widgets

`PyConv.plots` provides static plots and interactive Jupyter widgets to browse 3D/4D datasets across time and altitude:

```python
from PyConv import plots

# Static 2D map with gust front and density current contour overlays
t_idx = 0
fig, ax, cbar = plots.map(
    x=ds.x / 1e3,
    y=ds.y / 1e3,
    data=algo_all.hcp.isel(time=t_idx),
    title_kw={"label": "Cold Pool Depth ($h_{cp}$) [m] with GUST & DENS", "fontsize": 15},
    xlabel_kw={"xlabel": "x [km]"},
    ylabel_kw={"ylabel": "y [km]"},
    cbarlabel_kw={"label": "$h_{cp}$ [m]"},
    cmap="Blues",
    figsize=(9, 7),
)

plots.contour(
    x=ds.x / 1e3, y=ds.y / 1e3,
    contour=algo_all.GUST.isel(time=t_idx),
    fig=fig, ax=ax, levels=[0.5], colors="green", linewidths=1.5
)

# Interactive Jupyter explorer across variables, time, and vertical levels
plots.show_map_interactive_Jupyter(
    dim_x="x", dim_y="y", dim_z="z", dim_time="time",
    dataset=ds, xdata=ds.x / 1e3, ydata=ds.y / 1e3, zdata=ds.z
)
```

---

## Tutorials

The [`tutorial/`](tutorial/) directory contains two step-by-step Jupyter Notebooks along with a sample NetCDF dataset ([`tutorial/tutorial.nc`](tutorial/tutorial.nc)) demonstrating complete analysis and visualization pipelines:

1. **[`tutorial/tutorial_coldpool.ipynb`](tutorial/tutorial_coldpool.ipynb)** — *Cold Pool Detection Algorithm*:
   - Standardizing SI units, projecting staggered C-grid velocities (`netcdf.interp_to_grid`), running `coldpool.launch_algorithm` and `coldpool.launch_algorithm_alltimes`, and plotting mixed-layer height ($h_{\mathrm{mix}}$), cold pool depth ($h_{\mathrm{cp}}$), virtual potential temperature ($\theta_{v,\mathrm{mix}}$), and vertical lifting along gust fronts.
2. **[`tutorial/tutorial_organization.ipynb`](tutorial/tutorial_organization.ipynb)** — *Quantifying Convective Aggregation and Alignment*:
   - Detecting 3D updraft cores (`updraft.updraft_alltimes`), computing $I_{\mathrm{org}}$ and $L_{\mathrm{org}}$ (`aggregation.Lorg_alltimes`), computing 2D normalized FFT autocorrelation (`autocorrelation.normalized_autocorrelation_alltimes`), and measuring convective alignment via multi-angle 2D Gaussian convolution and periodic 1D peak fitting (`autocorrelation.anisotropy_alltimes`).

## Scientific References

- **Cold Pool & Gust Front Detection**: Rochetin, N., Hohenegger, C., & Touzé, B. (2021). *Cold pool dynamics and their impact on convective organization*. Journal of the Atmospheric Sciences.
- **Updraft Core Detection**: Tompkins, A. M. (2001). *Organization of tropical convection in low vertical wind shears: The role of cold pools*. Journal of the Atmospheric Sciences, 58(13), 1650–1672.
- **Organization Index ($I_{\mathrm{org}}$)**: Tompkins, A. M., & Semie, A. G. (2017). *Organization of tropical convection in low vertical wind shears: Role of updraft entrainment*. Journal of Advances in Modeling Earth Systems, 9(2), 1046–1068.
- **Organization Length Scale ($L_{\mathrm{org}}$)**: Biagioli, G., & Tompkins, A. M. (2023). *Dimensionless parameters for convective self-aggregation*. Journal of Advances in Modeling Earth Systems.
- **Thermodynamic Relationships**: Bolton, D. (1980). *The computation of equivalent potential temperature*. Monthly Weather Review, 108(7), 1046–1053.

---

## License & Contact

- **Author**: Malek Segueni ([malek.segueni@lmd.ipsl.fr](mailto:malek.segueni@lmd.ipsl.fr)) — Laboratoire de Météorologie Dynamique (LMD / IPSL)
- **License**: Distributed under the **MIT License**. See [`pyproject.toml`](pyproject.toml) for package metadata.
