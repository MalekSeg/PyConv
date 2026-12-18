import math
import time as timeit
import dask.array as da
from dask import delayed
import numpy as np
import numba as nb
import scipy.fft as sfft
from scipy.signal import correlate2d
import traceback
import xarray as xr
import matplotlib.pyplot as plt
from PyConv import util

# =============================================================================
# High-Performance Convolution & Autocorrelation Engines (Numba & FFT)
# =============================================================================

@nb.njit
def numba_multi_angle_conv_nb(autocorr_2d, gaussians_3d):
    """
    Fast convolution of a 2D autocorrelation (ny, nx) with a 3D stack of rotated Gaussians (n_angles, ny, nx).
    Returns 1D array of convolution values for each angle.
    """
    n_angles, ny, nx = gaussians_3d.shape
    n_pixels = float(ny * nx)
    conv_out = np.empty(n_angles, dtype=np.float64)

    for ia in range(n_angles):
        s = 0.0
        for y in range(ny):
            for x in range(nx):
                s += autocorr_2d[y, x] * gaussians_3d[ia, y, x]
        conv_out[ia] = s / n_pixels

    return conv_out


def _gaussian_grid(length: int, width: int, gaussian_length, mu):
    """Build centered coordinate vectors (x_c, y_c) for evaluating rotated 2D Gaussians."""
    xx = np.linspace(3.0 / gaussian_length[0], 3.0 / gaussian_length[1], length)
    yy = np.linspace(3.0 / gaussian_length[0], 3.0 / gaussian_length[1], width)
    mu_arr = np.asarray(mu, dtype=np.float64)
    return xx - mu_arr[0], yy - mu_arr[1]


def _gaussian_params(theta: np.ndarray, sigma: np.ndarray, direction: str, origin: str):
    """Precompute inverse-covariance entries and normalization factors for each angle."""
    sigma_arr = np.asarray(sigma, dtype=np.float64)
    _, passage = np.linalg.eig(sigma_arr)
    n_angles = len(theta)
    a_arr = np.empty(n_angles, dtype=np.float64)
    b_arr = np.empty(n_angles, dtype=np.float64)
    c_arr = np.empty(n_angles, dtype=np.float64)
    norm_inv = np.empty(n_angles, dtype=np.float64)
    for ia, ang in enumerate(theta):
        rot_sig = rotate_sigma(
            sigma=sigma_arr,
            theta=float(ang),
            direction=direction,
            origin=origin,
            passage=passage,
        )
        det = float(np.linalg.det(rot_sig))
        inv = np.linalg.inv(rot_sig)
        a_arr[ia] = inv[0, 0]
        b_arr[ia] = 0.5 * (inv[0, 1] + inv[1, 0])
        c_arr[ia] = inv[1, 1]
        norm_inv[ia] = 1.0 / np.sqrt((2.0 * np.pi) ** 2 * det)
    return a_arr, b_arr, c_arr, norm_inv


@nb.njit(nogil=True)
def numba_multi_angle_conv_onthefly_nb(ac_2d, x_c, y_c, a_arr, b_arr, c_arr, norm_inv):
    """Compute multi-angle Gaussian convolution directly from 2D autocorrelation without allocating (n_angles, ny, nx)."""
    n_angles = len(a_arr)
    ny, nx = ac_2d.shape
    n_pixels = float(ny * nx)
    conv_out = np.empty(n_angles, dtype=np.float64)

    for iy in range(ny):
        for ix in range(nx):
            if math.isnan(ac_2d[iy, ix]):
                conv_out[:] = np.nan
                return conv_out

    use_bounds = nx >= 2 and x_c[-1] > x_c[0]
    x0 = x_c[0]
    inv_dx = (nx - 1) / (x_c[-1] - x0) if use_bounds else 0.0

    for ia in range(n_angles):
        a = a_arr[ia]
        b = b_arr[ia]
        c = c_arr[ia]
        det_inv = a * c - b * b
        s = 0.0
        if use_bounds and a > 0.0 and det_inv > 0.0:
            for iy in range(ny):
                yv = y_c[iy]
                disc = a * 80.0 - det_inv * yv * yv
                if disc < 0.0:
                    continue
                sq = math.sqrt(disc)
                x_lo = (-b * yv - sq) / a
                x_hi = (-b * yv + sq) / a
                j0 = int(math.floor((x_lo - x0) * inv_dx))
                j1 = int(math.ceil((x_hi - x0) * inv_dx))
                if j0 < 0:
                    j0 = 0
                if j1 >= nx:
                    j1 = nx - 1
                for ix in range(j0, j1 + 1):
                    xv = x_c[ix]
                    fac = a * xv * xv + 2.0 * b * xv * yv + c * yv * yv
                    if fac <= 80.0:
                        s += ac_2d[iy, ix] * math.exp(-0.5 * fac)
        else:
            for iy in range(ny):
                yv = y_c[iy]
                for ix in range(nx):
                    xv = x_c[ix]
                    fac = a * xv * xv + 2.0 * b * xv * yv + c * yv * yv
                    s += ac_2d[iy, ix] * math.exp(-0.5 * fac)
        conv_out[ia] = (s * norm_inv[ia]) / n_pixels

    return conv_out


@nb.njit(nogil=True)
def numba_gaussian_means_nb(x_c, y_c, a_arr, b_arr, c_arr, norm_inv):
    """Compute spatial mean of each rotated 2D Gaussian without allocating (n_angles, ny, nx)."""
    n_angles = len(a_arr)
    ny = len(y_c)
    nx = len(x_c)
    n_pixels = float(ny * nx)
    means_out = np.empty(n_angles, dtype=np.float64)

    use_bounds = nx >= 2 and x_c[-1] > x_c[0]
    x0 = x_c[0]
    inv_dx = (nx - 1) / (x_c[-1] - x0) if use_bounds else 0.0

    for ia in range(n_angles):
        a = a_arr[ia]
        b = b_arr[ia]
        c = c_arr[ia]
        det_inv = a * c - b * b
        s = 0.0
        if use_bounds and a > 0.0 and det_inv > 0.0:
            for iy in range(ny):
                yv = y_c[iy]
                disc = a * 80.0 - det_inv * yv * yv
                if disc < 0.0:
                    continue
                sq = math.sqrt(disc)
                x_lo = (-b * yv - sq) / a
                x_hi = (-b * yv + sq) / a
                j0 = int(math.floor((x_lo - x0) * inv_dx))
                j1 = int(math.ceil((x_hi - x0) * inv_dx))
                if j0 < 0:
                    j0 = 0
                if j1 >= nx:
                    j1 = nx - 1
                for ix in range(j0, j1 + 1):
                    xv = x_c[ix]
                    fac = a * xv * xv + 2.0 * b * xv * yv + c * yv * yv
                    if fac <= 80.0:
                        s += math.exp(-0.5 * fac)
        else:
            for iy in range(ny):
                yv = y_c[iy]
                for ix in range(nx):
                    xv = x_c[ix]
                    fac = a * xv * xv + 2.0 * b * xv * yv + c * yv * yv
                    s += math.exp(-0.5 * fac)
        means_out[ia] = (s * norm_inv[ia]) / n_pixels

    return means_out


@nb.njit(nogil=True)
def numba_build_gaussians_nb(x_c, y_c, a_arr, b_arr, c_arr, norm_inv):
    """Evaluate rotated 2D Gaussian filters of shape (n_angles, ny, nx)."""
    n_angles = len(a_arr)
    ny = len(y_c)
    nx = len(x_c)
    out = np.empty((n_angles, ny, nx), dtype=np.float64)
    for ia in range(n_angles):
        a = a_arr[ia]
        b = b_arr[ia]
        c = c_arr[ia]
        nv = norm_inv[ia]
        for iy in range(ny):
            yv = y_c[iy]
            for ix in range(nx):
                xv = x_c[ix]
                fac = a * xv * xv + 2.0 * b * xv * yv + c * yv * yv
                out[ia, iy, ix] = math.exp(-0.5 * fac) * nv
    return out


def compute_fast_autocorr_2d(image: np.ndarray, periodic: bool) -> np.ndarray:
    """
    Computes 2D normalized autocorrelation via Fast Fourier Transform (Wiener-Khinchin theorem).

    Parameters
    ----------
    image : np.ndarray, shape (ny, nx)
        2D field.

    periodic : bool
        If True the domain is considered periodic in x and y: circular autocorrelation
        (no padding, every lag sums over all pixels, what leaves on one side re-enters
        on the other).
        If False the image is zero-padded: the autocorrelation at lag (dy, dx) only sums
        over the pixels that overlap, so it decays artificially toward large lags.

    Principle
    ---------
    The autocorrelation at lag (dy, dx) is  AC(dy, dx) = sum_{y,x} I(y,x) * I(y+dy, x+dx).
    Computing it directly costs O(N^2). The Wiener-Khinchin theorem says that the AC is the
    inverse Fourier transform of the power spectrum |F|^2, where F = FFT(I). 
    Since |F|^2 = F * conj(F) (a complex number times its conjugate is its squared modulus,
    a real >= 0 number), this costs only O(N log N).
    """
    util.check_ndarray(image, "image", min_ndim=2, max_ndim=2)
    ny, nx = image.shape

    # Remove the mean: the AC then measures spatial covariance of the anomalies,
    # not the (huge) contribution of the mean value.
    mean_val = np.nanmean(image)
    if np.isnan(mean_val):
        return np.full((ny, nx), np.nan, dtype=np.float64)
    if np.isnan(image).any():
        image = np.nan_to_num(image, nan=0.0)
    c_img = image - mean_val

    if periodic:
        # Circular AC: no padding, the FFT is intrinsically periodic (the image is
        # implicitly tiled) which is exactly what a periodic domain is.
        # 1) FFT of the anomaly field (rfft2 = real-input FFT, keeps half of the spectrum).
        # 2) f * conj(f) = |f|^2 : power spectrum (real, >= 0, no phase information).
        # 3) irfft2 goes back to physical space: AC for every lag, with lag (0, 0) at
        #    index [0, 0] and negative lags wrapped at the end of the array.
        #    s=(ny, nx) is needed to recover the right size when nx is odd.
        f = sfft.rfft2(c_img)
        full_corr = sfft.irfft2(f * np.conj(f), s=(ny, nx))
        # 4) Roll the zero lag to index ((ny-1)//2, (nx-1)//2), the same location as in
        #    the non periodic case, so the autocorrelation is centered identically.
        autocorr = np.roll(full_corr, ((ny - 1) // 2, (nx - 1) // 2), axis=(0, 1))
    else:
        # Zero-padding to (2ny-1, 2nx-1): the FFT is intrinsically periodic (the image is
        # implicitly tiled). Padding with zeros avoids wrap-around so that the AC at large
        # lags is not contaminated by the opposite side of the image.
        pad_shape = (2 * ny - 1, 2 * nx - 1)

        # 1) FFT of the (padded) anomaly field.
        f = sfft.rfft2(c_img, s=pad_shape)

        # 2) f * conj(f) = |f|^2 : power spectrum (real, >= 0). It has no phase information,
        #    i.e. no information on *where* structures are, only on their scales/orientations.
        # 3) irfft2 goes back to physical space: the result is the AC for every lag, with
        #    lag (0, 0) at index [0, 0] and negative lags wrapped at the end of the array.
        # 4) fftshift moves the zero lag to the center of the (2ny-1, 2nx-1) array.
        full_corr = sfft.fftshift(sfft.irfft2(f * np.conj(f), s=pad_shape))

        # Crop an (ny, nx) window of lags around the center (same size as the input image).
        sy = (ny - 1) // 2 if ny % 2 != 0 else ny // 2
        sx = (nx - 1) // 2 if nx % 2 != 0 else nx // 2
        autocorr = full_corr[sy:sy + ny, sx:sx + nx]

    # Normalize by the maximum, which is the zero-lag value (the variance), so AC(0,0) = 1.
    # Return NaN for flat/dry zero-variance slices instead of raising (matches compute_fast_autocorr_3d).
    max_val = np.max(autocorr)
    if not np.isfinite(max_val) or max_val <= 0:
        return np.full((ny, nx), np.nan, dtype=np.float64)
    return autocorr / max_val


def compute_fast_autocorr_3d(image_3d: np.ndarray, periodic: bool) -> np.ndarray:
    """
    Computes batched 3D normalized autocorrelation across all timesteps via vectorized FFT.
    See compute_fast_autocorr_2d for the meaning of `periodic` (circular AC if True,
    zero-padded AC if False).
    """
    util.check_ndarray(image_3d, "image_3d", min_ndim=3, max_ndim=3)
    nt, ny, nx = image_3d.shape
    means = np.nanmean(image_3d, axis=(-2, -1), keepdims=True)
    if np.isnan(image_3d).any():
        image_3d = np.nan_to_num(image_3d, nan=0.0)
    c_data = image_3d - means
    if periodic:
        # Circular AC (no padding), zero lag rolled to ((ny-1)//2, (nx-1)//2)
        F = sfft.rfft2(c_data, axes=(-2, -1))
        power = F * np.conj(F)
        full_corr = sfft.irfft2(power, s=(ny, nx), axes=(-2, -1))
        autocorr = np.roll(full_corr, ((ny - 1) // 2, (nx - 1) // 2), axis=(-2, -1))
    else:
        # Zero-padded AC
        pad_shape = (2 * ny - 1, 2 * nx - 1)
        F = sfft.rfft2(c_data, s=pad_shape, axes=(-2, -1))
        power = F * np.conj(F)
        full_corr = sfft.irfft2(power, s=pad_shape, axes=(-2, -1))
        full_corr = sfft.fftshift(full_corr, axes=(-2, -1))
        sy = (ny - 1) // 2 if ny % 2 != 0 else ny // 2
        sx = (nx - 1) // 2 if nx % 2 != 0 else nx // 2
        autocorr = full_corr[:, sy:sy + ny, sx:sx + nx]
    maxs = np.max(autocorr, axis=(-2, -1), keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        autocorr = np.where(maxs > 0, autocorr / maxs, np.nan)
    return autocorr


mu = np.array([0.0, 0.0])  # Gaussian mean value
sigma = np.array([[1.0, -0.985],[-0.985, 1.0]])  # Gaussian variance
theta_range_rad = np.linspace(0, np.pi, 100)    # Angle values for gaussian filter
theta_range_degree = theta_range_rad * 180 / np.pi
max_amplitude = 1 / (np.sqrt((2*np.pi)**2 * np.linalg.det(sigma)))

def normalized_autocorrelation(
        image: xr.DataArray | np.ndarray,
        periodic: bool = False,
        dim_x: str | None = None,
        dim_y: str | None = None,
        verbose: bool = True,
):
    """
    Compute the normalized spatial 2D autocorrelation of a 2D or N-D field
    (e.g., (y, x) or (time, y, x)) via Fast Fourier Transform (Wiener-Khinchin theorem).

    Supports NumPy arrays as well as eager or Dask-backed ``xr.DataArray`` inputs.

    Parameters
    ----------
    image : xr.DataArray or np.ndarray
        2D or N-D array whose last two spatial dimensions (or ``dim_y``, ``dim_x``)
        undergo autocorrelation.

    periodic : bool, default False
        If True the domain is periodic (circular autocorrelation, no padding).
        If False the field is zero-padded along the spatial axes.

    dim_x : str or None, default None
        Name of the x dimension when ``image`` is an ``xr.DataArray``.
        If None, uses the last dimension of ``image``.

    dim_y : str or None, default None
        Name of the y dimension when ``image`` is an ``xr.DataArray``.
        If None, uses the second-to-last dimension of ``image``.

    verbose : bool, default True
        If True print timing information.

    Returns
    -------
    autocorrelation : xr.DataArray or np.ndarray
        Normalized autocorrelation with the same shape (and dims/coords for DataArray)
        as ``image``.

    Credits : A. Hennequin, S. Abramian
    """
    util.check_type(image, (xr.DataArray, np.ndarray), "image")
    util.check_type(periodic, (bool, np.bool_), "periodic")
    if dim_x is not None:
        util.check_dim_names((dim_x, "dim_x"))
    if dim_y is not None:
        util.check_dim_names((dim_y, "dim_y"))
    util.check_type(verbose, bool, "verbose")
    try:
        show_timer = util.should_log_time(verbose, image)
        if show_timer:
            start_time = timeit.time()
            print("Normalized autocorrelation...", end="\r")

        if isinstance(image, xr.DataArray):
            if image.ndim < 2:
                raise ValueError("image must have at least 2 dimensions")
            dy = dim_y if dim_y is not None else image.dims[-2]
            dx = dim_x if dim_x is not None else image.dims[-1]
            util.check_dataarray(image, "image", required_dims=[dy, dx])

            # Keep (y, x) core dims unchunked so each 2D FFT slice runs lazily per block
            img_ready = util.ensure_core_dim_unchunked(image.astype(np.float64), [dy, dx])
            autocorrelation = xr.apply_ufunc(
                lambda img: compute_fast_autocorr_2d(img, bool(periodic)),
                img_ready,
                input_core_dims=[[dy, dx]],
                output_core_dims=[[dy, dx]],
                dask="parallelized",
                vectorize=True,
                output_dtypes=[np.float64],
            )
            name = image.name.strip() if (image.name and image.name.strip()) else ""
            suffix = f"_{name}" if name else ""
            autocorrelation = autocorrelation.rename(f"Autocorr{suffix}").assign_attrs({
                "long_name": f"Autocorrelation from {name} map" if name else "Autocorrelation",
                "units": "",
            })
        else:
            img_np = np.asarray(image, dtype=np.float64)
            if img_np.ndim < 2:
                raise ValueError("image must have at least 2 dimensions")
            if img_np.ndim == 2:
                autocorrelation = compute_fast_autocorr_2d(img_np, bool(periodic))
            elif img_np.ndim == 3:
                autocorrelation = compute_fast_autocorr_3d(img_np, bool(periodic))
            else:
                lead_shape = img_np.shape[:-2]
                ny, nx = img_np.shape[-2], img_np.shape[-1]
                flat = img_np.reshape(-1, ny, nx)
                autocorrelation = compute_fast_autocorr_3d(flat, bool(periodic)).reshape(lead_shape + (ny, nx))

        if show_timer:
            end_time = timeit.time()
            print("Normalized autocorrelation... Done" + f"\t({end_time - start_time:.2f}s)")

        return autocorrelation
    except Exception:
        print(f"normalized_autocorrelation failed\n{traceback.format_exc()}")
        return None



def multivariate_gaussian(pos: np.ndarray, 
                          mu: np.ndarray, 
                          sigma: np.ndarray):
    """
    From positions given by pos matrix, multivariate_gaussian return the associated values
    
    Parameters
    ----------
    pos : np.array 
        3D array of size n*n*2 with coordinate positions for each point in grid
    
    mu : np.array 
        1D vector of size 2 with x mean and y mean
    
    sigma : np.array 
        2*2 covariance matrix (between x and y)
    
    Returns
    -------
    2D Gaussian : np.array
        2D gaussian array of mean equal to mu and variance to sigma over the pos grid
    
    Credits : S. Abramian, A. Hennequin
    """
    util.check_type(pos, (np.ndarray, xr.DataArray), "pos")
    util.check_type(mu, (np.ndarray, list, tuple), "mu")
    util.check_type(sigma, (np.ndarray, list, tuple), "sigma")
    try:
        if len(pos.shape) != 3:
            raise ValueError("pos must be a 3D array")
        
        if pos.shape[-1] != 2:
            raise ValueError(
                "last number of shape must be equal to 2 as it "+
                "deals with 2D coordinates"
            )
        
        if sigma.shape[0] != mu.shape[0]:
            raise ValueError("sigma and mu are not the same size")
        
        n_dimension = mu.shape[0]
        sigma_det = np.linalg.det(sigma)
        sigma_inv = np.linalg.inv(sigma)
        normalization_ratio = np.sqrt((2 * np.pi) ** n_dimension * sigma_det)
        
        # This einsum call calculates (x-mu)T.Sigma-1.(x-mu) in a vectorized
        # way across all the input variables.
        fac = np.einsum("...k,kl,...l->...", pos - mu, sigma_inv, pos - mu)
        
        return np.exp(fac / (-2)) / normalization_ratio
    except Exception:
        print("multivariate_gaussian failed")
        traceback.print_exc()
        return
    

def rotate_sigma(sigma: np.ndarray,
                 theta: float,
                 direction = 'trigonometric',
                 origin = 'lower',
                 passage: np.ndarray | None = None):
    """
    Returns a 2d gaussian with the principal axis oriented to theta compared to the horizontal.
    
    Addendum (M. Siron): Args
        theta (float) [rad]: angle of rotation of the image with a sign matching the trigonometric convention (<0 clockwise, >0 otherwise),
        with the reference angle being 0rad when it matches the horizontal axis of the original reference frame.
        direction (str): if set to 'trigonometric', the rotation of the gaussian is performed in the *trigonometric* direction,
        assuming that the old axes [vertical (Oy) and horizontal (Ox)] are unchanged and define the new frame of reference,
        in which the gaussian has been rotated. The rotation matrix is therefore R(-\theta).
        If set to 'clockwise', the rotation is performed anti-trigonometrically (clockwise) with the rotation matrix R(\theta).
        
        #######WARNING: the 'trigonometric' direction is defined in a (x,y) plane with the origin in the bottom 
    
    Parameters
    ----------
    sigma : np.array
        covariance in standard base
    
    theta : float
        angle wrt. the horizontal axis of the reference frame
    
    direction : str, default 'trigonometric'
        Rotation direction ('trigonometric' or 'clockwise').
    
    origin : str, default 'lower'
        Origin of the image ('lower' or 'upper').
    
    Returns
    -------
    rotated_sigma : np.array
        rotated covariance matrix at angle theta
    """
    util.check_type(sigma, (np.ndarray, list, tuple), "sigma")
    util.check_type(theta, (int, float, np.number), "theta")
    util.check_option(direction, ("trigonometric", "clockwise"), "direction")
    util.check_option(origin, ("lower", "upper"), "origin")
    try:
        def get_rotation_matrix(angle):
            return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        
        assert direction == 'trigonometric' or direction == 'clockwise', "The direction of the rotation of the gaussian must match one of the two available conventions : 'clockwise' or 'trigonometric'. By default, 'trigonometric' should be preferred."
        assert origin == 'lower' or origin == 'upper', 'The position of the origin of the display of the original image must be either "lower" (when it is the bottom left corner) or "upper" (when it is the top left corner). Other origins (top right, bottom right) are not currently supported.'    
        
        # Since the rotation is performed on matrices, the rotation is defined with respect to the convention of matrix indices (i,j).
        # Thus, for data with the convention of field positions (x,y), the rotation will be performed with the opposite angle.
        if origin == 'lower':
            rotation_angle = - theta
        else:
            rotation_angle = theta
        
        # The rotation direction is defined with respect to the convention of matrix indices (i,j).
        if direction == 'trigonometric':
            rotation_matrix = get_rotation_matrix(rotation_angle)
        else:
            rotation_matrix = get_rotation_matrix(- rotation_angle)    
        
        if sigma.shape != (2, 2):
            raise ValueError("covariance matrix size must be (2,2)")
        
        if passage is None:
            _, passage = np.linalg.eig(sigma)
        matrix_product = np.dot(rotation_matrix, passage)
        rotated_sigma = matrix_product.T @ sigma @ matrix_product
        
        return rotated_sigma
    except Exception:
        print("rotate_sigma failed")
        traceback.print_exc()
        return


def convolution_with_gaussian(
        autocorrelation: np.ndarray,
        theta: float,
        mu: np.ndarray, 
        sigma: np.ndarray, 
        origin = 'lower', 
        direction = 'trigonometric', 
        gaussian_length = [-1, 1],
        plot_gaussian = False,
        cmap="seismic",
    ):
    """
    Scalar product between autocorrelation image and a gaussian with certain angle theta
    (in the trigonometric direction, where 0° defines the horizontal axis (Ox)).
    
    Parameters
    ----------
    autocorrelation : np.array
        autocorrelation 2D array.
    
    theta : float
        Angle [rad] of the axis along which we compute a Gaussian.
    
    mu : np.array 
        1D vector of size 2 with x mean and y mean
    
    sigma : np.array 
        2*2 covariance matrix (between x and y)
    
    [Addendum of M. Siron on May 18th, 2023.]    
    origin : str
        defines whether the original image / data had its origin in the bottom left 
        corner ('lower') or the top left corner ('upper').The reason to the existence 
        of this parameter is the 'xarray' module, which displays data with a bottom 
        left origin (growing 'x' and 'y' values), *while* the data are in fact stored
        as a numpy ndarray, which has a matrix-wise storage type, thereby storing data
        with the origin in the top left corner (growing indices of rows 'i' corresponding
        to decreasing axis 'y', and growing indices of columns 'j' corresponding to
        increasing axis 'x'). Thus, in case the original data are of type 'xarray.Dataset'
        or 'xarray.DataArray', the convolution with the gaussian function will be
        performed on the corresponding numpy.ndarray representation, which is the 
        HORIZONTAL TRANSPOSE of the original data, for the numpy.ndarray matrix has
        its origin in the top left corner. To adress this, the input array (numpy.ndarray)
        'autocorrelation' is transposed horizontally prior to the convolution
        operation, so that the angles match the orientation of the autocorrelation
        image when it is plotted with the origin in the bottom left corner. On the 
        contrary, if the initial image was a 'numpy.ndarray' or a matrix, so that 
        the image *did* have its origin in the top left corner, it will not be 
        transposed prior to the convolution, so that the result of the convolution
        (and the corresponding angle) matches the original display of the image.
    direction : str
        if set to 'trigonometric', the rotation of the gaussian is performed in the
        *trigonometric* direction, assuming that the old axes [vertical (Oy) and 
        horizontal (Ox)] are unchanged and still define the new frame of reference 
        in which the gaussian has been rotated. The rotation matrix is therefore 
        R(-\theta). If set to 'clockwise', the rotation is performed anti-trigonometrically
        (clockwise) with the rotation matrix R(\theta).
    
    gaussian_length : list, default [-1, 1]
        Half-domain extent along each axis used to evaluate the Gaussian filter.
    
    plot_gaussian : bool, default to False
        If True plots a 2D plot of the calculated gaussian before convolution
    
    cmap : str, default "seismic"
        Colormap used when plot_gaussian is True.
    
    Returns
    -------
    convolution : np array
        convolution between autocorrelation image and gaussian function
    
    gaussian_filter : np.ndarray, shape (x, y)
        Gaussian filter at angle theta.
    """
    try:
        assert origin == 'lower' or origin == 'upper', ('The position of the origin of the display of the' 
                                                        +'original image must be either "lower"'
                                                        +'(when it is the bottom left corner) or "upper"'
                                                        +'(when it is the top left corner). Other origins'
                                                        +'(top right, bottom right) are not currently supported.')
        length = autocorrelation.shape[1]
        width = autocorrelation.shape[0]
        # [-1, 1] maps to [-3, 3] (full domain); [-0.5, 0.5] maps to [-6, 6] (half length, 1/4 domain area)
        x = np.linspace(3.0 / gaussian_length[0], 3.0 / gaussian_length[1], length)
        y = np.linspace(3.0 / gaussian_length[0], 3.0 / gaussian_length[1], width)
        x, y = np.meshgrid(x, y)
        
        # positions will store x,y coordinates of desired points
        positions = np.empty(x.shape + (2,))
        positions[:, :, 0] = x
        positions[:, :, 1] = y
        
        # 'rotate_sigma()' rotates images in the anti-trigonometric direction 
        # (assuming that the old axes are unchanged and define the new reference frame)
        # and the angle '0' corresponds to a horizontal gaussian filter. 
        # On the contrary, we decide to put a 'minus' sign so as to have trigonometric 
        # rotations and an offset of '-\pi/2' so that the reference angle '0' 
        # now defines a vertical gaussian pointing upwards.
        
        rot_sig = rotate_sigma(sigma=sigma, theta=theta, 
                                direction=direction, origin=origin)
        gaussian_filter = multivariate_gaussian(pos=positions,
                                                 mu=mu,
                                                 sigma=rot_sig)
        #- theta - np.pi/2)  # Initially : "theta" ; then "theta+pi/2"
        autocorr_np = np.asarray(autocorrelation, dtype=np.float64)
        convolution_value = float(np.mean(autocorr_np * gaussian_filter))
        
        if plot_gaussian:
            fig, ax = plt.subplots(figsize=(18,12), dpi=100)
            sc = ax.pcolor(autocorr_np, cmap=cmap)
            cbar = fig.colorbar(sc, ax=ax)
            ax.contourf(gaussian_filter, origin=origin, alpha=0.4)
            ax.set_xlabel("x [px]")
            ax.set_ylabel("y [px]")
            ax.set_title(
                f"Autocorrelation - Gaussian - Convolution : {convolution_value}",
                fontsize=30)
            fig.tight_layout()
        
        return convolution_value, gaussian_filter
    except Exception:
        print(f"convolution_with_gaussian failed\n{traceback.format_exc()}")
        return None, None
    

def multi_angle_convolution(
        autocorrelation: xr.DataArray | np.ndarray,
        theta_range_rad: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
        origin: str = 'lower',
        direction: str = 'trigonometric',
        gaussian_length = [-1, 1],
        dim_x: str | None = None,
        dim_y: str | None = None,
        verbose: bool = True,
    ):
    """
    Compute the convolution between a 2D or N-D autocorrelation field and an
    elongated 2D Gaussian kernel rotated over ``theta_range_rad``.

    Supports NumPy arrays (2D, via Numba) and eager or Dask-backed ``xr.DataArray``
    inputs (2D or N-D, via lazy ``xr.dot``).

    Parameters
    ----------
    autocorrelation : xr.DataArray or np.ndarray
        2D or N-D autocorrelation field.

    theta_range_rad : array-like
        Angles [rad] of the Gaussian filter.

    mu : np.ndarray
        1D vector of length 2 giving the (x, y) mean of the Gaussian.

    sigma : np.ndarray
        2x2 covariance matrix of the Gaussian.

    origin : str, default 'lower'
        Grid origin convention ('lower' or 'upper').

    direction : str, default 'trigonometric'
        Rotation direction ('trigonometric' or 'clockwise').

    gaussian_length : list or tuple of 2 floats, default [-1, 1]
        Relative extent of the 2D Gaussian wrt the domain: [-1, 1] spans the full
        domain; [-0.5, 0.5] spans half the domain length.

    dim_x : str or None, default None
        Name of the x dimension when ``autocorrelation`` is an ``xr.DataArray``.
        If None, uses the last dimension.

    dim_y : str or None, default None
        Name of the y dimension when ``autocorrelation`` is an ``xr.DataArray``.
        If None, uses the second-to-last dimension.

    verbose : bool, default True
        If True print timing details.

    Returns
    -------
    gaussians : xr.DataArray or np.ndarray, shape (angle, y, x)
        Gaussian filter evaluated for each angle in ``theta_range_rad``.

    convolution : xr.DataArray or np.ndarray, shape (..., angle)
        Mean product between ``autocorrelation`` and each rotated Gaussian.
    """
    util.check_type(autocorrelation, (xr.DataArray, np.ndarray), "autocorrelation")
    util.check_type(theta_range_rad, (xr.DataArray, np.ndarray, list, tuple), "theta_range_rad")
    if dim_x is not None:
        util.check_dim_names((dim_x, "dim_x"))
    if dim_y is not None:
        util.check_dim_names((dim_y, "dim_y"))
    util.check_type(verbose, bool, "verbose")
    try:
        show_timer = util.should_log_time(verbose, autocorrelation)
        if show_timer:
            start_time = timeit.time()
            print("Multi angle convolution...", end="\r")

        theta = np.asarray(theta_range_rad, dtype=float)
        if isinstance(autocorrelation, xr.DataArray):
            if autocorrelation.ndim < 2:
                raise ValueError("autocorrelation must have at least 2 dimensions")
            dy = dim_y if dim_y is not None else autocorrelation.dims[-2]
            dx = dim_x if dim_x is not None else autocorrelation.dims[-1]
            util.check_dataarray(autocorrelation, "autocorrelation", required_dims=[dy, dx])
            x_coord = autocorrelation[dx]
            y_coord = autocorrelation[dy]
            length = len(x_coord)
            width = len(y_coord)
        else:
            if autocorrelation.ndim != 2:
                raise ValueError("NumPy autocorrelation must be 2D (ny, nx)")
            length = autocorrelation.shape[1]
            width = autocorrelation.shape[0]

        n_angles = len(theta)
        x_c, y_c = _gaussian_grid(length, width, gaussian_length, mu)
        a_arr, b_arr, c_arr, norm_inv = _gaussian_params(theta, sigma, direction, origin)

        if isinstance(autocorrelation, xr.DataArray):
            ac_ready = util.ensure_core_dim_unchunked(autocorrelation.astype(np.float64), [dy, dx])
            convolution = xr.apply_ufunc(
                lambda ac_2d: numba_multi_angle_conv_onthefly_nb(
                    ac_2d, x_c, y_c, a_arr, b_arr, c_arr, norm_inv
                ),
                ac_ready,
                input_core_dims=[[dy, dx]],
                output_core_dims=[["angle"]],
                dask="parallelized",
                vectorize=True,
                output_dtypes=[np.float64],
                dask_gufunc_kwargs={"output_sizes": {"angle": n_angles}},
            ).assign_coords(angle=theta)

            if util.is_dask(autocorrelation):
                if n_angles == 0:
                    gaussians_data = da.empty((0, width, length), dtype=np.float64)
                else:
                    angle_chunk = 16
                    chunks = [
                        da.from_delayed(
                            delayed(numba_build_gaussians_nb)(
                                x_c,
                                y_c,
                                a_arr[s:s + angle_chunk],
                                b_arr[s:s + angle_chunk],
                                c_arr[s:s + angle_chunk],
                                norm_inv[s:s + angle_chunk],
                            ),
                            shape=(min(angle_chunk, n_angles - s), width, length),
                            dtype=np.float64,
                        )
                        for s in range(0, n_angles, angle_chunk)
                    ]
                    gaussians_data = da.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
            else:
                gaussians_data = numba_build_gaussians_nb(x_c, y_c, a_arr, b_arr, c_arr, norm_inv)

            gaussians = xr.DataArray(
                data=gaussians_data,
                dims=("angle", dy, dx),
                coords={"angle": theta, dy: y_coord, dx: x_coord},
                name="Gaussians",
                attrs={"long_name": "Gaussians along angles.", "units": ""},
            )
            ac_name = (
                autocorrelation.name.strip()
                if (autocorrelation.name and autocorrelation.name.strip())
                else ""
            )
            ac_suffix = f"_{ac_name}" if ac_name else ""
            convolution = convolution.rename(f"Convolution{ac_suffix}").assign_attrs({
                "long_name": (
                    f"Convolution between {ac_name if ac_name else 'autocorrelation'} "
                    + f"and gaussian along angles ({theta.min():.2f}; {theta.max():.2f})"
                ),
                "units": "",
            })
            res_g, res_c = gaussians, convolution
        else:
            autocorr_np = np.ascontiguousarray(autocorrelation, dtype=np.float64)
            res_c = numba_multi_angle_conv_onthefly_nb(
                autocorr_np, x_c, y_c, a_arr, b_arr, c_arr, norm_inv
            )
            res_g = numba_build_gaussians_nb(x_c, y_c, a_arr, b_arr, c_arr, norm_inv)

        if show_timer:
            end_time = timeit.time()
            print("Multi angle convolution... Done" + f"\t({end_time - start_time:.2f}s)")

        return res_g, res_c
    except Exception:
        print(f"multi_angle_convolution failed\n{traceback.format_exc()}")
        return None, None


def alignment(
        image: xr.DataArray,
        dim_x: str,
        dim_y: str,
        periodic: bool,
        theta_range_rad: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
        origin: str = 'lower',
        direction: str = 'trigonometric',
        gaussian_length = [-1, 1],
        verbose: bool = True,
    ):
    """
    Alignment of a 2D or N-D field (e.g., (y, x) or (time, y, x)): computes its
    normalized spatial autocorrelation, then the scalar product with an elongated 2D
    Gaussian rotated over ``theta_range_rad``. Supports eager and Dask-backed inputs.

    Parameters
    ----------
    image : xr.DataArray, shape (..., y, x)
        2D or N-D field. Any preprocessing (clipping, transformation...) must be done beforehand.

    dim_x : str
        Name of the x dimension.

    dim_y : str
        Name of the y dimension.

    periodic : bool
        If True the domain is periodic (circular autocorrelation).
        If False the image is zero-padded (regular autocorrelation).

    theta_range_rad : np.ndarray
        Angles [rad] of the Gaussian filter, between 0 and pi.

    mu : np.ndarray
        1D vector of length 2 giving the (x, y) mean of the Gaussian.

    sigma : np.ndarray
        2x2 covariance matrix (between x and y) of the Gaussian.

    origin : str, default 'lower'
        Grid origin convention ('lower' or 'upper').

    direction : str, default 'trigonometric'
        Rotation direction ('trigonometric' or 'clockwise').

    gaussian_length : list or tuple of 2 floats, default [-1, 1]
        Relative extent of the 2D Gaussian wrt the domain.

    verbose : bool, default True
        If True print details.

    Returns
    -------
    autocorrelation : xr.DataArray, shape (..., y, x)
        Normalized autocorrelation field, same dims and coords as input.

    gaussians : xr.DataArray, shape (angle, y, x)
        Gaussian filter for every angle in theta_range_rad.

    gaussian_max : xr.DataArray, shape (..., y, x)
        Gaussian filter at the angle of the convolution maximum.

    convolution : xr.DataArray, shape (..., angle)
        Mean product between autocorrelation and Gaussian for every angle.

    convolution_max_angle : xr.DataArray, shape (...)
        Angle [rad] of the convolution maximum.

    convolution_max : xr.DataArray, shape (...)
        Value of the convolution maximum.

    alignment_score : xr.DataArray, shape (...)
        Normalized alignment score C_max / mean(gaussian_max).
    """
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"))
    util.check_dataarray(image, "image", required_dims=[dim_y, dim_x])
    util.check_type(periodic, (bool, np.bool_), "periodic")
    util.check_type(theta_range_rad, (xr.DataArray, np.ndarray, list, tuple), "theta_range_rad")
    util.check_type(verbose, bool, "verbose")
    try:
        show_timer = util.should_log_time(verbose, image)
        if show_timer:
            start_time = timeit.time()
            print("Alignment...", end="\r")

        theta = np.asarray(theta_range_rad, dtype=float)
        name = image.name.strip() if (image.name and image.name.strip()) else ""
        suffix = f"_{name}" if name else ""

        # 1) Normalized spatial autocorrelation (lazy per slice when Dask-backed)
        autocorrelation = normalized_autocorrelation(
            image=image,
            periodic=periodic,
            dim_x=dim_x,
            dim_y=dim_y,
            verbose=False,
        )
        if autocorrelation is None:
            raise RuntimeError("normalized_autocorrelation failed")

        # 2) Multi-angle Gaussian convolution
        gaussians, convolution = multi_angle_convolution(
            autocorrelation=autocorrelation,
            theta_range_rad=theta,
            mu=mu,
            sigma=sigma,
            origin=origin,
            direction=direction,
            gaussian_length=gaussian_length,
            dim_x=dim_x,
            dim_y=dim_y,
            verbose=False,
        )
        if gaussians is None or convolution is None:
            raise RuntimeError("multi_angle_convolution failed")
        convolution = convolution.rename(f"Convolution{suffix}")

        # 3) Convolution maximum and alignment score
        # Replace all-NaN slices safely before argmax so dry/flat snapshots yield NaNs instead of failing
        valid_conv = convolution.notnull().any(dim="angle")
        imax = convolution.fillna(-np.inf).argmax(dim="angle")
        # Drop the "angle" PandasIndex coordinate before indexing so both 0-D Dask
        # imax (single 2D Dask image) and N-D imax index cleanly without leaving a
        # stray non-dimension "angle" coordinate or triggering pandas.Index.__getitem__.
        gaussians_no_coord = gaussians.drop_vars("angle", errors="ignore")
        angles_da = xr.DataArray(convolution["angle"].values, dims=["angle"])
        x_c, y_c = _gaussian_grid(
            len(autocorrelation[dim_x]), len(autocorrelation[dim_y]), gaussian_length, mu
        )
        a_arr, b_arr, c_arr, norm_inv = _gaussian_params(theta, sigma, direction, origin)
        gauss_means_da = xr.DataArray(
            numba_gaussian_means_nb(x_c, y_c, a_arr, b_arr, c_arr, norm_inv),
            dims=["angle"],
        )
        if util.is_dask(imax):
            gaussian_max = gaussians_no_coord.chunk(
                {"angle": -1, dim_y: -1, dim_x: -1}
            ).isel(angle=imax, drop=True)
            convolution_max_angle = angles_da.chunk({"angle": -1}).isel(angle=imax, drop=True)
            gaussian_max_mean = gauss_means_da.chunk({"angle": -1}).isel(angle=imax, drop=True)
        else:
            gaussian_max = gaussians_no_coord.isel(angle=imax, drop=True)
            convolution_max_angle = angles_da.isel(angle=imax, drop=True)
            gaussian_max_mean = gauss_means_da.isel(angle=imax, drop=True)

        gaussian_max = gaussian_max.where(valid_conv).rename(f"Gaussian_max{suffix}")
        gaussian_max.attrs = {"long_name": "Gaussian at the convolution maximum angle", "units": ""}

        convolution_max_angle = convolution_max_angle.where(valid_conv).rename(f"Convolution_max_angle{suffix}")
        convolution_max_angle.attrs = {"long_name": "Angle of the convolution maximum", "units": "rad"}

        convolution_max = convolution.max(dim="angle", skipna=True).where(valid_conv).rename(f"Convolution_max{suffix}")
        convolution_max.attrs = {"long_name": "Value of the convolution maximum", "units": ""}
        alignment_score = (convolution_max / gaussian_max_mean).where(valid_conv).rename(f"Alignment_score{suffix}")
        alignment_score.attrs = {"long_name": "Normalized alignment score C_max / mean(Gaussian_max)", "units": ""}

        if show_timer:
            end_time = timeit.time()
            print("Alignment... Done" + f"\t({end_time - start_time:.2f}s)")

        return (
            autocorrelation,
            gaussians,
            gaussian_max,
            convolution,
            convolution_max_angle,
            convolution_max,
            alignment_score,
        )
    except Exception:
        print(f"alignment failed\n{traceback.format_exc()}")
        return None, None, None, None, None, None, None
