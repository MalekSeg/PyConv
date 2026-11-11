import time as timeit
from tqdm import tqdm
import numpy as np
import numba as nb
import scipy.fft as sfft
from scipy.optimize import curve_fit
from scipy.signal import correlate2d, find_peaks
from scipy.special import wofz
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


@nb.njit(parallel=True)
def numba_multi_angle_conv_alltimes_nb(autocorr_3d, gaussians_3d):
    """
    Parallel batched convolution across all timesteps.
    autocorr_3d: (nt, ny, nx)
    gaussians_3d: (n_angles, ny, nx)
    Returns: (nt, n_angles)
    """
    nt, ny, nx = autocorr_3d.shape
    n_angles = gaussians_3d.shape[0]
    n_pixels = float(ny * nx)
    conv_out = np.empty((nt, n_angles), dtype=np.float64)

    for it in nb.prange(nt):
        for ia in range(n_angles):
            s = 0.0
            for y in range(ny):
                for x in range(nx):
                    s += autocorr_3d[it, y, x] * gaussians_3d[ia, y, x]
            conv_out[it, ia] = s / n_pixels

    return conv_out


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
        raise ValueError("image is entirely NaN")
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
    max_val = np.max(autocorr)
    if max_val <= 0:
        raise ValueError("max value of autocorrelation is equal to 0")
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
        image: np.array,
        periodic: bool,
        verbose: bool = True
):
    """
    Compute normalized autocorrelation from 2D np.array.
    Accelerated via Fast Fourier Transform (Wiener-Khinchin theorem).
    
    Parameters
    ----------
    image : 2D np.array
        Data (2D) on which to perform autocorrelation.

    periodic : bool
        If True the domain is periodic: circular autocorrelation (no padding).
        If False the image is zero-padded (regular autocorrelation).
    
    verbose : bool, default True,
        If True print details.

    Returns
    -------
    normalized autocorrelation : 2D np.array
        
    Credits : A. Hennequin, S. Abramian
    """
    util.check_type(image, (xr.DataArray, np.ndarray), "image")
    util.check_type(periodic, (bool, np.bool_), "periodic")
    try:
        if verbose:
            start_time = timeit.time()
            print("Normalized autocorrelation...", end="\r")

        if len(image.shape) != 2:
            raise ValueError("image must be a 2D np.array")

        # Fast 2D FFT-based Autocorrelation
        img_np = image.values if hasattr(image, "values") else np.asarray(image)
        autocorrelation = compute_fast_autocorr_2d(img_np, periodic)
        
        if verbose:
            end_time = timeit.time()
            print("Normalized autocorrelation... Done"+
                    f"\t({end_time - start_time:.2f}s)")
                
        return autocorrelation
    except Exception:
        print(f"normalized_autocorrelation failed\n{traceback.format_exc()}")
        return


def normalized_autocorrelation_alltimes(image: xr.DataArray,
                                         dim_x: str,
                                         dim_y: str,
                                         dim_time: str,
                                         periodic: bool,
                                         verbose = True,
                                         progress_bar = True):
    """
    Apply normalized_autocorrelation for all timestep 
    of 'image' xr.DataArray.
    Accelerated via vectorized multi-threaded 3D Fast Fourier Transform.

    Parameters
    ----------
    image : xr.DataArray, shape(time, y, x)
        3D Array on which to perform autocorrelation each timestep.
        Must have dimensions (dim_time,dim_y,dim_x).

    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    dim_time : str
        Name of the time dimension.

    periodic : bool
        If True the domain is periodic: circular autocorrelation (no padding).
        If False the images are zero-padded (regular autocorrelation).

    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar. 
    
    Returns
    -------
    autocorrelation : xr.DataArray, shape(time, y, x)
        Autocorrelation image with same dims and coords as input.
    """
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_time, "dim_time"))
    util.check_dataarray(image, "image", required_dims=[dim_x, dim_y, dim_time])
    util.check_type(periodic, (bool, np.bool_), "periodic")
    # =========================================================================
    # ANCIENT CODE (Kept for reference):
    # =========================================================================
    # try:
    #     x = image[dim_x]
    #     y = image[dim_y]
    #     time = image[dim_time]
    #
    #     if verbose:
    #         if progress_bar:
    #             pbar = tqdm(total=len(time), position=0, leave=True, desc="Normalized autocorrelation")
    #         else:
    #             start_time = timeit.time()
    #             print("Normalized autocorrelation...", end="\r")
    #     
    #     autocorr = xr.DataArray(
    #         data = np.zeros((len(time), len(y), len(x)), dtype=float),
    #         dims = (dim_time, dim_y, dim_x),
    #         coords = {dim_time: time, dim_y: y, dim_x: x},
    #         name = f"Autocorr_{image.name}" if image.name else "Autocorr",
    #         attrs = {"long_name": f"Autocorrelation from {image.name} map" if image.name else "Autocorrelation", 
    #                  "units":""}
    #         )
    #     
    #     for t in range(len(time)):
    #         autocorr[{dim_time: t}] = normalized_autocorrelation(
    #             image = image.isel({dim_time: t}),
    #             verbose = False
    #             )
    #         if verbose and progress_bar:
    #                 pbar.update(1)
    #     
    #     if verbose:
    #         if progress_bar:
    #             pbar.close()
    #         else:
    #             end_time = timeit.time()
    #             print("Normalized autocorrelation... Done"+
    #                     f"\t({end_time - start_time:.2f}s)")
    #     
    #     return autocorr
    # except Exception:
    #     print(f"normalized_autocorrelation_alltimes failed\n{traceback.format_exc()}")
    #     return
    # =========================================================================

    try:
        x = image[dim_x]
        y = image[dim_y]
        time = image[dim_time]

        if verbose:
            start_time = timeit.time()
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, desc="Normalized autocorrelation")
            else:
                print("Normalized autocorrelation...", end="\r")

        # Reorder array to contiguous (dim_time, dim_y, dim_x)
        data_3d = image.transpose(dim_time, dim_y, dim_x).values.astype(np.float64)

        # Batch 3D FFT autocorrelation across all timesteps simultaneously
        autocorr_data = compute_fast_autocorr_3d(data_3d, periodic)

        if verbose and progress_bar:
            pbar.update(len(time))
            pbar.close()

        autocorr = xr.DataArray(
            data = autocorr_data,
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = f"Autocorr_{image.name}" if image.name else "Autocorr",
            attrs = {"long_name": f"Autocorrelation from {image.name} map" if image.name else "Autocorrelation", 
                     "units": ""}
        )

        if verbose:
            end_time = timeit.time()
            print("Normalized autocorrelation... Done" + f"\t({end_time - start_time:.2f}s)")

        return autocorr
    except Exception:
        print(f"normalized_autocorrelation_alltimes failed\n{traceback.format_exc()}")
        return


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
                 origin = 'lower'):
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
        convolution_value = np.mean(autocorrelation * gaussian_filter)
        
        if plot_gaussian:
            fig, ax = plt.subplots(figsize=(18,12), dpi=100)
            sc = ax.pcolor(autocorrelation, cmap=cmap)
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
        autocorrelation: np.ndarray, 
        theta_range_rad: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray, 
        origin = 'lower', 
        direction = 'trigonometric',
        gaussian_length = [-1, 1],
    ):
    """
    Computes the convolution between a 2D autocorrelated image e.g. the variable data
    (ex: Temperature autocorrelation) and a gaussian through multiple lines defined
    by multiple angles. Accelerated with Numba.
    
    Parameters
    ----------
    autocorrelation : np.ndarray
        Autocorrelation image (2D) for example Autocorrelation on Temperature map at a certain time and altitude
    
    theta_range_rad : np.ndarray
        array of theta values for the gaussian filter. If None take the class default.
    
    mu : np.ndarray
        1D vector of size 2 with x mean and y mean. If None take the class default.
    
    sigma : np.ndarray
        2*2 covariance matrix (between x and y). If None take the class default.
    
    origin : str
        see "convolution_with_gaussian" function for more details
    
    direction : str
        see "convolution_with_gaussian" function for more details

    gaussian_length : list or tuple of 2 floats, default [-1, 1]
        Relative extent of the 2D Gaussian wrt the domain: [-1, 1] spans the full
        domain; [-0.5, 0.5] spans half the domain length (1/4 of the domain area).
    
    Returns
    -------
    gaussians : np.ndarray, shape (angles, x, y)
        Gaussian filter evaluated for each angle in theta_range_rad.

    convolution values : np.ndarray, shape (len(theta_range_rad))
    """
    util.check_type(autocorrelation, (xr.DataArray, np.ndarray), "autocorrelation")
    util.check_type(theta_range_rad, (xr.DataArray, np.ndarray, list, tuple), "theta_range_rad")
    try:
        # Precompute the stack of rotated Gaussians
        length = autocorrelation.shape[1]
        width = autocorrelation.shape[0]
        # [-1, 1] maps to [-3, 3] (full domain); [-0.5, 0.5] maps to [-6, 6] (half length, 1/4 domain area)
        x = np.linspace(3.0 / gaussian_length[0], 3.0 / gaussian_length[1], length)
        y = np.linspace(3.0 / gaussian_length[0], 3.0 / gaussian_length[1], width)
        xx, yy = np.meshgrid(x, y)
        positions = np.empty(xx.shape + (2,))
        positions[:, :, 0] = xx
        positions[:, :, 1] = yy

        n_angles = len(theta_range_rad)
        gaussians = np.empty((n_angles, width, length), dtype=np.float64)
        for i, theta in enumerate(theta_range_rad):
            rot_sig = rotate_sigma(sigma=sigma, theta=theta, direction=direction, origin=origin)
            gaussians[i] = multivariate_gaussian(pos=positions, mu=mu, sigma=rot_sig)

        autocorr_np = np.ascontiguousarray(autocorrelation, dtype=np.float64)
        convolution_values = numba_multi_angle_conv_nb(autocorr_np, gaussians)

        # =====================================================================
        # ANCIENT CODE (Kept for reference)
        # =====================================================================
        # gaussians = []
        # convolution_values = []
        # for theta in theta_range_rad:
        #     conv_value, gaussian_filter = convolution_with_gaussian(
        #         autocorrelation=autocorrelation, 
        #         theta=theta, mu=mu, sigma=sigma, 
        #         origin=origin, direction=direction
        #         )
        #     gaussians.append(gaussian_filter)
        #     convolution_values.append(conv_value)
        # gaussians = np.stack(gaussians, axis=0)
        # return gaussians, np.array(convolution_values)
        # =====================================================================

        return gaussians, convolution_values
    except Exception:
        print("multi_angle_convolution failed")
        traceback.print_exc()
        return None, None


def multi_angle_convolution_alltimes(
        dim_x: str,
        dim_y: str,
        dim_time: str,
        autocorrelation: xr.DataArray,
        theta_range_rad: np.ndarray,
        mu: np.ndarray, 
        sigma: np.ndarray, 
        origin = 'lower', 
        direction = 'trigonometric',
        gaussian_length = [-1, 1],
        verbose = True,
        progress_bar = True
    ):
    """
    For all time steps.
    Computes the convolution between a 2D autocorrelated image e.g. the variable data
    (ex: Temperature autocorrelation) and a gaussian through multiple lines defined
    by multiple angles. Accelerated with parallel Numba kernel across all timesteps.
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.

    dim_y : str
        Name of the y dimension.

    dim_time : str
        Name of the time dimension.

    autocorrelation : xr.DataArray (3D)
        Autocorrelation images.
    
    theta_range_rad : np.ndarray (1D)
        array of theta values [rad] for the gaussian filter. If None take the class default.
    
    mu : np.array, shape (2)
        1D vector of size 2 with x mean and y mean. If None take the class default.
    
    sigma : np.array, shape (2,2)
        2*2 covariance matrix (between x and y). If None take the class default.
    
    origin : str
        see "convolution_with_gaussian" function for more details
    
    direction : str
        see "convolution_with_gaussian" function for more details

    gaussian_length : list or tuple of 2 floats, default [-1, 1]
        Relative extent of the 2D Gaussian wrt the domain: [-1, 1] spans the full
        domain; [-0.5, 0.5] spans half the domain length (1/4 of the domain area).
    
    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar. 
    
    Returns
    -------
    gaussians : xr.DataArray, shape (x, y, angle)
        Gaussian filter evaluated for each angle in theta_range_rad.

    convolution values : xr.DataArray, shape(time, angle)
    """
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_time, "dim_time"))
    util.check_dataarray(autocorrelation, "autocorrelation", required_dims=[dim_time])
    util.check_type(theta_range_rad, (xr.DataArray, np.ndarray, list, tuple), "theta_range_rad")
    try:
        x = autocorrelation[dim_x]
        y = autocorrelation[dim_y]
        time = autocorrelation[dim_time]

        if verbose:
            start_time = timeit.time()
            print("Multi angle convolution...", end="\r")

        # Precompute the stack of rotated Gaussians once (shape: n_angles, len(y), len(x))
        length = len(x)
        width = len(y)
        # [-1, 1] maps to [-3, 3] (full domain); [-0.5, 0.5] maps to [-6, 6] (half length, 1/4 domain area)
        xx = np.linspace(3.0 / gaussian_length[0], 3.0 / gaussian_length[1], length)
        yy = np.linspace(3.0 / gaussian_length[0], 3.0 / gaussian_length[1], width)
        xx_mesh, yy_mesh = np.meshgrid(xx, yy)
        positions = np.empty(xx_mesh.shape + (2,))
        positions[:, :, 0] = xx_mesh
        positions[:, :, 1] = yy_mesh

        n_angles = len(theta_range_rad)
        gaussians_np = np.empty((n_angles, width, length), dtype=np.float64)
        for i, theta in enumerate(theta_range_rad):
            rot_sig = rotate_sigma(sigma=sigma, theta=theta, direction=direction, origin=origin)
            gaussians_np[i] = multivariate_gaussian(pos=positions, mu=mu, sigma=rot_sig)

        # Transpose autocorrelation to (time, y, x) for safe indexing
        autocorr_3d = autocorrelation.transpose(dim_time, dim_y, dim_x).values.astype(np.float64)

        # Fast parallel Numba execution across all timesteps
        conv_vals = numba_multi_angle_conv_alltimes_nb(autocorr_3d, gaussians_np)

        convolution = xr.DataArray(
            data = conv_vals,
            dims = (dim_time, "angle"),
            coords = {dim_time: time, "angle": theta_range_rad},
            name = f"Convolution_{autocorrelation.name if autocorrelation.name else 'field'}",
            attrs = {"long_name": 
                     (f"Convolution between {autocorrelation.name if autocorrelation.name else 'field'} "
                      +f"and gaussian along angles ({theta_range_rad.min():.2f}; "
                      +f"{theta_range_rad.max():.2f})"), 
                     "units":""}
        )

        gaussians = xr.DataArray(
            data = gaussians_np,
            dims = ("angle", dim_y, dim_x),
            coords = {"angle": theta_range_rad, dim_y: y, dim_x: x},
            name = "Gaussians",
            attrs = {"long_name": f"Gaussians along angles.", 
                     "units":""}
        )

        # =====================================================================
        # ANCIENT CODE (Kept for reference)
        # =====================================================================
        # convolution = xr.DataArray(
        #     data = np.zeros((len(time), len(theta_range_rad)), dtype=float),
        #     dims = (dim_time, "angle"),
        #     coords = {dim_time: time, "angle": theta_range_rad},
        #     name = f"Convolution_{autocorrelation.name}",
        #     attrs = {"long_name": 
        #              (f"Convolution between {autocorrelation.name} "
        #               +f"and gaussian along angles ({theta_range_rad.min()};)"
        #               +f" {theta_range_rad.max()})"), 
        #              "units":""}
        #     )
        # for t in range(len(time)):
        #     (gaussians_t, 
        #      convolution[{dim_time: t}]) = multi_angle_convolution(
        #             autocorrelation=autocorrelation.isel({dim_time: t}),
        #             theta_range_rad=theta_range_rad, mu=mu, sigma=sigma,
        #             origin=origin, direction=direction
        #             )
        #     if t == 0:
        #         gaussians = xr.DataArray(
        #             data = gaussians_t,
        #             dims = ("angle", dim_x, dim_y),
        #             coords = {"angle": theta_range_rad, dim_x: x, dim_y: y},
        #             name = "Gaussians",
        #             attrs = {"long_name": f"Gaussians along angles.", 
        #                     "units":""}
        #             )
        # =====================================================================

        if verbose:
            end_time = timeit.time()
            print("Multi angle convolution... Done"+
                  f"\t({end_time - start_time:.2f}s)")

        return gaussians, convolution
    except Exception:
        print("multi_angle_convolution_alltimes failed")
        traceback.print_exc()
        return None, None


def gaussian_1d(x, amplitude, mean, std):
    """1D Gaussian function"""
    return amplitude * np.exp(-((x - mean) ** 2) / (2 * std ** 2))


def lorentzian_1d(x, amplitude, mean, gamma):
    """Lorentzian: wider tails than Gaussian"""
    return amplitude * gamma**2 / ((x - mean)**2 + gamma**2)


def voigt_1d(x, amplitude, mean, sigma, gamma):
    """Voigt: convolution of Gaussian and Lorentzian"""
    z = ((x - mean) + 1j * gamma) / (sigma * np.sqrt(2))
    return amplitude * np.real(wofz(z)) / (sigma * np.sqrt(2 * np.pi))


_FIT_FUNCS = {
    "gauss": (gaussian_1d, 3),      # (amp, mean, std)
    "lorentz": (lorentzian_1d, 3),  # (amp, mean, std)
    "voigt": (voigt_1d, 4),         # (amp, mean, std, gamma)
}

def alignment(
        image: xr.DataArray,
        dim_x: str,
        dim_y: str,
        periodic: bool,
        theta_range_rad: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
        origin = 'lower',
        direction = 'trigonometric',
        gaussian_length = [-1, 1],
        verbose: bool = True,
    ):
    """
    Alignment of a 2D field: computes its normalized autocorrelation, then the
    scalar product of the autocorrelation with an elongated 2D Gaussian rotated
    over a range of angles (see multi_angle_convolution). The angle of the maximum
    of the convolution is the dominant orientation of the structures in the field.

    Parameters
    ----------
    image : xr.DataArray, shape (y, x)
        2D field. Any preprocessing (clipping, transformation...) must be done beforehand.

    dim_x : str
        Name of the x dimension.

    dim_y : str
        Name of the y dimension.

    periodic : bool
        If True the domain is periodic: circular autocorrelation.
        If False the image is zero-padded (regular autocorrelation).

    theta_range_rad : np.ndarray
        Angles [rad] of the Gaussian filter, between 0 and pi.

    mu : np.ndarray
        1D vector of size 2 with x mean and y mean of the Gaussian.

    sigma : np.ndarray
        2*2 covariance matrix (between x and y) of the Gaussian.

    origin : str
        see "convolution_with_gaussian" function for more details

    direction : str
        see "convolution_with_gaussian" function for more details

    gaussian_length : list or tuple of 2 floats, default [-1, 1]
        Relative extent of the 2D Gaussian wrt the domain: [-1, 1] spans the full
        domain; [-0.5, 0.5] spans half the domain length (1/4 of the domain area).

    verbose : bool, default True
        If True print details.

    Returns
    -------
    autocorrelation : xr.DataArray, shape (y, x)
        Normalized autocorrelation field, same dims and coords as input.

    gaussians : xr.DataArray, shape (angle, y, x)
        Gaussian filter for every angle in theta_range_rad.

    gaussian_max : xr.DataArray, shape (y, x)
        Gaussian filter at the angle of the convolution maximum.

    convolution : xr.DataArray, shape (angle)
        Scalar product between the autocorrelation and the Gaussian, for every angle.

    convolution_max_angle : xr.DataArray (scalar)
        Angle [rad] of the convolution maximum.

    convolution_max : xr.DataArray (scalar)
        Value of the convolution maximum.

    convolution_min : xr.DataArray (scalar)
        Value of the convolution minimum.

    gaussian_max_mean : xr.DataArray (scalar)
        Spatial mean of the Gaussian filter at the angle of the convolution maximum.

    alignment_score : xr.DataArray (scalar)
        Normalized alignment score C_max / mean(gaussian_max).
    """
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"))
    util.check_dataarray(image, "image", required_dims=[dim_x, dim_y])
    util.check_type(periodic, (bool, np.bool_), "periodic")
    util.check_type(theta_range_rad, (xr.DataArray, np.ndarray, list, tuple), "theta_range_rad")
    try:
        if image.ndim != 2:
            raise ValueError("image must be a 2D xr.DataArray (y, x)")
        if verbose:
            start_time = timeit.time()
            print("Alignment...", end="\r")

        x = image[dim_x]
        y = image[dim_y]
        theta = np.asarray(theta_range_rad, dtype=float)
        name = image.name if image.name else "field"

        # 1) Normalized autocorrelation, array ordered (y, x)
        img_np = image.transpose(dim_y, dim_x).values.astype(np.float64)
        autocorr_np = compute_fast_autocorr_2d(img_np, periodic)

        # 2) Convolution with the Gaussian rotated over all angles
        gaussians_np, convolution_np = multi_angle_convolution(
            autocorrelation = autocorr_np,
            theta_range_rad = theta,
            mu              = mu,
            sigma           = sigma,
            origin          = origin,
            direction       = direction,
            gaussian_length = gaussian_length,
        )
        if gaussians_np is None:
            raise RuntimeError("multi_angle_convolution failed")

        autocorrelation = xr.DataArray(
            data = autocorr_np,
            dims = (dim_y, dim_x),
            coords = {dim_y: y, dim_x: x},
            name = f"Autocorr_{name}",
            attrs = {"long_name": f"Autocorrelation from {name} map", "units": ""},
        )
        gaussians = xr.DataArray(
            data = gaussians_np,
            dims = ("angle", dim_y, dim_x),
            coords = {"angle": theta, dim_y: y, dim_x: x},
            name = "Gaussians",
            attrs = {"long_name": "Gaussians along angles", "units": ""},
        )
        convolution = xr.DataArray(
            data = convolution_np,
            dims = ("angle",),
            coords = {"angle": theta},
            name = f"Convolution_{name}",
            attrs = {"long_name": f"Convolution between Autocorr_{name} and gaussian along angles",
                     "units": ""},
        )

        # 3) Maximum of the convolution and alignment score
        imax = convolution.argmax(dim="angle")

        gaussian_max = gaussians.isel(angle=imax, drop=True).rename(f"Gaussian_max_{name}")
        gaussian_max.attrs = {"long_name": "Gaussian at the convolution maximum angle", "units": ""}

        convolution_max_angle = convolution["angle"].isel(angle=imax, drop=True).rename(f"Convolution_max_angle_{name}")
        convolution_max_angle.attrs = {"long_name": "Angle of the convolution maximum", "units": "rad"}

        convolution_max = convolution.max(dim="angle").rename(f"Convolution_max_{name}")
        convolution_max.attrs = {"long_name": "Value of the convolution maximum", "units": ""}

        convolution_min = convolution.min(dim="angle").rename(f"Convolution_min_{name}")
        convolution_min.attrs = {"long_name": "Value of the convolution minimum", "units": ""}

        gaussian_max_mean = gaussian_max.mean(dim=(dim_y, dim_x)).rename(f"Gaussian_max_mean_{name}")
        gaussian_max_mean.attrs = {"long_name": "Spatial mean of the Gaussian at the convolution maximum angle", "units": ""}

        alignment_score = (convolution_max / gaussian_max_mean).rename(f"Alignment_score_{name}")
        alignment_score.attrs = {"long_name": "Normalized alignment score C_max / mean(Gaussian_max)", "units": ""}

        if verbose:
            end_time = timeit.time()
            print("Alignment... Done" + f"\t({end_time - start_time:.2f}s)")

        return (autocorrelation, gaussians, gaussian_max,
                convolution, convolution_max_angle, convolution_max,
                convolution_min, gaussian_max_mean, alignment_score)
    except Exception:
        print(f"alignment failed\n{traceback.format_exc()}")
        return None, None, None, None, None, None, None, None, None


def alignment_alltimes(
        image: xr.DataArray,
        dim_x: str,
        dim_y: str,
        dim_time: str,
        periodic: bool,
        theta_range_rad: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
        origin = 'lower',
        direction = 'trigonometric',
        gaussian_length = [-1, 1],
        verbose: bool = True,
        progress_bar: bool = True,
    ):
    """
    Alignment of a 3D (time, y, x) field across all timesteps: computes its
    normalized 2D autocorrelation at each timestep (vectorized 3D FFT), then the
    scalar product with an elongated 2D Gaussian rotated over all angles in
    theta_range_rad (Numba parallel), and extracts the maximum convolution value
    and angle at each timestep.

    Parameters
    ----------
    image : xr.DataArray, shape (time, y, x)
        3D field with dimensions (dim_time, dim_y, dim_x).

    dim_x : str
        Name of the x dimension.

    dim_y : str
        Name of the y dimension.

    dim_time : str
        Name of the time dimension.

    periodic : bool
        If True the domain is periodic: circular autocorrelation.
        If False the images are zero-padded (regular autocorrelation).

    theta_range_rad : np.ndarray
        Angles [rad] of the Gaussian filter, between 0 and pi.

    mu : np.ndarray
        1D vector of size 2 with x mean and y mean of the Gaussian.

    sigma : np.ndarray
        2*2 covariance matrix (between x and y) of the Gaussian.

    origin : str
        see "convolution_with_gaussian" function for more details

    direction : str
        see "convolution_with_gaussian" function for more details

    gaussian_length : list or tuple of 2 floats, default [-1, 1]
        Relative extent of the 2D Gaussian wrt the domain: [-1, 1] spans the full
        domain; [-0.5, 0.5] spans half the domain length (1/4 of the domain area).

    verbose : bool, default True
        If True print details.

    progress_bar : bool, default True
        If True and verbose True print progress_bar.

    Returns
    -------
    autocorrelation : xr.DataArray, shape (time, y, x)
        Normalized autocorrelation field for each timestep.

    gaussians : xr.DataArray, shape (angle, y, x)
        Gaussian filter for every angle in theta_range_rad.

    gaussian_max : xr.DataArray, shape (time, y, x)
        Gaussian filter at the angle of the convolution maximum for each timestep.

    convolution : xr.DataArray, shape (time, angle)
        Scalar product between the autocorrelation and the Gaussian, for every angle and timestep.

    convolution_max_angle : xr.DataArray, shape (time)
        Angle [rad] of the convolution maximum for each timestep.

    convolution_max : xr.DataArray, shape (time)
        Value of the convolution maximum for each timestep.

    convolution_min : xr.DataArray, shape (time)
        Value of the convolution minimum for each timestep.

    gaussian_max_mean : xr.DataArray, shape (time)
        Spatial mean of the Gaussian filter at the angle of the convolution maximum for each timestep.

    alignment_score : xr.DataArray, shape (time)
        Normalized alignment score C_max / mean(gaussian_max) for each timestep.
    """
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_time, "dim_time"))
    util.check_dataarray(image, "image", required_dims=[dim_x, dim_y, dim_time])
    util.check_type(periodic, (bool, np.bool_), "periodic")
    util.check_type(theta_range_rad, (xr.DataArray, np.ndarray, list, tuple), "theta_range_rad")
    try:
        if verbose:
            start_time = timeit.time()
            print("Alignment alltimes...", end="\r")

        x = image[dim_x]
        y = image[dim_y]
        time = image[dim_time]
        theta = np.asarray(theta_range_rad, dtype=float)
        name = image.name if image.name else ""

        # 1) Normalized autocorrelation across all timesteps
        autocorrelation = normalized_autocorrelation_alltimes(
            image        = image,
            dim_x        = dim_x,
            dim_y        = dim_y,
            dim_time     = dim_time,
            periodic     = periodic,
            verbose      = False,
            progress_bar = False,
        )
        if autocorrelation is None:
            raise RuntimeError("normalized_autocorrelation_alltimes failed")

        # 2) Multi-angle Gaussian convolution across all timesteps
        gaussians, convolution = multi_angle_convolution_alltimes(
            dim_x           = dim_x,
            dim_y           = dim_y,
            dim_time        = dim_time,
            autocorrelation = autocorrelation,
            theta_range_rad = theta,
            mu              = mu,
            sigma           = sigma,
            origin          = origin,
            direction       = direction,
            gaussian_length = gaussian_length,
            verbose         = False,
            progress_bar    = False,
        )
        if gaussians is None or convolution is None:
            raise RuntimeError("multi_angle_convolution_alltimes failed")

        # 3) Maximum of the convolution and alignment score per timestep
        imax = convolution.argmax(dim="angle")

        gaussian_max = gaussians.isel(angle=imax, drop=True).rename(f"Gaussian_max_{name}")
        gaussian_max.attrs = {"long_name": "Gaussian at the convolution maximum angle", "units": ""}

        convolution_max_angle = convolution["angle"].isel(angle=imax, drop=True).rename(f"Convolution_max_angle_{name}")
        convolution_max_angle.attrs = {"long_name": "Angle of the convolution maximum", "units": "rad"}

        convolution_max = convolution.max(dim="angle").rename(f"Convolution_max_{name}")
        convolution_max.attrs = {"long_name": "Value of the convolution maximum", "units": ""}

        convolution_min = convolution.min(dim="angle").rename(f"Convolution_min_{name}")
        convolution_min.attrs = {"long_name": "Value of the convolution minimum", "units": ""}

        gaussian_max_mean = gaussian_max.mean(dim=(dim_y, dim_x)).rename(f"Gaussian_max_mean_{name}")
        gaussian_max_mean.attrs = {"long_name": "Spatial mean of the Gaussian at the convolution maximum angle", "units": ""}

        alignment_score = (convolution_max / gaussian_max_mean).rename(f"Alignment_score_{name}")
        alignment_score.attrs = {"long_name": "Normalized alignment score C_max / mean(Gaussian_max)", "units": ""}

        if verbose:
            end_time = timeit.time()
            print("Alignment alltimes... Done" + f"\t({end_time - start_time:.2f}s)")

        return (autocorrelation, gaussians, gaussian_max,
                convolution, convolution_max_angle, convolution_max,
                convolution_min, gaussian_max_mean, alignment_score)
    except Exception:
        print(f"alignment_alltimes failed\n{traceback.format_exc()}")
        return None, None, None, None, None, None, None, None, None


def OLD_anisotropy(
        multi_angle_convolution: np.ndarray,
        theta_range_rad: np.ndarray,
        fit_function: str = "gauss",
        verbose: bool = True,
        plot: bool = False,
    ):
    """
    Computes the alignment score in image of regions based on 
    convolutions between a 2D autocorrelated image and a gaussian 
    through multiple lines defined by multiple angles.

    Handles the periodic 0°/180° boundary: since a line orientation at 0°
    is identical to one at 180°, a peak (in either the single- or double-peak
    case) may straddle that wraparound. Before fitting, the data is rolled
    so the relevant peak(s) sit away from the array edges, then all fitted
    positions are rolled back (mod n) into the original angle indexing.

    Parameters
    ----------
    multi_angle_convolution : np.ndarray, shape (len(theta_range_rad),)
        Convolutions between a 2D autocorrelated image and a gaussian
        through multiple lines defined by multiple angles.

    theta_range_rad : np.ndarray (1D)
        Angles in radians, between 0 and pi.

    fit_function : str, default "gauss"
        Which function to fit: "gauss", "lorentz", or "voigt".

    verbose : bool, default True
        If True prints details.

    plot : bool, default False
        If True shows fitting plot.

    Returns
    -------
    fit : np.ndarray, shape = shape(theta_range_rad)
        Fitted function values (single or sum-of-two, depending on regime),
        in the original (unrolled) angle indexing.

    fit_R : float
        R-squared value (0-1) of the fit actually used (single or double).

    fit_amplitude : float
        Amplitude of the dominant fitted peak.

    fit_std_deg : float
        Width parameter of the dominant fitted peak [degrees].

    fit_mean_deg : float
        Mean angle of the dominant fitted peak [degrees].

    convomax : float
        Peak convolution value (raw data).

    convomax_angle : float
        Angle of maximum convolution [degrees] (raw data).
    """

    # --- Safe defaults ---
    fit = np.zeros_like(multi_angle_convolution, dtype=float)
    fit_R = 0.0
    fit_amplitude = 0.0
    fit_std_deg = 0.0
    fit_mean_deg = 0.0
    convomax = 0.0
    convomax_angle = 0.0

    empty_return = (fit, fit_R, fit_amplitude,
                    fit_std_deg, fit_mean_deg,
                    convomax, convomax_angle)

    if multi_angle_convolution is None or len(multi_angle_convolution) == 0:
        print("Error: multi_angle_convolution is empty or None")
        return empty_return

    if theta_range_rad is None or len(theta_range_rad) == 0:
        print("Error: theta_range_rad is empty or None")
        return empty_return

    if fit_function not in _FIT_FUNCS:
        print(f"Error: unknown fit_function '{fit_function}'")
        return empty_return

    try:
        if verbose:
            start_time = timeit.time()
            print("Anisotropy...", end="\r")

        theta_range_deg = theta_range_rad * 180 / np.pi
        angle_step = (
            (theta_range_deg[1] - theta_range_deg[0])
            if len(theta_range_deg) > 1 else 1.0
        )

        convomax = multi_angle_convolution.max()
        convomax_idx = np.argmax(multi_angle_convolution)
        convomax_angle = theta_range_deg[convomax_idx]

        n = len(multi_angle_convolution)
        x_data = np.arange(n)

        func, _ = _FIT_FUNCS[fit_function]

        try:
            # Roll the data so the (possibly wrap-straddling) peak sits at
            # the center of the array, making it fittable with a standard
            # non-periodic function.
            shift = n // 2 - convomax_idx
            rolled_data = np.roll(multi_angle_convolution, shift)
            rolled_peak_idx = (convomax_idx + shift) % n  # ~ n // 2
            
            amp_upper = max(float(convomax), 1e-12)
            amp_init = float(np.clip(convomax, 0.0, amp_upper))
            if fit_function == "voigt":
                p0 = [amp_init, rolled_peak_idx, n / 8.0, n / 16.0]
                bounds = ([0.0, 0.0, 1e-6, 1e-6], [amp_upper, float(n), n / 4.0, n / 4.0])
            else:
                p0 = [amp_init, rolled_peak_idx, n / 8.0]
                bounds = ([0.0, 0.0, 1e-6], [amp_upper, float(n), n / 4.0])
            
            popt, _ = curve_fit(
                f=func, xdata=x_data, ydata=rolled_data,
                p0=p0, bounds=bounds, maxfev=10000
            )
            fit_amplitude = float(np.clip(popt[0], 0.0, convomax))
            fit_mean_rolled = popt[1]
            fit_std = popt[2]

            # Evaluate the fit seam-free: for each point in the original
            # (unrolled) index space, use its shortest periodic distance
            # to the fitted mean, instead of rolling the output array
            # (which would splice two unrelated tail values together at
            # the array boundary).
            fit_mean_unrolled = (fit_mean_rolled - shift) % n
            x_rel = ((x_data - fit_mean_unrolled + n / 2) % n) - n / 2
            popt_centered = list(popt)
            popt_centered[1] = 0.0  # x_rel is already centered on the peak
            fit = func(x_rel, *popt_centered)

            fit_mean = fit_mean_unrolled

            ss_res = np.sum((multi_angle_convolution - fit) ** 2)
            ss_tot = np.sum((multi_angle_convolution - np.mean(multi_angle_convolution)) ** 2)
            fit_R = np.clip(1 - (ss_res / ss_tot), 0, 1) if ss_tot > 0 else 0.0

            fit_mean_deg = theta_range_deg[0] + fit_mean * angle_step
            fit_std_deg = fit_std * angle_step

        except (RuntimeError, ValueError) as e:
            if verbose:
                print(f"Anisotropy... Fit failed ({e})")

        if plot:
            fig, ax = plt.subplots(1, 1, figsize=(16, 14))
            ax.plot(theta_range_deg, multi_angle_convolution, label="convolution", linewidth=2)
            ax.plot(theta_range_deg, fit, label=f"fit ({fit_function})",
                    linestyle="--", linewidth=2)
            ax.set_xlabel("angle [deg]", fontsize=20)
            ax.set_ylabel("convolution product", fontsize=20)
            title = (
                f"\nConvolution with 2D gaussian = f(angle)\n"
                f"{fit_function.capitalize()} fit ("
                f"R² = {fit_R:.4f}, Amplitude = {fit_amplitude:.4e})\n"
            )
            ax.set_title(title, fontsize=18)
            ax.axvline(fit_mean_deg, label=f"μ ({fit_mean_deg:.2f}°)", color="red", linewidth=1, linestyle="--")
            ax.axvspan(fit_mean_deg - fit_std_deg, fit_mean_deg + fit_std_deg,
                       alpha=0.2, color='grey', label=f'±σ ({fit_std_deg:.2f}°)')
            ax.legend(fontsize=16)
            ax.set_xlim(theta_range_deg[0], theta_range_deg[-1])
            ax.set_ylim(0, float(convomax)*1.5)
            plt.show()

        if verbose:
            end_time = timeit.time()
            print("Anisotropy... Done" + f"\t({end_time - start_time:.2f}s)")

        return (fit, fit_R, fit_amplitude,
                fit_std_deg, fit_mean_deg,
                convomax, convomax_angle)

    except Exception:
        print(f"anisotropy failed\n{traceback.format_exc()}")
        return empty_return


def OLD_anisotropy_alltimes(
        dim_time: str,
        multi_angle_convolution: xr.DataArray,
        theta_range_rad: np.ndarray,
        fit_function: str = "gauss",
        verbose: bool = True,
        progress_bar: bool = True
    ):
    """
    Computes the alignment in image of regions based on convolutions 
    between a 2D autocorrelated image and a gaussian through 
    multiple lines defined by multiple angles.
    
    Parameters
    ----------
    dim_time : str
        Name of time dimension.

    multi_angle_convolution : xr.DataArray, shape (time, len(theta_range_rad))
        Convolutions between a 2D autocorrelated image and a gaussian 
        through multiple lines defined by multiple angles.
    
    theta_range_rad : np.ndarray (1D)
        Angles in radians, between 0 and pi.

    fit_function : str, default "gauss"
        Which function to fit: "gauss", "lorentz", or "voigt"

    verbose : bool, default True
        If True prints details

    progress_bar : bool, default True
        If True prints progress bar
    
    Returns
    -------
    fit : xr.DataArray, shape = (time, theta_range_rad)
        Fitted function values.

    fit_R : xr.DataArray, shape (time)
        R-squared value indicating goodness of fit of the convolution
        distribution to a fitted function.
            - 1 means maximal fit quality
            - 0 means poor fit

    fit_amplitude : xr.DataArray, shape (time)
        Amplitude of the fitted function.
    
    fit_std_deg : xr.DataArray, shape (time)
        Width parameter of the fitted function [deg].

    fit_mean_deg : xr.DataArray, shape (time)
        Mean angle of the fitted function [deg].

    convomax : xr.DataArray, shape (time)
        Peak convolution value.

    convomax_angle : xr.DataArray, shape (time)
        Angle of the maximum convolution value [deg].
    """
    util.check_dim_names((dim_time, "dim_time"))
    util.check_dataarray(multi_angle_convolution, "multi_angle_convolution", required_dims=[dim_time])
    util.check_type(theta_range_rad, (xr.DataArray, np.ndarray, list, tuple), "theta_range_rad")
    util.check_option(fit_function, ("gauss", "lorentz", "voigt"), "fit_function")
    try:
        time = multi_angle_convolution[dim_time]
        theta_range_degree = theta_range_rad * 180 / np.pi
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, desc="Anisotropy")
            else:
                start_time = timeit.time()
                print("Anisotropy...", end="\r")

        fit = xr.DataArray(
            data=np.zeros((len(time), len(theta_range_degree)), dtype=float),
            dims=("time", "deg"),
            coords={"time": time, "deg": theta_range_degree},
            name="fit",
            attrs={"long_name": "Fitted function",
                   "units": ""}
        )
        fit_R = xr.DataArray(
            data=np.zeros((len(time)), dtype=float),
            dims=("time",),
            coords={"time": time},
            name="fit_R",
            attrs={"long_name": "R-squared goodness of fit",
                   "units": ""}
        )
        fit_amplitude = xr.DataArray(
            data=np.zeros((len(time)), dtype=float),
            dims=("time",),
            coords={"time": time},
            name="fit_amplitude",
            attrs={"long_name": "Fitted function amplitude",
                   "units": ""}
        )
        fit_std_deg = xr.DataArray(
            data=np.zeros((len(time)), dtype=float),
            dims=("time",),
            coords={"time": time},
            name="fit_std_deg",
            attrs={"long_name": "Fitted function width parameter",
                   "units": "deg"}
        )
        fit_mean_deg = xr.DataArray(
            data=np.zeros((len(time)), dtype=float),
            dims=("time",),
            coords={"time": time},
            name="fit_mean_deg",
            attrs={"long_name": "Fitted function mean angle",
                   "units": "deg"}
        )
        convomax = xr.DataArray(
            data=np.zeros((len(time)), dtype=float),
            dims=("time",),
            coords={"time": time},
            name="convomax",
            attrs={"long_name": "Maximum convolution value",
                   "units": ""}
        )
        convomax_angle = xr.DataArray(
            data=np.zeros((len(time)), dtype=float),
            dims=("time",),
            coords={"time": time},
            name="convomax_angle",
            attrs={"long_name": "Angle of maximum convolution",
                   "units": "deg"}
        )
        
        for t in range(len(time)):
            (fit[{dim_time: t}],
             fit_R[{dim_time: t}],
             fit_amplitude[{dim_time: t}],
             fit_std_deg[{dim_time: t}],
             fit_mean_deg[{dim_time: t}],
             convomax[{dim_time: t}],
             convomax_angle[{dim_time: t}]) = OLD_anisotropy(
                 multi_angle_convolution = multi_angle_convolution.isel({dim_time: t}).values,
                 theta_range_rad = theta_range_rad,
                 fit_function = fit_function,
                 verbose=False
             )
            
            if verbose and progress_bar:
                pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print("Anisotropy... Done" + f"\t({end_time - start_time:.2f}s)")

        return (fit, fit_R, fit_amplitude,
                fit_std_deg, fit_mean_deg,
                convomax, convomax_angle)
    except Exception:
        print("anisotropy_alltimes failed")
        traceback.print_exc()
        return None, None, None, None, None, None, None
