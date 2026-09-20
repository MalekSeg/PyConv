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
from skimage import measure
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


def compute_fast_autocorr_2d(image: np.ndarray) -> np.ndarray:
    """
    Computes 2D normalized autocorrelation via Fast Fourier Transform (Wiener-Khinchin theorem).
    """
    util.check_ndarray(image, "image", min_ndim=2, max_ndim=2)
    ny, nx = image.shape
    pad_shape = (2 * ny - 1, 2 * nx - 1)
    mean_val = np.nanmean(image)
    if np.isnan(mean_val):
        raise ValueError("image is entirely NaN")
    if np.isnan(image).any():
        image = np.nan_to_num(image, nan=0.0)
    c_img = image - mean_val
    f = sfft.rfft2(c_img, s=pad_shape)
    full_corr = sfft.fftshift(sfft.irfft2(f * np.conj(f), s=pad_shape))
    sy = (ny - 1) // 2 if ny % 2 != 0 else ny // 2
    sx = (nx - 1) // 2 if nx % 2 != 0 else nx // 2
    autocorr = full_corr[sy:sy + ny, sx:sx + nx]
    max_val = np.max(autocorr)
    if max_val <= 0:
        raise ValueError("max value of autocorrelation is equal to 0")
    return autocorr / max_val


def compute_fast_autocorr_3d(image_3d: np.ndarray) -> np.ndarray:
    """
    Computes batched 3D normalized autocorrelation across all timesteps via vectorized FFT.
    """
    util.check_ndarray(image_3d, "image_3d", min_ndim=3, max_ndim=3)
    nt, ny, nx = image_3d.shape
    pad_shape = (2 * ny - 1, 2 * nx - 1)
    means = np.nanmean(image_3d, axis=(-2, -1), keepdims=True)
    if np.isnan(image_3d).any():
        image_3d = np.nan_to_num(image_3d, nan=0.0)
    c_data = image_3d - means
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
        verbose: bool = True
):
    """
    Compute normalized autocorrelation from 2D np.array.
    Accelerated via Fast Fourier Transform (Wiener-Khinchin theorem).
    
    Parameters
    ----------
    image : 2D np.array
        Data (2D) on which to perform autocorrelation.
    
    verbose : bool, default True,
        If True print details.

    Returns
    -------
    normalized autocorrelation : 2D np.array
        
    Credits : A. Hennequin, S. Abramian
    """
    util.check_type(image, (xr.DataArray, np.ndarray), "image")
    try:
        if verbose:
            start_time = timeit.time()
            print("Normalized autocorrelation...", end="\r")

        if len(image.shape) != 2:
            raise ValueError("image must be a 2D np.array")

        # Fast 2D FFT-based Autocorrelation
        img_np = image.values if hasattr(image, "values") else np.asarray(image)
        autocorrelation = compute_fast_autocorr_2d(img_np)
        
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
        autocorr_data = compute_fast_autocorr_3d(data_3d)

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


def OLD_aggregation(autocorrelation: xr.DataArray, threshold: float):
    """
    Compute an index of aggregation from an autocorrelation image 
    computed by 'Autocorrelation' class based on a 'variable' map.
    The index consists of how much of the Autocorrelation image is above a certain
    threshold, it is included between 0 (no org) and 1 (max org).
    
    Parameters
    ----------
    autocorrelation : xr.DataArray, shape (y,x)
        Autocorrelation array (2D)
        
    threshold : float
        Mask threshold on autocorrelation image
    
    Returns
    -------
    aggreg : float
        Image % above autocorrelation threshold

    mask : xr.DataArray
        Autocorrelation mask.
    """
    try :
        # Step 1 : Boolean mask where condition is met
        mask = autocorrelation >= threshold
        # Step 2: Compute the proportion (%) of the image above the threshold
        aggreg = mask.sum().item() / autocorrelation.size * 100
        
        return aggreg, mask
    
    except Exception:
        print(f"OLD_aggregation failed\n{traceback.format_exc()}")
        return None, None


def OLD_aggregation_alltimes(dim_x: str,
                         dim_y: str,
                         dim_time: str,
                         autocorrelation: xr.DataArray,
                         threshold = 0.3,
                         verbose = True,
                         progress_bar = True):
    """
    Compute an index of aggregation from an autocorrelation image 
    computed by 'Autocorrelation' class based on a 'variable' map for each timestep.
    
    The indice consists of how much of the Autocorrelation image is above a certain
    threshold, it is included between 0 (no surface) and 1 (full surface).
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    dim_time : str
        Name of the time dimension.

    autocorrelation : xr.DataArray
        Autocorrelation 3D array. Must have (x,y,time) dimensions.
    
    threshold : float
        Mask threshold on autocorrelation image
    
    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar. 
    
    Returns
    -------
    aggreg : xr.DataArray (time)
        Aggregation index based on autocorrelation
    
    
    aggreg_contour : xr.DataArray (time,y,x)
        Aggregation contour on autocorrelation image
    """
    
    try :
        x = autocorrelation[dim_x]
        y = autocorrelation[dim_y]
        time = autocorrelation[dim_time]

        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, desc=f"Aggregation")
            else:
                start_time = timeit.time()
                print("Aggregation...", end="\r")
        
        def wrapper(autocorr_2d):
            return OLD_aggregation(autocorr_2d, threshold)

        mask = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=float),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "aggreg_contour",
            attrs = {"long_name": f"contour of {autocorrelation.name} image above threshold = {threshold}", 
                     "units":""}
            )
        aggreg = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "aggregation_index",
            attrs = {"long_name": f"% of {autocorrelation.name} image above threshold = {threshold}", 
                     "units":""}
            )
        
        for t in range(len(time)):
            (mask[{dim_time: t}],
             aggreg[{dim_time: t}])= OLD_aggregation(
                 autocorrelation=autocorrelation.isel({dim_time: t}),
                 threshold=threshold
                 )
            if verbose and progress_bar:
                    pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print("Aggregation... Done "+
                    f"\t({end_time - start_time:.2f}s)")
                
        return aggreg, mask
    except Exception:
        print(f"OLD_aggregation_alltimes failed\n{traceback.format_exc()}")
        return None, None


def eccentricity(
        image: np.ndarray,
        # percentile: float,
        threshold: float,
        verbose: bool = True,
    ):
    """
    Compute the eccentricity of a image > "percentile" on image image given.
    
    Parameters
    ----------
    image : xr.DataArray, shape (y,x)
        Autocorrelation array (2D)
    
    threshold : float, between 0 and 1
        Mask percentile on image
    
    verbose : bool, default True,
        If True print details.

    Returns
    -------
    eccentricity : float

    image : np.ndarray
        Autocorrelation image.
    """
    util.check_type(image, (xr.DataArray, np.ndarray), "image")
    util.check_range(threshold, 0.0, 1.0, "threshold")
    try :
        if verbose:
            start_time = timeit.time()
            print("Eccentricity...", end="\r")

        image = (image >= threshold)
        # image = (image >= np.percentile(image, percentile)
        props = measure.regionprops(image.astype(int))
        if len(props) == 0:
            return 0.0, image
        eccentricity = props[0].eccentricity
        
        if verbose:
            end_time = timeit.time()
            print("Eccentricity... Done"+
                    f"\t({end_time - start_time:.2f}s)")
            
        return np.round(eccentricity, 3), image
    except Exception:
        print(f"eccentricity failed\n{traceback.format_exc()}")
        return None, None


def eccentricity_alltimes(dim_x: str,
                           dim_y: str,
                           dim_time: str,
                           image: xr.DataArray,
                           threshold: float,
                        #    percentile: float,
                           verbose = True,
                           progress_bar = True):
    """
    Compute the eccentricity of a image > "percentile" on image image given.
    
    Parameters
    ----------
    dim_x : str
        Name of the x dimension.    
    
    dim_y : str
        Name of the y dimension.

    dim_time : str
        Name of the time dimension.

    image : xr.DataArray, shape (time, y , x)
        Autocorrelation 3D array.
    
    threshold : float
        Mask threshold on image
    
    verbose : bool, default True
        If True print details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar. 
    
    Returns
    -------
    eccentricity : xr.DataArray (time)
    
    eccentricity_contour : xr.DataArray (time,y,x)
        Mask contour on image image.
    """
    util.check_dim_names((dim_x, "dim_x"), (dim_y, "dim_y"), (dim_time, "dim_time"))
    util.check_dataarray(image, "image", required_dims=[dim_x, dim_y, dim_time])
    util.check_range(threshold, 0.0, 1.0, "threshold")
    try :
        x = image[dim_x]
        y = image[dim_y]
        time = image[dim_time]

        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time), position=0, leave=True, desc=f"Eccentricity")
            else:
                start_time = timeit.time()
                print("Eccentricity...", end="\r")

        eccentricity_contour = xr.DataArray(
            data = np.zeros((len(time), len(y), len(x)), dtype=float),
            dims = (dim_time, dim_y, dim_x),
            coords = {dim_time: time, dim_y: y, dim_x: x},
            name = "eccentricity_contour",
            attrs = {"long_name": f"Contour of {image.name} image above threshold {threshold}", 
                     "units":""}
            )
        eccentricity_da = xr.DataArray(
            data = np.zeros((len(time)), dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = "eccentricity",
            attrs = {"long_name": f"Eccentricity of {image.name} image contour above threshold {threshold}", 
                     "units":""}
            )
        
        for t in range(len(time)):
            (eccentricity_da[{dim_time: t}],
             eccentricity_contour[{dim_time: t}]) = eccentricity(
                image = image.isel({dim_time: t}).values,
                threshold = threshold,
                verbose = False,
            )
            if verbose and progress_bar:
                    pbar.update(1)

        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print("Eccentricity... Done "+
                    f"\t({end_time - start_time:.2f}s)")
        
        return eccentricity_da, eccentricity_contour
    except Exception:
        print(f"eccentricity_alltimes failed\n{traceback.format_exc()}")
        return None, None
    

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
    
    plot_gaussian : bool, default to False
        If True plots a 2D plot of the calculated gaussian before convolution
    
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
        x = np.linspace(-3, 3, length)
        y = np.linspace(-3, 3, width)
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
        direction = 'trigonometric'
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
        x = np.linspace(-3, 3, length)
        y = np.linspace(-3, 3, width)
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
        xx = np.linspace(-3, 3, length)
        yy = np.linspace(-3, 3, width)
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


def OLD_count_significant_peaks(multi_angle_convolution, prominence_frac=0.15):
    """
    Detect distinct peaks in the periodic (0-180°) angular convolution.

    prominence_frac : minimum peak prominence as a fraction of convomax,
        to filter out noise-level bumps. Tune this: lower catches weaker
        secondary lobes, higher only flags strong rivals.
    """
    convomax = multi_angle_convolution.max()
    if convomax <= 0:
        return np.array([], dtype=int), np.array([])

    n = len(multi_angle_convolution)
    # theta_range_rad is periodic (0° and 180° represent the same line
    # orientation) -> wrap the signal so a peak straddling the boundary
    # isn't missed or double-counted
    wrapped = np.concatenate([multi_angle_convolution, multi_angle_convolution])
    peak_idx, props = find_peaks(wrapped, prominence=prominence_frac * convomax)

    # keep only peaks whose center falls in the first period
    keep = peak_idx < n
    peak_idx = peak_idx[keep]
    prominences = props["prominences"][keep]

    # sort by prominence, descending, so peak_idx[0] is always the dominant one
    order = np.argsort(prominences)[::-1]
    return peak_idx[order], prominences[order]


def OLD_concentration_score(multi_angle_convolution, prominences, k=2):
    """
    Fraction of total signal 'energy' explained by the top-k peaks.
    High k=1 concentration -> single dominant direction.
    Low k=1 but high k=2 -> bimodal (e.g. sheared/split squall line).
    Low at both -> disaggregated / popcorn (no coherent direction).
    """
    baseline = multi_angle_convolution.min()
    total_energy = np.sum(multi_angle_convolution - baseline)
    if total_energy <= 0 or len(prominences) == 0:
        return 0.0
    top_k = np.sort(prominences)[::-1][:k]
    return float(np.clip(np.sum(top_k) / total_energy, 0.0, 1.0))


def OLD_make_double_fit(func, n_params):
    """Wrap a single-peak fit function into a sum-of-two-peaks function."""
    def double_func(x, *params):
        p1 = params[:n_params]
        p2 = params[n_params:]
        return func(x, *p1) + func(x, *p2)
    return double_func


def OLD_anisotropy(
        multi_angle_convolution: np.ndarray,
        theta_range_rad: np.ndarray,
        fit_function: str = "gauss",
        max_amplitude: float = 0.02,
        prominence_frac: float = 0.15,
        verbose: bool = True,
        plot: bool = False,
    ):
    """
    Computes the alignment in image of regions based on convolutions
    between a 2D autocorrelated image and a gaussian through
    multiple lines defined by multiple angles.

    Adaptive to the number of dominant orientations detected:
    - 0 peaks  -> isotropic / "popcorn" convection, no coherent direction.
    - 1 peak   -> single-direction squall line, fit with one unimodal function.
    - 2 peaks  -> split/sheared squall line, fit with a sum of two functions.
    - 3+ peaks -> disaggregated convection, no dominant orientation(s).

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

    max_amplitude : float, default 0.02
        Reference amplitude to normalize fitted amplitude against.
        Should reflect the typical/maximum convolution scale in your
        dataset (units depend on your normalization upstream).

    prominence_frac : float, default 0.15
        Minimum peak prominence (as a fraction of convomax) to be
        considered a real, distinct orientation rather than noise.

    verbose : bool, default True
        If True prints details.

    plot : bool, default False
        If True shows fitting plot.

    Returns
    -------
    alignment_score : float
        Combined alignment metric (0-1) for the dominant peak.
        0 = isotropic, 1 = sharp anisotropic peak.

    R : float
        R-squared value (0-1) of the fit actually used (single or double).

    alignment_sharpness : float
        Sharpness metric (0-1) of the dominant peak.
        1 = sharp peak, 0 = broad distribution.

    amplitude_norm : float
        Dominant peak's fitted amplitude / max_amplitude, clipped to [0, 1].

    fit : np.ndarray, shape = shape(theta_range_rad)
        Fitted function values (single or sum-of-two, depending on regime),
        in the original (unrolled) angle indexing.

    fit_amplitude : float
        Amplitude of the dominant fitted peak.

    fit_mean_deg : float
        Mean angle of the dominant fitted peak [degrees].

    fit_std_deg : float
        Width parameter of the dominant fitted peak [degrees].

    convomax : float
        Peak convolution value (raw data).

    convomax_angle : float
        Angle of maximum convolution [degrees] (raw data).

    n_peaks : int
        Number of significant peaks detected (0, 1, 2, or capped at 3+).

    regime : str
        One of "isotropic", "single_direction", "split_bimodal",
        "disaggregated", or "fit_failed".

    concentration_1 : float
        Fraction of signal energy in the single dominant peak.

    concentration_2 : float
        Fraction of signal energy in the top 2 peaks combined.

    secondary_mean_deg : float or None
        Mean angle of the second peak [degrees], only set for
        regime == "split_bimodal". None otherwise.

    separation_deg : float or None
        Angular separation between the two dominant peaks [degrees],
        only set for regime == "split_bimodal". None otherwise.
    """

    # --- Safe defaults ---
    alignment_score = 0.0
    R = 0.0
    alignment_sharpness = 0.0
    amplitude_norm = 0.0
    fit = np.zeros_like(multi_angle_convolution, dtype=float)
    fit_amplitude = 0.0
    fit_mean_deg = 0.0
    fit_std_deg = 0.0
    convomax = 0.0
    convomax_angle = 0.0
    n_peaks = 0
    regime = "fit_failed"
    concentration_1 = 0.0
    concentration_2 = 0.0
    secondary_mean_deg = None
    separation_deg = None

    empty_return = (alignment_score, R, alignment_sharpness, amplitude_norm,
                     fit, fit_amplitude, fit_mean_deg, fit_std_deg,
                     convomax, convomax_angle, n_peaks, regime,
                     concentration_1, concentration_2,
                     secondary_mean_deg, separation_deg)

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

        n = len(multi_angle_convolution)
        convomax = multi_angle_convolution.max()
        convomax_idx = np.argmax(multi_angle_convolution)
        convomax_angle = theta_range_deg[convomax_idx]
        x_data = np.arange(n)

        # --- Detect peaks first, before choosing a model ---
        peak_idx, prominences = OLD_count_significant_peaks(
            multi_angle_convolution, prominence_frac=prominence_frac
        )
        n_peaks = len(peak_idx)

        concentration_1 = OLD_concentration_score(multi_angle_convolution, prominences, k=1)
        concentration_2 = OLD_concentration_score(multi_angle_convolution, prominences, k=2)

        func, n_params = _FIT_FUNCS[fit_function]

        try:
            if n_peaks == 0:
                # --- Isotropic / popcorn: no coherent direction, skip fitting ---
                regime = "isotropic"
                R = 0.0
                fit = np.zeros_like(multi_angle_convolution, dtype=float)

            elif n_peaks == 1:
                # --- Single-direction squall line: standard unimodal fit ---
                regime = "single_direction"

                # Roll the data so the (possibly wrap-straddling) peak sits at
                # the center of the array, making it fittable with a standard
                # non-periodic function.
                shift = n // 2 - convomax_idx
                rolled_data = np.roll(multi_angle_convolution, shift)
                rolled_peak_idx = (convomax_idx + shift) % n  # ~ n // 2

                if n_params == 3:
                    p0 = [convomax, rolled_peak_idx, n / 4]
                else:  # voigt
                    p0 = [convomax, rolled_peak_idx, n / 4, n / 8]

                popt, _ = curve_fit(
                    f=func, xdata=x_data, ydata=rolled_data,
                    p0=p0, maxfev=10000
                )
                fit_rolled = func(x_data, *popt)

                # Unroll the fit back to the original angle indexing
                fit = np.roll(fit_rolled, -shift)

                # Correct the fitted mean back to the original index space (periodic)
                fit_mean = (popt[1] - shift) % n
                fit_std = popt[2]
                fit_amplitude = popt[0]

                ss_res = np.sum((multi_angle_convolution - fit) ** 2)
                ss_tot = np.sum((multi_angle_convolution - np.mean(multi_angle_convolution)) ** 2)
                R = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

                fit_mean_deg = theta_range_deg[0] + fit_mean * angle_step
                fit_std_deg = fit_std * angle_step

            elif n_peaks == 2:
                # --- Split/sheared squall line: fit sum of two peaks ---
                regime = "split_bimodal"
                double_func = OLD_make_double_fit(func, n_params)

                i1, i2 = peak_idx[0], peak_idx[1]  # i1 = dominant (higher prominence)

                # Roll the data so the dominant peak sits at the center of the
                # array, so neither peak's fit is broken by the 0°/180° edge.
                shift = n // 2 - i1
                rolled_data = np.roll(multi_angle_convolution, shift)
                rolled_i1 = (i1 + shift) % n  # ~ n // 2
                rolled_i2 = (i2 + shift) % n

                amp1 = multi_angle_convolution[i1]
                amp2 = multi_angle_convolution[i2]
                width_guess = n / 8

                if n_params == 3:
                    p0 = [amp1, rolled_i1, width_guess,
                          amp2, rolled_i2, width_guess]
                else:  # voigt
                    gamma_guess = width_guess / 2
                    p0 = [amp1, rolled_i1, width_guess, gamma_guess,
                          amp2, rolled_i2, width_guess, gamma_guess]

                popt, _ = curve_fit(
                    f=double_func, xdata=x_data, ydata=rolled_data,
                    p0=p0, maxfev=20000
                )
                fit_rolled = double_func(x_data, *popt)

                # Unroll fit back to original angle indexing
                fit = np.roll(fit_rolled, -shift)

                p1, p2 = popt[:n_params], popt[n_params:]

                # Report the peak with the larger amplitude as "dominant"
                if p1[0] >= p2[0]:
                    dom, other = p1, p2
                else:
                    dom, other = p2, p1

                # Un-roll each fitted mean back to the original index space
                dom_mean = (dom[1] - shift) % n
                other_mean = (other[1] - shift) % n

                fit_amplitude = dom[0]
                fit_mean_deg = theta_range_deg[0] + dom_mean * angle_step
                fit_std_deg = dom[2] * angle_step
                secondary_mean_deg = theta_range_deg[0] + other_mean * angle_step

                separation_deg = abs(fit_mean_deg - secondary_mean_deg)
                # angles are periodic mod 180°; report the smaller of the two arcs
                separation_deg = min(separation_deg, 180.0 - separation_deg)

                ss_res = np.sum((multi_angle_convolution - fit) ** 2)
                ss_tot = np.sum((multi_angle_convolution - np.mean(multi_angle_convolution)) ** 2)
                R = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

            else:
                # --- 3+ peaks: disaggregated convection, no dominant direction(s) ---
                regime = "disaggregated"
                R = 0.0
                fit = np.zeros_like(multi_angle_convolution, dtype=float)

            # --- Shared scoring, only meaningful for the two fitted regimes ---
            if regime in ("single_direction", "split_bimodal"):
                amplitude_norm = np.clip(fit_amplitude / max_amplitude, 0.0, 1.0) if max_amplitude > 0 else 0.0
                alignment_sharpness = np.clip(1 - (fit_std_deg / theta_range_deg[-1]), 0.0, 1.0)
                R_clipped = np.clip(R, 0.0, 1.0)
                alignment_score = R_clipped * alignment_sharpness * amplitude_norm
            else:
                # isotropic / disaggregated -> no coherent alignment by definition
                alignment_score = 0.0

        except (RuntimeError, ValueError) as e:
            if verbose:
                print(f"Anisotropy... Fit failed ({regime}): {e}")
            regime = "fit_failed"

        if plot:
            fig, ax = plt.subplots(1, 1, figsize=(16, 14))
            ax.plot(theta_range_deg, multi_angle_convolution, label="convolution", linewidth=2)
            ax.plot(theta_range_deg, fit, label=f"fit ({fit_function}, {regime})",
                    linestyle="--", linewidth=2)
            ax.set_xlabel("angle [deg]", fontsize=20)
            ax.set_ylabel("convolution product", fontsize=20)
            title = (
                f"Convolution with 2D gaussian = f(angle)\n"
                f"{fit_function.capitalize()} fit — regime: {regime}, n_peaks={n_peaks}\n"
                f"R² = {R:.4f}, Sharpness = {alignment_sharpness:.4f}, "
                f"Amplitude = {amplitude_norm:.4f}, Score = {alignment_score:.4f}\n"
                f"Concentration(k=1) = {concentration_1:.3f}, Concentration(k=2) = {concentration_2:.3f}"
            )
            ax.set_title(title, fontsize=18)
            if regime in ("single_direction", "split_bimodal"):
                ax.axvline(fit_mean_deg, label=f"μ₁ ({fit_mean_deg:.2f}°)", c="red", linewidth=1, linestyle="--")
                ax.axvspan(fit_mean_deg - fit_std_deg, fit_mean_deg + fit_std_deg,
                           alpha=0.2, color='grey', label=f'±σ₁ ({fit_std_deg:.2f}°)')
            if regime == "split_bimodal" and secondary_mean_deg is not None:
                ax.axvline(secondary_mean_deg, label=f"μ₂ ({secondary_mean_deg:.2f}°)",
                           c="purple", linewidth=1, linestyle=":")
            ax.legend(fontsize=16)
            ax.set_xlim(theta_range_deg[0], theta_range_deg[-1])
            ax.set_ylim(0, max_amplitude)
            plt.show()

        if verbose:
            end_time = timeit.time()
            print("Anisotropy... Done" + f"\t({end_time - start_time:.2f}s) — regime: {regime}")

        return (alignment_score, R, alignment_sharpness, amplitude_norm,
                fit, fit_amplitude, fit_mean_deg, fit_std_deg,
                convomax, convomax_angle, n_peaks, regime,
                concentration_1, concentration_2,
                secondary_mean_deg, separation_deg)

    except Exception:
        print(f"anisotropy failed\n{traceback.format_exc()}")
        return empty_return


def anisotropy(
        multi_angle_convolution: np.ndarray,
        theta_range_rad: np.ndarray,
        fit_function: str = "gauss",
        max_amplitude: float = 0.02,
        verbose: bool = True,
        plot: bool = False,
    ):
    """
    Computes the alignment in image of regions based on convolutions
    between a 2D autocorrelated image and a gaussian through
    multiple lines defined by multiple angles.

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

    max_amplitude : float, default 0.02
        Reference amplitude to normalize fitted amplitude against.
        Should reflect the typical/maximum convolution scale in your
        dataset (units depend on your normalization upstream).

    verbose : bool, default True
        If True prints details.

    plot : bool, default False
        If True shows fitting plot.

    Returns
    -------
    alignment_score : float
        Combined alignment metric (0-1) for the dominant peak.
        0 = isotropic, 1 = sharp anisotropic peak.

    R : float
        R-squared value (0-1) of the fit actually used (single or double).

    alignment_sharpness : float
        Sharpness metric (0-1) of the dominant peak.
        1 = sharp peak, 0 = broad distribution.

    amplitude_norm : float
        Dominant peak's fitted amplitude / max_amplitude.

    fit : np.ndarray, shape = shape(theta_range_rad)
        Fitted function values (single or sum-of-two, depending on regime),
        in the original (unrolled) angle indexing.

    fit_amplitude : float
        Amplitude of the dominant fitted peak.

    fit_mean_deg : float
        Mean angle of the dominant fitted peak [degrees].

    fit_std_deg : float
        Width parameter of the dominant fitted peak [degrees].

    convomax : float
        Peak convolution value (raw data).

    convomax_angle : float
        Angle of maximum convolution [degrees] (raw data).
    """

    # --- Safe defaults ---
    alignment_score = 0.0
    R = 0.0
    alignment_sharpness = 0.0
    amplitude_norm = 0.0
    fit = np.zeros_like(multi_angle_convolution, dtype=float)
    fit_amplitude = 0.0
    fit_mean_deg = 0.0
    fit_std_deg = 0.0
    convomax = 0.0
    convomax_angle = 0.0

    empty_return = (alignment_score, R, alignment_sharpness, amplitude_norm,
                     fit, fit_amplitude, fit_mean_deg, fit_std_deg,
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
            
            if fit_function == "voigt":
                p0 = [convomax, rolled_peak_idx, n/4, n/8]
            else:
                p0 = [convomax, rolled_peak_idx, n/4]
            
            popt, _ = curve_fit(
                f=func, xdata=x_data, ydata=rolled_data,
                p0=p0, maxfev=10000
            )
            fit_amplitude = popt[0]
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
            R = np.clip(1 - (ss_res / ss_tot), 0, 1) if ss_tot > 0 else 0.0

            fit_mean_deg = theta_range_deg[0] + fit_mean * angle_step
            fit_std_deg = fit_std * angle_step

            amplitude_norm = np.clip(fit_amplitude / max_amplitude, 0, 1) if max_amplitude > 0 else 0.0
            alignment_sharpness = np.clip(1 - (fit_std_deg / theta_range_deg[-1]), 0, 1)
            alignment_score = np.clip(R * alignment_sharpness * amplitude_norm, 0, 1)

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
                f"R² = {R:.4f}, Sharpness = {alignment_sharpness:.4f}, "
                f"Amplitude = {amplitude_norm:.4f}, Score = {alignment_score:.4f})\n"
            )
            ax.set_title(title, fontsize=18)
            ax.axvline(fit_mean_deg, label=f"μ ({fit_mean_deg:.2f}°)", c="red", linewidth=1, linestyle="--")
            ax.axvspan(fit_mean_deg - fit_std_deg, fit_mean_deg + fit_std_deg,
                       alpha=0.2, color='grey', label=f'±σ ({fit_std_deg:.2f}°)')
            ax.legend(fontsize=16)
            ax.set_xlim(theta_range_deg[0], theta_range_deg[-1])
            ax.set_ylim(0, max_amplitude)
            plt.show()

        if verbose:
            end_time = timeit.time()
            print("Anisotropy... Done" + f"\t({end_time - start_time:.2f}s)")

        return (alignment_score, R, alignment_sharpness, amplitude_norm,
                fit, fit_amplitude, fit_mean_deg, fit_std_deg,
                convomax, convomax_angle)

    except Exception:
        print(f"anisotropy failed\n{traceback.format_exc()}")
        return empty_return


def anisotropy_alltimes(
        dim_time: str,
        multi_angle_convolution: xr.DataArray,
        theta_range_rad: np.ndarray,
        fit_function: str = "gauss",
        max_amplitude: float = 0.02,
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

    max_amplitude : float, default 0.93
        Maximum possible amplitude to compare the 
        fitted amplitude.

    verbose : bool, default True
        If True prints details

    progress_bar : bool, default True
        If True prints progress bar
    
    Returns
    -------
    alignment_score : xr.DataArray, shape (time)
        Combined alignment metric (0-1).
    alignment_sharpness : xr.DataArray, shape (time)
        Sharpness metric (0-1).
        1 = sharp peak, 0 = broad distribution.
    
    R : xr.DataArray, shape (time)
        R-squared value indicating goodness of fit of the convolution
        distribution to a fitted function.
            - 1 means maximal fit quality
            - 0 means poor fit
        
    fit : xr.DataArray, shape = (time, theta_range_rad)
        Fitted function values.

    fit_mean_deg : xr.DataArray, shape (time)
        Mean angle of the fitted function.
    
    fit_std_deg : xr.DataArray, shape (time)
        Width parameter of the fitted function.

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

        alignment_score = xr.DataArray(
            data=np.zeros((len(time)), dtype=float),
            dims=("time",),
            coords={"time": time},
            name="alignment_score",
            attrs={"long_name": "Combined alignment metric",
                   "units": ""}
        )
        R = xr.DataArray(
            data=np.zeros((len(time)), dtype=float),
            dims=("time",),
            coords={"time": time},
            name="R",
            attrs={"long_name": "R-squared goodness of fit",
                   "units": ""}
        )
        alignment_sharpness = xr.DataArray(
            data=np.zeros((len(time)), dtype=float),
            dims=("time",),
            coords={"time": time},
            name="alignment_sharpness",
            attrs={"long_name": "Sharpness of alignment",
                   "units": ""}
        )
        amplitude_norm = xr.DataArray(
            data=np.zeros((len(time)), dtype=float),
            dims=("time",),
            coords={"time": time},
            name="amplitude_norm",
            attrs={"long_name": "Fitted function amplitude normed",
                   "units": ""}
        )
        fit = xr.DataArray(
            data=np.zeros((len(time), len(theta_range_degree)), dtype=float),
            dims=("time", "deg"),
            coords={"time": time, "deg": theta_range_degree},
            name="fit",
            attrs={"long_name": "Fitted function",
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
        fit_mean_deg = xr.DataArray(
            data=np.zeros((len(time)), dtype=float),
            dims=("time",),
            coords={"time": time},
            name="fit_mean_deg",
            attrs={"long_name": "Fitted function mean angle",
                   "units": "deg"}
        )
        fit_std_deg = xr.DataArray(
            data=np.zeros((len(time)), dtype=float),
            dims=("time",),
            coords={"time": time},
            name="fit_std_deg",
            attrs={"long_name": "Fitted function width parameter",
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
            (alignment_score[{dim_time: t}],
             R[{dim_time: t}],
             alignment_sharpness[{dim_time: t}],
             amplitude_norm[{dim_time: t}],
             fit[{dim_time: t}],
             fit_amplitude[{dim_time: t}],
             fit_mean_deg[{dim_time: t}],
             fit_std_deg[{dim_time: t}],
             convomax[{dim_time: t}],
             convomax_angle[{dim_time: t}]) = anisotropy(
                 multi_angle_convolution = multi_angle_convolution.isel({dim_time: t}).values,
                 theta_range_rad = theta_range_rad,
                 fit_function = fit_function,
                 max_amplitude = max_amplitude,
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

        return (alignment_score, R, alignment_sharpness, amplitude_norm, 
                fit, fit_amplitude, fit_mean_deg, fit_std_deg, 
                convomax, convomax_angle)
    except Exception:
        print("anisotropy_alltimes failed")
        traceback.print_exc()
        return None, None, None, None, None, None, None, None, None, None
    

def OLD_autospeed(
        dt: float,
        dx: float,
        image_t0: xr.DataArray,
        image_t1: xr.DataArray,
        verbose: bool = True
):
    """
    Find the average speed of given objects in image_t0
    by computing correlation between image_t0 shifted by ndx
    and image_t1.
    
    Parameters
    ----------
    image_t0 : xr.DataArray, shape (y,x)
        Mask of objects to follow (2D) at t.

    image_t1 : xr.DataArray, shape (y,x)
        Mask of objects to follow (2D) at t+dt.
    
    dx : float
        horizontal spatial resolution [m]

    dt : float
        time resolution [s].
    
    verbose: bool, default True
        If True prints details.
    
    Returns
    -------
    autospeed : xr.DataArray, shape()
        Global average speed of the objects between t and t+dt
    """
    try:
        if verbose:
            start_time = timeit.time()
            print("autospeed...", end="\r")

        for img in [image_t0, image_t1]:
            if img.ndim != 2:
                raise ValueError("image_t0 and image_t1 must be 2D arrays")

        # Remove mean (important for correlation stability)
        image_t0 = image_t0 - np.mean(image_t0)
        image_t1 = image_t1 - np.mean(image_t1)

        def compute_speed(im0, imX, delta_t):
            corr = correlate2d(imX, im0, mode="full")

            ymax, xmax = np.unravel_index(np.argmax(corr), corr.shape)

            cx = im0.shape[1] - 1
            shift_x = xmax - cx

            vx = shift_x * dx / delta_t

            return vx, corr
        
        # ===================== autospeed1 =====================
        vx, corr = compute_speed(image_t0, image_t1, dt)
        sigma = dx / dt
        autospeed = xr.DataArray(
            vx,
            name="autospeed",
            attrs={
                "long_name": f"Mean speed between t and t+dt (±{sigma:.2f} m/s)",
                "units": "m/s"
            }
        )

        # fig, ax = plt.subplots(4,3, figsize=(15,15))
        # (ax1,ax2,ax3,
        #  ax4,ax5,ax6,
        #  ax7,ax8,ax9,
        #  ax10, ax11, ax12) = (ax[0,0], ax[0,1], ax[0,2], 
        #                  ax[1,0], ax[1,1], ax[1,2],
        #                  ax[2,0], ax[2,1], ax[2,2],
        #                  ax[3,0], ax[3,1], ax[3,2])
        # ax1.pcolor(image_t0, cmap="coolwarm")
        # ax1.set_title("t0")
        # ax2.pcolor(image_t1, cmap="coolwarm")
        # ax2.set_title("t1")
        # ax3.pcolor(corr1, cmap="coolwarm")
        # ax3.set_title("corr(t0,t1)")

        # ax4.pcolor(image_t0, cmap="coolwarm")
        # ax4.set_title("t0")
        # ax5.pcolor(image_t2, cmap="coolwarm")
        # ax5.set_title("t2")
        # ax6.pcolor(corr2, cmap="coolwarm")
        # ax6.set_title("corr(t0,t2)")

        # ax7.pcolor(image_t0, cmap="coolwarm")
        # ax7.set_title("t0")
        # ax8.pcolor(image_t3, cmap="coolwarm")
        # ax8.set_title("t3")
        # ax9.pcolor(corr3, cmap="coolwarm")
        # ax9.set_title("corr(t0,t3)")

        # ax10.pcolor(image_t0, cmap="coolwarm")
        # ax10.set_title("t0")
        # ax11.pcolor(image_t4, cmap="coolwarm")
        # ax11.set_title("t4")
        # ax12.pcolor(corr4, cmap="coolwarm")
        # ax12.set_title("corr(t0,t4)")

        # fig.suptitle(image_t0.name)
        # fig.tight_layout()
        # fig.show()
        
        if verbose:
            end_time = timeit.time()
            print("autospeed... Done"+
                    f"\t({end_time - start_time:.2f}s)")
        
        return autospeed.round(2)
    except Exception:
        print(f"OLD_autospeed failed\n{traceback.format_exc()}")
        return


def OLD_autospeed_alltimes(
        image: xr.DataArray,
        dim_x: str,
        dim_time: str,
        verbose: bool = True,
        progress_bar: bool = True
):
    """
    Find the average speed of given objects in image_t0
    by computing correlation between image_t0 shifted by ndx
    and image_t1.
    
    Parameters
    ----------
    image : 3D xr.DataArray (time, y ,x)
        Mask of objects to follow (3D).
    
    dim_x : str
        Name of X dimension.

    dim_t : float
        Name of time dimension.
    
    verbose: bool, default True
        If True prints details.
    
    progress_bar : bool, default True
        If True and verbose True print progress_bar. 

    Returns
    -------
    autospeed1 : xr.DataArray, shape(time)
        Global average speed of the objects between t and t+dt
    
    autospeed2 : xr.DataArray, shape(time)
        Global average speed of the objects between t and t+2dt
    
    autospeed3 : xr.DataArray, shape(time)
        Global average speed of the objects between t and t+3dt
    
    autospeed4 : xr.DataArray, shape(time)
        Global average speed of the objects between t and t+4dt
    """
    try:
        time = image[dim_time]
        if verbose:
            if progress_bar:
                pbar = tqdm(total=len(time)-4, position=0, leave=True, desc="autospeed")
            else:
                start_time = timeit.time()
                print("autospeed...", end="\r")
        
        x = image[dim_x]
        dx = (x[1]-x[0]).round(0).item()
        dt = ((time[1]-time[0])*24*60*60).round(0).item()
        
        # sigma1 = dx / dt
        # autospeed1 = xr.DataArray(
        #     data = np.zeros(len(time)-1, dtype=float),
        #     dims = (dim_time),
        #     coords = {dim_time: time.isel({dim_time: slice(None, len(time)-1)})}},
        #     name = f"autospeed1_{image.name}" if image.name else "autospeed1",
        #     attrs = {
        #         "long_name": f"Mean speed between t and t+dt (±{sigma1:.2f} m/s)",
        #         "units": "m/s"
        #     }
        # )
        # sigma2 = dx / (2 * dt)
        # autospeed2 = xr.DataArray(
        #     data = np.zeros(len(time)-2, dtype=float),
        #     dims = (dim_time),
        #     coords = {dim_time: time.isel({dim_time: slice(None, len(time)-2)})}},
        #     name = f"autospeed2_{image.name}" if image.name else "autospeed2",
        #     attrs = {
        #         "long_name": f"Mean speed between t and t+dt (±{sigma2:.2f} m/s)",
        #         "units": "m/s"
        #     }
        # )
        # sigma3 = dx / (3 * dt)
        # autospeed3 = xr.DataArray(
        #     data = np.zeros(len(time)-3, dtype=float),
        #     dims = (dim_time),
        #     coords = {dim_time: time.isel({dim_time: slice(None, len(time)-3)})}},
        #     name = f"autospeed3_{image.name}" if image.name else "autospeed3",
        #     attrs = {
        #         "long_name": f"Mean speed between t and t+dt (±{sigma3:.2f} m/s)",
        #         "units": "m/s"
        #     }
        # )
        sigma4 = dx / (4 * dt)
        autospeed4 = xr.DataArray(
            data = np.full(len(time), np.nan, dtype=float),
            dims = (dim_time),
            coords = {dim_time: time},
            name = f"autospeed4_{image.name}" if image.name else "autospeed4",
            attrs = {
                "long_name": f"Mean speed between t and t+dt (±{sigma4:.2f} m/s)",
                "units": "m/s"
            }
        )
        for t in range(len(time)-4):
            (autospeed4[{dim_time: t}]) = OLD_autospeed(
                image_t0=image[{dim_time: t}],
                image_t1=image[{dim_time: t+4}],
                dt=4*dt,
                dx=dx,
                verbose=False
                )
            if verbose and progress_bar:
                    pbar.update(1)
        
        if verbose:
            if progress_bar:
                pbar.close()
            else:
                end_time = timeit.time()
                print("autospeed... Done"+
                        f"\t({end_time - start_time:.2f}s)")
        
        return autospeed4.round(2)
    except Exception:
        print(f"OLD_autospeed_alltimes failed\n{traceback.format_exc()}")
        return

