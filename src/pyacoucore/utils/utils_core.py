# -*- coding: utf-8 -*-
import pickle
from pathlib import Path
import numpy as np
import scipy

#import matplotlib.pyplot as plt
#import matplotlib.tri as mtri
#import matplotlib as mpl
# import scipy

#import gmsh
#import meshio

#import plotly.express as px
#import plotly.graph_objects as go
#import plotly.figure_factory as ff
#import plotly.io as pio
#import plotly.figure_factory as ff
#import plotly.graph_objs as go
#from plotly.subplots import make_subplots

#from PIL import Image, ImageChops
#import io

#import PyPDF2
#import pdf2image 
# from PyPDF2 import PdfReader, PdfWriter

# from receivers import Receiver
#import receivers

def find_freq_index(freq_vec, freq_target=1000.0):
    """
    Find the index of the frequency closest to a target frequency.

    Parameters
    ----------
    freq_vec : array_like
        One-dimensional frequency vector, in Hz, with shape (Nf,),
        where Nf is the number of frequency bins.
    freq_target : float, optional
        Target frequency, in Hz. Default is 1000.0.

    Returns
    -------
    id_f : int
        Index of the frequency closest to the target frequency.

    Notes
    -----
    If two or more frequencies are equally close to the target,
    the index of the first occurrence is returned.

    Examples
    --------
    >>> freq_vec = np.array([100, 200, 300, 400])
    >>> find_freq_index(freq_vec, freq_target=280)
    2
    """
    freq_vec = np.asarray(freq_vec, dtype=float)
    id_f = int(np.argmin(np.abs(freq_vec - freq_target)))
    return id_f

def pressure_normalize(pressure):
    r"""
    Normalize the sound pressure magnitude by its maximum value.

    Parameters
    ----------
    pressure : array_like
        Real or complex sound pressure array, in Pa.

    Returns
    -------
    pressure_norm : numpy.ndarray
        Dimensionless normalized pressure magnitude, with the
        same shape as the input and values between 0 and 1.

    Notes
    -----
    The normalized pressure magnitude is computed as

    .. math::

        p_\mathrm{norm} = \frac{|p|}{\max(|p|)}.

    The normalization is performed over the entire array.
    Phase information is discarded.

    The input must contain at least one nonzero pressure value
    to avoid division by zero.
    """
    p_abs = np.abs(pressure)
    pressure_norm = p_abs / np.amax(p_abs)

    return pressure_norm

def pressure2spl(pressure, p_ref=2e-5):
    r"""
    Convert sound pressure to sound pressure level (SPL).

    Parameters
    ----------
    pressure : array_like
        Real or complex sound pressure, in Pa.
        The pressure magnitude is assumed to represent the
        root-mean-square (RMS) pressure.
    p_ref : float, optional
        Reference sound pressure, in Pa. Must be positive.
        Default is 2e-5 Pa (20 micropascals), corresponding
        to the standard reference pressure in air.

    Returns
    -------
    spl : numpy.ndarray or float
        Sound pressure level, in dB re p_ref, with the same
        shape as the input.

    Notes
    -----
    The sound pressure level is computed as

    .. math::

        L_p = 20 \log_{10}\left(\frac{|p|}{p_\mathrm{ref}}\right).

    If the input represents peak pressure amplitudes rather
    than RMS values, the pressure must be divided by
    :math:`\sqrt{2}` for sinusoidal signals before conversion.

    Zero pressure values result in negative infinity.
    """
    spl = 10 * np.log10((np.abs(pressure) / p_ref) ** 2)
    return np.real(spl)

def normalized_db(data, dinrange=10):
    r"""
    Compute normalized decibel values for colormap visualization.

    Parameters
    ----------
    data : array_like
        Real or complex data to be represented on a logarithmic
        color scale, such as sound pressure or radiation directivity.
    dinrange : float, optional
        Dynamic range of the color scale, in dB.
        Must be non-negative. Default is 10.

    Returns
    -------
    color_par : numpy.ndarray
        Normalized decibel values with the same shape as the
        input data, limited to the interval [-dinrange, 0].

    Notes
    -----
    The magnitude of the input data is normalized by its
    maximum value and converted to decibels. Values below
    the negative dynamic range are clipped according to

    .. math::

        C = \max \left[
        20 \log_{10} \left( \frac{|d|}{\max(|d|)} \right),
        -D
        \right],

    where :math:`d` is the input data and :math:`D` is the
    desired dynamic range in dB.

    The normalization is performed over the entire array.
    Phase information is discarded.

    The input must contain at least one nonzero value.

    See Also
    --------
    pressure_normalize
    pressure2spl
    """
    if not np.isfinite(dinrange) or dinrange < 0:
        raise ValueError("Dynamic range must be finite and non-negative.")
    data = pressure_normalize(data)
    with np.errstate(divide="ignore"):
        color_par = pressure2spl(data, p_ref=1.0)
    return np.clip(color_par, -dinrange, 0.0)

def create_angle_grid(n_pts_original, grid_factor=2,
                      limit_phi=(-180, 180),
                      limit_theta=(-90, 90)):
    r"""
    Create a regular angular grid for spherical data interpolation.

    Parameters
    ----------
    n_pts_original : int
        Number of points in the original angular discretization.
    grid_factor : int, optional
        Resolution factor applied to the original number of points.
        The number of samples along each angular dimension is
        given by grid_factor * n_pts_original. Default is 2.
    limit_phi : tuple of float, optional
        Lower and upper azimuth limits, in degrees.
        Default is (-180, 180).
    limit_theta : tuple of float, optional
        Lower and upper elevation limits, in degrees.
        Default is (-90, 90).

    Returns
    -------
    grid_phi : numpy.ndarray
        Two-dimensional azimuth grid, in rad, with shape (N, N).
    grid_theta : numpy.ndarray
        Two-dimensional elevation grid, in rad, with shape (N, N).

    Notes
    -----
    The number of samples along each angular dimension is

    .. math::

        N = g N_\mathrm{original},

    where :math:`g` is the grid factor and
    :math:`N_\mathrm{original}` is the original number of points.

    The angular samples are uniformly spaced and include both
    endpoints of the specified intervals.

    The azimuth angle is measured from the positive x-axis
    towards the positive y-axis. The elevation angle is measured
    from the xy-plane.

    The resulting grid is uniform in angular coordinates,
    but not in solid angle.

    See Also
    --------
    sph2cart
    cart2sph
    """
    limit_phi_rad = np.deg2rad(limit_phi)
    limit_theta_rad = np.deg2rad(limit_theta)
    n_pts = grid_factor * n_pts_original
    new_phi = np.linspace(limit_phi_rad[0], limit_phi_rad[1], n_pts)
    new_theta = np.linspace(limit_theta_rad[0], limit_theta_rad[1], n_pts)
    grid_phi, grid_theta = np.meshgrid(new_phi, new_theta)
    return grid_phi, grid_theta

def interpolate2regulargrid(sph, data_sph, grid_phi, grid_theta,
                            method="cubic", fill_value=np.nan):
    r"""
    Interpolate scattered spherical data onto a regular angular grid.

    Parameters
    ----------
    sph : array_like
        Cartesian coordinates (x, y, z) of the original points
        distributed over a spherical surface centered at the
        origin, with shape (Npts, 3).
    data_sph : array_like
        Real or complex data associated with the original
        spherical points, with shape (Npts,).
    grid_phi : numpy.ndarray
        Target azimuth grid, in rad.
    grid_theta : numpy.ndarray
        Target elevation grid, in rad. Must have the same
        shape as grid_phi.
    method : {'linear', 'nearest', 'cubic'}, optional
        Interpolation method passed to scipy.interpolate.griddata.
        Default is 'cubic'.
    fill_value : float or complex, optional
        Value assigned to points outside the convex hull of
        the original angular discretization. Default is NaN.
        This parameter has no effect for nearest-neighbor
        interpolation.

    Returns
    -------
    grid_data : numpy.ndarray
        Interpolated data with the same shape as grid_phi
        and grid_theta.

    Notes
    -----
    The Cartesian coordinates of the original points are
    converted to spherical coordinates. The interpolation
    is then performed in the two-dimensional azimuth-elevation
    domain using scipy.interpolate.griddata.

    The radial coordinate is disregarded.

    The azimuth angle is measured from the positive x-axis
    towards the positive y-axis. The elevation angle is
    measured from the xy-plane.

    The interpolation does not explicitly account for
    azimuth periodicity or the geometrical singularities
    at the poles.

    Cubic interpolation may introduce overshoots and
    interpolation artifacts, particularly for sparse
    angular discretizations.

    See Also
    --------
    create_angle_grid
    cart2sph
    sph2cart
    scipy.interpolate.griddata
    """
    sph = np.asarray(sph, dtype=float)
    data_sph = np.asarray(data_sph)

    # Convert Cartesian coordinates to angular coordinates
    _, theta, phi = cart2sph(
        sph[:, 0], sph[:, 1], sph[:, 2]
    )

    angular_pts = np.column_stack((phi, theta))

    # Interpolate onto the regular angular grid
    grid_data = scipy.interpolate.griddata(
        angular_pts,
        data_sph,
        (grid_phi, grid_theta),
        method=method,
        fill_value=fill_value,
        rescale=False
    )

    return grid_data
   
def third_octave_freqs(freq):
    r"""
    Compute nominal third-octave center frequencies and band limits.

    Parameters
    ----------
    freq : array_like
        One-dimensional frequency vector, in Hz, with shape (Nf,),
        where Nf is the number of frequency bins.

    Returns
    -------
    fcentre : numpy.ndarray
        Nominal third-octave center frequencies, in Hz.
    flower : numpy.ndarray
        Lower frequency limits of the third-octave bands, in Hz.
    fupper : numpy.ndarray
        Upper frequency limits of the third-octave bands, in Hz.

    Notes
    -----
    Only bands whose nominal center frequencies lie within
    the range of the input frequency vector are returned.

    The lower and upper band limits are computed using the
    base-2 approximation:

    .. math::

        f_l = f_c 2^{-1/6},

    .. math::

        f_u = f_c 2^{1/6},

    where :math:`f_c` is the nominal center frequency.

    The available nominal center frequencies range from
    16 Hz to 20 kHz.

    The first and last selected bands may extend beyond
    the frequency range of the input vector.

    See Also
    --------
    third_octave_avg
    """
    freq = np.asarray(freq, dtype=float)

    # Nominal center frequencies
    fcentre = np.array([
        16, 20, 25, 31.5, 40, 50, 63, 80, 100, 125,
        160, 200, 250, 315, 400, 500, 630, 800, 1000,
        1250, 1600, 2000, 2500, 3150, 4000, 5000,
        6300, 8000, 10000, 12500, 16000, 20000
    ])

    # Select bands within the frequency range
    mask = (
        (fcentre >= np.min(freq)) &
        (fcentre <= np.max(freq))
    )

    fcentre = fcentre[mask]

    # Compute band limits
    fd = 2**(1/6)

    flower = fcentre / fd
    fupper = fcentre * fd

    return fcentre, flower, fupper

def third_octave_avg(freq, data, magnitude=True):
    r"""
    Average frequency-domain data over third-octave bands.

    Parameters
    ----------
    freq : array_like
        One-dimensional frequency vector, in Hz, with shape (Nf,).
    data : array_like
        Real or complex frequency-domain data.
        The last dimension must correspond to the frequency
        vector and have length Nf.
    magnitude : bool, optional
        If True, average the magnitude of the data.
        If False, average the original data, preserving its
        real or complex representation. Default is True.

    Returns
    -------
    data_oct : numpy.ndarray
        Third-octave averaged data. The last dimension contains
        Nb frequency bands, while all other dimensions are
        preserved.
    fcentre : numpy.ndarray
        Nominal third-octave center frequencies, in Hz,
        with shape (Nb,).
    flower : numpy.ndarray
        Lower frequency limits of the bands, in Hz,
        with shape (Nb,).
    fupper : numpy.ndarray
        Upper frequency limits of the bands, in Hz,
        with shape (Nb,).

    Raises
    ------
    ValueError
        If the last dimension of the data does not match
        the length of the frequency vector.

    Notes
    -----
    The arithmetic mean is computed over the discrete frequency
    bins contained within each third-octave band.

    If magnitude is True, the band average is computed as

    .. math::

        \bar{d}_b = \frac{1}{N_b}
        \sum_{k \in \mathcal{I}_b} |d_k|,

    where :math:`\mathcal{I}_b` is the set of frequency indices
    belonging to band :math:`b`, and :math:`N_b` is the number
    of frequency bins within that band.

    If magnitude is False, the arithmetic mean is computed
    directly from the original data.

    Bands containing no frequency bins are assigned NaN.

    This function performs arithmetic averaging, not energetic
    averaging or spectral integration.

    See Also
    --------
    third_octave_freqs
    """
    freq = np.asarray(freq, dtype=float)
    data = np.asarray(data)

    # Check frequency dimension
    if data.ndim == 0 or data.shape[-1] != freq.size:
        raise ValueError(
            "The last dimension of data must match "
            "the length of the frequency vector."
        )

    # Get third-octave frequencies
    fcentre, flower, fupper = third_octave_freqs(freq)

    # Choose transformation
    if magnitude:
        data = np.abs(data)

    # Define output shape and data type
    output_shape = data.shape[:-1] + (len(fcentre),)
    dtype = np.result_type(data.dtype, np.float64)

    data_oct = np.full(output_shape, np.nan, dtype=dtype)

    # Average data within each frequency band
    for jfc in range(len(fcentre)):

        mask = (
            (freq >= flower[jfc]) &
            (freq < fupper[jfc])
        )

        if np.any(mask):
            data_oct[..., jfc] = np.mean(
                data[..., mask], axis=-1
            )

    return data_oct, fcentre, flower, fupper

def save(obj, filename="fname", path=""):
    """
    Save the state of a class instance to a pickle file.

    Parameters
    ----------
    obj : object
        Class instance whose attributes are to be saved.
        The object must have a __dict__ attribute.
    filename : str, optional
        Name of the output file, without the .pkl extension.
        Default is 'fname'.
    path : str or pathlib.Path, optional
        Directory in which the file is saved.
        Default is the current working directory.

    Returns
    -------
    None

    Notes
    -----
    Only the instance attributes stored in obj.__dict__
    are serialized, rather than the entire class instance.

    All stored attributes must be compatible with pickle
    serialization.

    An existing file with the same name will be overwritten.

    The destination directory must already exist.

    See Also
    --------
    load
    """
    path_filename = Path(path) / (filename + ".pkl")

    with open(path_filename, "wb") as f:
        pickle.dump(
            obj.__dict__, f,
            protocol=pickle.HIGHEST_PROTOCOL
        )

def load(obj, filename="fname", path=""):
    """
    Restore the state of a class instance from a pickle file.

    Parameters
    ----------
    obj : object
        Existing class instance whose attributes are to be
        restored. The object must have a __dict__ attribute.
    filename : str, optional
        Name of the input file, without the .pkl extension.
        Default is 'fname'.
    path : str or pathlib.Path, optional
        Directory containing the pickle file.
        Default is the current working directory.

    Returns
    -------
    None

    Notes
    -----
    The saved instance attributes are loaded into the
    existing object, modifying it in place.

    Attributes present in the saved state overwrite
    corresponding attributes of the existing object.
    Attributes not present in the saved state are preserved.

    The user is responsible for ensuring compatibility
    between the saved state and the current class definition.

    Warnings
    --------
    Only load pickle files from trusted sources.
    Unpickling malicious data can execute arbitrary code.

    See Also
    --------
    save
    """
    path_filename = Path(path) / (filename + ".pkl")

    with open(path_filename, "rb") as f:
        tmp_dict = pickle.load(f)

    if not isinstance(tmp_dict, dict):
        raise ValueError(
            "The pickle file does not contain an instance dictionary."
        )

    obj.__dict__.update(tmp_dict)  

def sph2cart(r, theta, phi):
    r"""
    Convert spherical coordinates to Cartesian coordinates.

    Parameters
    ----------
    r : array_like
        Radial distance from the origin, in m.
    theta : array_like
        Elevation angle measured from the xy-plane, in rad.
    phi : array_like
        Azimuth angle measured from the positive x-axis
        towards the positive y-axis, in rad.

    Returns
    -------
    x, y, z : float or numpy.ndarray
        Cartesian coordinates, in m.

    Notes
    -----
    The inputs must have broadcast-compatible shapes.
    The elevation-azimuth convention is used.
    """

    r = np.asarray(r, dtype=float)
    theta = np.asarray(theta, dtype=float)
    phi = np.asarray(phi, dtype=float)

    x = r * np.cos(theta) * np.cos(phi)
    y = r * np.cos(theta) * np.sin(phi)
    z = r * np.sin(theta)
    return x, y, z

def cart2sph(x, y, z):
    r"""
    Convert Cartesian coordinates to spherical coordinates.

    Parameters
    ----------
    x, y, z : array_like
        Cartesian coordinates, in m.

    Returns
    -------
    r : float or numpy.ndarray
        Radial distance from the origin, in m.
    theta : float or numpy.ndarray
        Elevation angle, in rad, in the interval
        [-pi/2, pi/2].
    phi : float or numpy.ndarray
        Azimuth angle, in rad, in the interval
        [-pi, pi].

    Notes
    -----
    The inputs must have broadcast-compatible shapes.
    At the origin, both angles are conventionally set
    to zero. On the z-axis, the azimuth is set to zero.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    r_xy = np.hypot(x, y)

    r = np.hypot(r_xy, z)
    theta = np.arctan2(z, r_xy)
    phi = np.arctan2(y, x)

    # Handle undefined angles
    theta = np.where(r == 0, 0.0, theta)
    phi = np.where(r_xy == 0, 0.0, phi)
    return r, theta, phi

def add_noise(b_true, snr=20, seed=10):
    """
    Add real or complex Gaussian noise at a prescribed SNR. (Same as in `PyRegTools`)

    The noise vector is scaled to satisfy

    .. math::

        \\|\\mathbf{n}\\|_2
        =
        10^{-\\mathrm{SNR}/20}
        \\|\\mathbf{b}_{\\mathrm{true}}\\|_2.

    Complex-valued inputs receive circular complex Gaussian noise,
    with independent real and imaginary components.

    Parameters
    ----------
    b_true : ndarray, shape (M,)
        Noiseless measurement vector.
    snr : float, default=20
        Target signal-to-noise ratio in decibels.
    seed : int, numpy.random.Generator or None, default=10
        Random seed or random number generator used for
        reproducible noise generation

    Returns
    -------
    b_noisy : ndarray, shape (M,)
        Measurement vector with additive noise.
    """
    b_true = np.asarray(b_true)
    rng = np.random.default_rng(seed)

    if np.iscomplexobj(b_true):
        noise = (rng.normal(loc=0.0, scale=1.0, size=b_true.shape)
            + 1j * rng.normal(loc=0.0, scale=1.0, size=b_true.shape)) / np.sqrt(2)
    else:
        noise = rng.normal(loc=0.0, scale=1.0, size=b_true.shape)
    noise *= (10**(-snr / 20) * np.linalg.norm(b_true) / np.linalg.norm(noise))
    return b_true + noise

def diffusion_coef_equiang(frequency, ps_abs):
    r"""
    Compute the directional diffusion coefficient for
    equal-solid-angle sampling.

    Parameters
    ----------
    frequency : array_like
        One-dimensional frequency vector, in Hz, with shape (Nf,).
    ps_abs : array_like
        Scattered sound pressure at the receiver positions, in Pa,
        with shape (Nr, Nf), where Nr is the number of receivers
        and Nf is the number of frequency bins.
        Real or complex pressure values are accepted.

    Returns
    -------
    d_coef : numpy.ndarray
        Directional diffusion coefficient at each frequency,
        with shape (Nf,). Dimensionless.

    Notes
    -----
    The diffusion coefficient is computed according to

    .. math::

        d = \frac{
        \left(\sum_{i=1}^{N_r}|p_i|^2\right)^2
        - \sum_{i=1}^{N_r}|p_i|^4
        }{
        (N_r-1)\sum_{i=1}^{N_r}|p_i|^4
        }.

    The receiver positions are assumed to represent equal
    solid angles. Therefore, no area correction is applied.

    A diffusion coefficient of zero corresponds to energy
    concentrated at a single receiver position, whereas a
    coefficient of one corresponds to a uniform distribution
    of scattered pressure magnitude.

    Frequencies with zero scattered pressure at all receiver
    positions are assigned NaN.

    See Also
    --------
    diffusion_coef_gauss
    diffusion_coef_norm
    """
    frequency = np.asarray(frequency, dtype=float)
    ps_abs = np.asarray(ps_abs)
    d_coef = np.zeros(len(frequency))
    num_of_recs = ps_abs.shape[0]
    for ic in range(len(frequency)):     
        d_coef[ic] = (np.sum((ps_abs[:,ic])**2)**2 - np.sum(((ps_abs[:,ic])**2) ** 2)) /\
            ((num_of_recs - 1) * np.sum(((ps_abs[:,ic])**2) ** 2))        
    d_coef[d_coef < 0] = 0  
    return d_coef

def area_factors(receivers):
    r"""
    Compute area correction factors for a regular hemispherical
    receiver grid.

    Parameters
    ----------
    receivers : numpy.ndarray
        Cartesian coordinates of the receiver positions, in m,
        with shape (Nr, 3).

    Returns
    -------
    n_imag : numpy.ndarray
        Alternative correction factors based on the polar
        angle, with shape (Nr,).
    n_i_areas : numpy.ndarray
        Relative solid-angle correction factors, normalized
        by the smallest associated area, with shape (Nr,).

    Notes
    -----
    The receiver positions are assumed to lie on a hemisphere
    centered at the origin, with constant polar and azimuthal
    angular increments.

    The polar angle is measured from the positive z-axis
    and is obtained from the elevation angle as

    .. math::

        \vartheta = \frac{\pi}{2} - \theta.

    For interior receiver positions, the associated area
    factor is proportional to

    .. math::

        a_i = 2 \sin\vartheta_i
        \sin\left(\frac{\Delta\vartheta}{2}\right).

    Special area expressions are used for receiver positions
    located at the pole and equator.

    The relative area factors are computed as

    .. math::

        n_i = \frac{a_i}{\min_j(a_j)}.

    The angular increments are inferred from the receiver
    coordinates. Consequently, the ordering of the receiver
    positions must be consistent with the assumed grid
    construction.

    See Also
    --------
    diffusion_coef_gauss
    cart2sph
    """
    # Cartesian to spherical coords
    r, theta, phi = cart2sph(receivers[:, 0], receivers[:, 1], receivers[:, 2])
    theta_deg = 90-np.round(np.rad2deg(theta), decimals=0)
    phi_deg = np.round(np.rad2deg(phi), decimals=0)
    
    theta = np.deg2rad(theta_deg)
    phi = np.deg2rad(phi_deg)
    # dtheta
    theta_shifted = np.roll(theta, 1)
    d_theta_vec = np.abs(theta_shifted[1:]-theta[1:])
    
    d_theta = np.amax(d_theta_vec)
    #dphi
    d_phi = np.abs(phi[-1] - phi[-2])
    
    #theta = np.pi/2-theta
    # Me
    n_imag = np.cos(theta)/np.cos(np.deg2rad(85)) - 1
    
    # ISO
    ai = np.zeros(len(theta))
    ai = 2*np.sin(theta)*np.sin(d_theta/2)
    ai[theta_deg == 0] = (4*np.pi/d_phi)*(np.sin(d_theta/4))**2
    ai[theta_deg == 90] = np.sin(d_theta/2)
    n_i_areas = ai / np.amin(ai)
    return n_imag, n_i_areas

def diffusion_coef_gauss(frequency, ps_abs, receivers):
    r"""
    Compute the directional diffusion coefficient with
    solid-angle correction.

    Parameters
    ----------
    frequency : array_like
        One-dimensional frequency vector, in Hz, with shape (Nf,).
    ps_abs : array_like
        Real or complex scattered sound pressure at the receiver
        positions, in Pa, with shape (Nr, Nf).
    receivers : numpy.ndarray
        Cartesian coordinates of the receiver positions, in m,
        with shape (Nr, 3).

    Returns
    -------
    d_coef : numpy.ndarray
        Area-corrected directional diffusion coefficient at
        each frequency, with shape (Nf,). Dimensionless.

    Notes
    -----
    The receiver positions are assumed to lie on a regular
    hemispherical angular grid with unequal associated
    solid angles.

    Relative area correction factors are obtained using
    the area_factors function.

    The diffusion coefficient is computed as

    .. math::

        d = \frac{
        \left(\sum_{i=1}^{N_r}n_i|p_i|^2\right)^2
        - \sum_{i=1}^{N_r}n_i|p_i|^4
        }{
        \left(\sum_{i=1}^{N_r}n_i-1\right)
        \sum_{i=1}^{N_r}n_i|p_i|^4
        },

    where :math:`n_i` is the relative solid-angle correction
    factor associated with the i-th receiver.

    Frequencies with zero scattered pressure at all receiver
    positions are assigned NaN.

    See Also
    --------
    area_factors
    diffusion_coef_equiang
    diffusion_coef_norm
    """
    frequency = np.asarray(frequency, dtype=float)
    ps_abs = np.asarray(ps_abs)
    
    _, ni = area_factors(receivers)
    d_coef = np.zeros(len(frequency))
    
    for ic in range(len(frequency)):     
        d_coef[ic] = (np.sum(ni*(ps_abs[:,ic])**2)**2 - np.sum(ni*((ps_abs[:,ic])**2) ** 2)) /\
            ((np.sum(ni)-1) * np.sum(ni*((ps_abs[:,ic])**2) ** 2))        
    d_coef[d_coef < 0] = 0  
    return d_coef

def diffusion_coef_norm(d_coef_sample, d_coef_ref):
    r"""
    Compute the normalized directional diffusion coefficient.

    Parameters
    ----------
    d_coef_sample : array_like
        Directional diffusion coefficient of the test sample.
    d_coef_ref : array_like
        Directional diffusion coefficient of the reference
        surface. Must have a shape compatible with
        d_coef_sample.

    Returns
    -------
    norm_gamma : numpy.ndarray or float
        Normalized directional diffusion coefficient.
        Dimensionless.

    Notes
    -----
    The normalized diffusion coefficient is computed as

    .. math::

        d_n = \frac{d_s-d_r}{1-d_r},

    where :math:`d_s` and :math:`d_r` are the directional
    diffusion coefficients of the test sample and reference
    surface, respectively.

    The reference surface accounts for diffusion associated
    with the measurement geometry and finite sample dimensions.

    Negative values may occur when the diffusion coefficient
    of the sample is smaller than that of the reference surface.

    The normalized coefficient is undefined when the
    reference diffusion coefficient is equal to one.

    See Also
    --------
    diffusion_coef_equiang
    diffusion_coef_gauss
    """
    d_coef_sample = np.asarray(d_coef_sample, dtype=float)
    d_coef_ref = np.asarray(d_coef_ref, dtype=float)
    norm_gamma = (d_coef_sample - d_coef_ref)/(1-d_coef_ref)
    return norm_gamma

def scattering_coef_angdep(frequency, p_sample, p_ref):
    r"""
    Compute the angle-dependent scattering coefficient from
    complex reflection directivities.

    Parameters
    ----------
    frequency : array_like
        One-dimensional frequency vector, in Hz, with shape (Nf,).
    p_sample : array_like
        Complex scattered sound pressure of the test sample,
        in Pa, with shape (Nr, Nf), where Nr is the number of
        receiver positions and Nf is the number of frequency bins.
    p_ref : array_like
        Complex scattered sound pressure of the reference surface,
        in Pa, with shape (Nr, Nf). The receiver positions and
        frequency bins must correspond to those of p_sample.

    Returns
    -------
    scatt_coeff : numpy.ndarray
        Angle-dependent scattering coefficient at each frequency,
        with shape (Nf,). Dimensionless.

    Notes
    -----
    The scattering coefficient is estimated from the normalized
    complex correlation between the reflection directivities
    of the test sample and reference surface, following the
    approach proposed by Mommertz [1]_.

    .. math::

        s = 1 -
        \frac{
        \left|\sum_{i=1}^{N_r} p_{s,i}p_{r,i}^{*}\right|^2
        }{
        \sum_{i=1}^{N_r}|p_{s,i}|^2
        \sum_{i=1}^{N_r}|p_{r,i}|^2
        },

    where :math:`p_{s,i}` and :math:`p_{r,i}` are the complex
    scattered sound pressures of the test sample and reference
    surface at the i-th receiver position, respectively.

    The superscript * denotes complex conjugation.

    The coefficient ranges from zero to one. A value of zero
    indicates proportional complex reflection directivities,
    whereas a value of one indicates orthogonal complex
    reflection directivities.

    The calculation assumes equally weighted receiver positions.
    For hemispherical measurements, this corresponds to
    equal-solid-angle sampling.

    Both magnitude and phase information must be preserved
    in the input pressure data.

    The coefficient is undefined when either pressure vector
    has zero energy. In this case, NaN is returned.

    The angle of incidence is implicit in the input reflection
    directivities. The calculation must be repeated for each
    angle of incidence of interest.

    References
    ----------
    .. [1] E. Mommertz, "Determination of scattering coefficients
           from the reflection directivity of architectural
           surfaces," Applied Acoustics, 60, 201-218, 2000.

    See Also
    --------
    diffusion_coef_equiang
    diffusion_coef_gauss
    diffusion_coef_norm
    """
    n_freq = len(frequency)
    scatt_coeff = np.zeros(n_freq)
    for jf in range(n_freq):
        sum_mod2_sample = np.sum(np.abs(p_sample[:, jf])**2)
        sum_mod2_ref = np.sum(np.abs(p_ref[:, jf])**2)
        sum_corr = np.abs(np.sum(p_sample[:, jf]*np.conj(p_ref[:, jf])))**2
        scatt_coeff[jf] = 1-sum_corr/(sum_mod2_sample * sum_mod2_ref)
    return scatt_coeff
  
def MPM(samp, L, Ts, tol):
    r"""
    Approximate sampled data by a series of complex exponentials
    using the Matrix Pencil Method (MPM).

    The method estimates the complex amplitudes and exponential
    coefficients from uniformly sampled data using a truncated
    singular value decomposition of a Hankel matrix.

    Parameters
    ----------
    samp : array_like
        Real or complex uniformly spaced samples of the variable
        of interest, with shape (M,).
    L : int
        Pencil parameter, defining the dimensions of the Hankel
        matrix. A typical choice is L = M // 2 - 1.
    Ts : float
        Sampling interval of the independent variable.
        Must be positive.
    tol : float
        Relative tolerance for singular value truncation.
        Determines the number of complex exponentials retained
        in the approximation.

    Returns
    -------
    An : numpy.ndarray
        Complex amplitudes of the exponential expansion,
        with shape (N,).
    Bn : numpy.ndarray
        Complex exponential coefficients, with shape (N,).
        Their units are the inverse of the units of the
        sampling interval Ts.

    Notes
    -----
    The sampled data are approximated by a series of complex
    exponentials of the form

    .. math::

        s[m] \approx \sum_{n=1}^{N} A_n
        \exp(B_n m T_s),

    where :math:`m = 0, \ldots, M-1` and :math:`N` is the
    number of retained exponential terms.

    The samples are arranged in a Hankel matrix of shape
    (M-L, L+1). Singular value decomposition (SVD) is used
    to determine the dominant components of the sampled data.

    The signal poles are obtained from the eigenvalue problem

    .. math::

        z_n = \mathrm{eig}
        \left(\mathbf{Y}_1^\dagger \mathbf{Y}_2\right),

    where :math:`\dagger` denotes the Moore-Penrose
    pseudoinverse and the matrices :math:`\mathbf{Y}_1`
    and :math:`\mathbf{Y}_2` are constructed from the
    truncated SVD.

    The exponential coefficients are then calculated as

    .. math::

        B_n = \frac{\ln(z_n)}{T_s}.

    The amplitudes :math:`A_n` are obtained by solving
    a Vandermonde system in the least-squares sense.

    The present implementation follows the formulation
    described by Eser et al. [Eser2021]_ in the context
    of the direct discrete complex image method (DCIM).

    References
    ----------
    .. [Eser2021] M. Eser, C. Gurbuz, E. Brandao and S. Marburg,
       "Direct discrete complex image method for sound field
       evaluation above a non-locally reacting layer,"
       Journal of the Acoustical Society of America,
       vol. 150, no. 5, pp. 3509-3520, 2021.
       https://doi.org/10.1121/10.0007065
    """
    Y = scipy.linalg.hankel(samp)[: len(samp) - L, : L + 1]  # full Hankel matrix
    U, s, Vh = np.linalg.svd(Y)  # singular value decomposition (SVD) of Hankel matrix
    indx = np.where(s < s.max() * tol)[0][
        0
    ]  # truncation of SVD given prescribed threshold tol
    Vpr = Vh.conj().T[:, :indx]  # V^f in Eser, 2021

    V1pr = Vpr[:-1, :]  # V_1^fH in Eser, 2021
    V2pr = Vpr[1:, :]  # V_2^fH in Eser, 2021
    spr = np.zeros((np.shape(U)[0], np.shape(V1pr)[-1]))  # Sigma^f in Eser, 2021
    np.fill_diagonal(spr, s[:indx])
    Y1 = (U.dot(spr)).dot(V1pr.conj().T)
    Y2 = (U.dot(spr)).dot(V2pr.conj().T)
    # Old imp.
    #poles = scipy.linalg.eigvals(
    #    np.dot(scipy.linalg.pinv(Y1), Y2))  # Eq. (15) in Eser, 2021
    # poles = poles[pole_indices[:indx]]
    # 2nd option
    #poles = scipy.linalg.eigvals(
    #    np.dot(scipy.linalg.pinv(Y1), Y2))  # Eq. (15) in Eser, 2021
    #pole_indices = np.argsort(np.abs(poles))[::-1]
    #poles = poles[pole_indices[:indx]]
    # 3rd option
    Vpr = Vh.conj().T[:, :indx]
    V1pr = Vpr[:-1, :]
    V2pr = Vpr[1:, :]
    poles = scipy.linalg.eigvals(
        V2pr.conj().T @ scipy.linalg.pinv(V1pr.conj().T))

    Bn = np.log(poles[:]) / Ts  # Eq. (16) in Eser, 2021
    Vrhs = np.array((samp))  # right hand side of Eq. (17) in Eser, 2021
    Van = np.vstack(
        [poles ** (i) for i in range(np.shape(samp)[0])]
    )  # Vandermonde matrix in Eq. (17) in Eser, 2021
    # calculate An from least-squares Vandermonde system
    An = np.linalg.lstsq(Van, Vrhs, rcond=None)[0]  # Solution of Eq. (17) in Eser, 2021
    return An, Bn  # output of sought coeffcients of the series of exponentials
    
def _cart2sph0(x,y,z):
    """
    this function is used to convert from cartesian to spherical coordinates
    Inputs:
        x, y, z - cartesian coordinates over the sphere
    """
    ## Same as Matlab
    phi = np.arctan2(y,x) # azimuth
    theta = np.arctan2(z, np.sqrt(x**2 + y**2)) # elevation
    r = np.sqrt(x**2 + y**2 + z**2)
    return r, theta, phi

def _third_octave_avg0(freq, data, magnitude = True):
    """ Averaging over 1/3 octave bands
    """
    
    # Get 1/3 octave frequencies
    fcentre, flower, fupper = third_octave_freqs(freq)
    # Choose transformation
    if magnitude:
        data = np.abs(data)
        data_oct = np.zeros((data.shape[0], len(fcentre)))
    else:
        data_oct = np.zeros((data.shape[0], len(fcentre)), dtype = complex)
    
    # Loop over each freq band and average
    for jfc, fc in enumerate(fcentre):
        # find indexes belonging to the frequency band in question
        id_f = np.where(np.logical_and(freq >= flower[jfc], freq <= fupper[jfc]))
        #print('f_c  = {} Hz, f_low  = {} Hz, f_up  = {} Hz'.format(fc, flower[jfc], fupper[jfc]))
        data_oct[:, jfc] = np.mean(data[:, id_f[0]], axis = 1)
    return data_oct, fcentre, flower, fupper