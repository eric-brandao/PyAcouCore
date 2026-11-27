"""
Receiver geometries and spatial discretization for acoustics.

This module provides tools for generating and manipulating
receiver configurations used in acoustic measurements,
numerical simulations and sound field reconstruction.

It includes regular and irregular spatial discretizations,
geometrical transformations, surface meshing and visualization
of receiver configurations.
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy
from pathlib import Path
from .rayinidir import RayInitialDirections
from pyacoucore.utils import sph2cart, cart2sph, save, load
from pyacoucore.plotting import plot_coords, plot_mesh

#from collections import defaultdict
#from mpl_toolkits.mplot3d.art3d import Poly3DCollection
#from mpl_toolkits.mplot3d import Axes3D
#import toml
#from controlsair import load_cfg, sph2cart, cart2sph

# import utils_insitu as ut_is
# from utils_insitu import save, load
#import utils_insitu
 # utils_insitu.load

class Receiver:
    """
    Generate and manipulate spatial receiver configurations
    for acoustic applications.

    The Receiver class defines spatial coordinates for acoustic
    measurements, numerical simulations and sound field
    reconstruction. These coordinates represent positions at
    which acoustic quantities, such as sound pressure and
    particle velocity, can be measured, computed or reconstructed.

    The class provides methods for generating regular and
    irregular receiver arrays with different geometries,
    including linear, planar, volumetric, circular, spherical
    and hemispherical configurations.

    Geometrical operations, such as translation, rotation,
    coordinate rounding and spatial truncation, are also
    available. For selected geometries, surface meshing and
    associated geometrical properties are provided, primarily
    for spatial data visualization and post-processing.

    Parameters
    ----------
    coord : array_like, optional
        Cartesian coordinates (x, y, z) of the initial receiver,
        in m, with shape (3,).
        Default is [0.0, 0.0, 0.01].

    Attributes
    ----------
    coord : numpy.ndarray
        Cartesian coordinates of the receiver positions, in m,
        with shape (Nr, 3), where Nr is the number of receivers.
        Each row contains the x, y and z coordinates of a
        receiver.
    connectivities : numpy.ndarray
        Triangular mesh connectivity, with shape (Nt, 3),
        where Nt is the number of triangles. Each row contains
        the indices of the three receiver positions defining
        a triangle. Available for selected receiver geometries.
    normals : numpy.ndarray
        Normal vectors associated with the triangular mesh,
        with shape (Nt, 3). Available after computing the
        triangle normals.
    triangle_areas : numpy.ndarray
        Areas of the individual mesh triangles, in m^2,
        with shape (Nt,). Available after computing the
        triangle areas.
    triangle_angles : numpy.ndarray
        Internal angles of the individual mesh triangles,
        with shape (Nt, 3). Available after computing the
        triangle angles.

    Raises
    ------
    ValueError
        If coord cannot be converted to numerical values,
        does not have shape (3,), or contains non-finite
        coordinates.

    Notes
    -----
    The class is initialized with a single receiver position.
    Array generation methods generally modify the instance
    in place by replacing the receiver coordinates stored
    in coord.

    All Cartesian coordinates are expressed in meters.

    When spherical coordinates are used, the azimuth angle
    phi is measured from the positive x-axis towards the
    positive y-axis, and the elevation angle theta is measured
    from the xy-plane.

    Additional attributes may be created depending on the
    receiver geometry and the operations performed.

    The class describes the spatial geometry of receiver
    configurations and does not perform acoustic measurements,
    simulations or sound field reconstruction itself.

    Examples
    --------
    Instantiate a single receiver:

    >>> from pyacoucore import Receiver
    >>> rec = Receiver(coord=[0.0, 0.0, 0.01])

    Generate a pair of vertically separated receivers:

    >>> rec.double_rec(z_dist=0.01)

    Generate a regular planar receiver array:

    >>> rec.planar_array(x_len=0.5, n_x=11,
    ...                  y_len=0.5, n_y=11, zr=0.1)
    >>> rec.coord.shape
    (121, 3)

    Visualize the receiver configuration:

    >>> rec.plot_array()

    Generate a hemispherical receiver array:

    >>> rec.hemispherical_array(radius=1.0,
    ...                         n_rec_target=642)

    See Also
    --------
    Source
    """

    def __init__(self, coord=[0.0, 0.0, 0.01]):
        """Initialize a single receiver at a Cartesian position."""

        coord = np.asarray(coord, dtype=np.float32)

        if coord.shape != (3,):
            raise ValueError("coord must contain three Cartesian coordinates (x, y, z).")

        if not np.all(np.isfinite(coord)):
            raise ValueError("Receiver coordinates must be finite.")

        self.coord = coord.reshape(1, 3)

    def double_rec(self, z_dist = 0.01):
        """
        Generate a pair of receivers aligned along the z-axis.

        The receiver positions share the same x and y coordinates
        and are separated by a prescribed distance along the z-axis.

        This configuration is particularly useful for two-microphone
        measurements, acoustic impedance estimation and the
        approximation of spatial pressure gradients.

        Parameters
        ----------
        z_dist : float
            Distance between the two receivers along the z-axis,
            in m. Must be finite and strictly positive.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If z_dist is not finite or is not strictly positive.

        Notes
        -----
        The method updates the receiver coordinates stored in
        ``self.coord`` in place. The resulting coordinate array
        has shape (2, 3).

        Examples
        --------
        Generate two receivers separated by 10 mm:

        >>> rec = Receiver(coord=[0.0, 0.0, 0.01])
        >>> rec.double_rec(z_dist=0.01)
        >>> rec.plot_array()
        """
        if not np.isscalar(z_dist) or not np.isfinite(z_dist) or z_dist <= 0:
            raise ValueError("z_dist must be a finite positive scalar.")
        self.coord = np.append(self.coord, [self.coord[0,0], self.coord[0,1], self.coord[0,2]+z_dist])
        self.coord = np.reshape(self.coord, (2,3))

    def line_array(self, line_len=1.0, step=0.1, axis='z',
               start_at=0, zr=0.1):
        """
        Generate a regularly spaced linear receiver array.

        The receivers are distributed along one of the Cartesian
        axes with a prescribed spatial sampling interval.

        Parameters
        ----------
        line_len : float, default=1.0
            Nominal length of the linear array, in m.
        step : float, default=0.1
            Spacing between consecutive receivers, in m.
        axis : {'x', 'y', 'z'}, default='z'
            Cartesian axis along which the array is generated.
        start_at : float, default=0
            Initial position along the selected axis, in m,
            before applying the vertical offset.
        zr : float, default=0.1
            Additional displacement along the z-axis, in m.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If line_len or step is not finite and positive,
            if axis is invalid, or if the spatial offsets
            are not finite.

        Notes
        -----
        The method replaces ``self.coord`` with an array of
        shape (Nr, 3), where Nr is the number of receivers.

        The receiver spacing is stored in ``self.ax``.

        The coordinates are generated using ``numpy.arange``.
        The last receiver may extend beyond the nominal array
        length if line_len is not an integer multiple of step
        or due to floating-point arithmetic.

        When axis is 'z', the initial receiver is located at
        z = start_at + zr.

        Examples
        --------
        Generate a horizontal line array along the x-axis,
        with a length of 1 m and a spacing of 0.1 m:

        >>> rec = Receiver()
        >>> rec.line_array(line_len=1.0, step=0.1,
        ...                axis='x', start_at=0, zr=0.1)
        >>> rec.plot_array()

        See Also
        --------
        double_line_array
        planar_array
        translate_array
        """
        if not np.isfinite(line_len) or line_len <= 0:
            raise ValueError("line_len must be finite and positive.")

        if not np.isfinite(step) or step <= 0:
            raise ValueError("step must be finite and positive.")

        if axis not in ('x', 'y', 'z'):
            raise ValueError("axis must be 'x', 'y' or 'z'.")

        if not np.isfinite(start_at) or not np.isfinite(zr):
            raise ValueError("start_at and zr must be finite.")

        line = np.arange(start=0, stop=line_len+step, step=step)
        self.ax = step
        self.coord = np.zeros((len(line), 3))

        if axis == 'x':
            self.coord[:, 0] = line
        elif axis == 'y':
            self.coord[:, 1] = line
        elif axis == 'z':
            self.coord[:, 2] = line

        self.translate_array(axis=axis, delta=start_at)
        self.translate_array(axis='z', delta=zr)
            
    def double_line_array(self, line_len=1.0, step=0.1, axis='z',
                      start_at=0, zr=0.1, dz=0.1):
        """
        Generate two regularly spaced linear receiver arrays.

        The second line array is obtained by displacing the
        first line array along the z-axis by a prescribed
        distance.

        This configuration is useful for spatial sampling
        at two different heights, particularly in near-field
        acoustic measurements and sound field reconstruction.

        Parameters
        ----------
        line_len : float, default=1.0
            Nominal length of each linear array, in m.
        step : float, default=0.1
            Spacing between consecutive receivers along
            each line, in m.
        axis : {'x', 'y', 'z'}, default='z'
            Cartesian axis along which the lines are generated.
        start_at : float, default=0
            Initial position along the selected axis, in m,
            before applying the vertical offset.
        zr : float, default=0.1
            Vertical offset of the first line array, in m.
        dz : float, default=0.1
            Vertical displacement between the first and
            second line arrays, in m.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If dz is not finite and positive, or if any of
            the parameters passed to line_array are invalid.

        Notes
        -----
        The method replaces ``self.coord`` with an array of
        shape (2 * Nr, 3), where Nr is the number of receivers
        in each individual line.

        The first Nr rows contain the coordinates of the
        first line, and the remaining Nr rows contain the
        coordinates of the second line.

        The receiver spacing is stored in ``self.ax``.

        For axis equal to 'x' or 'y', the two lines are
        parallel and located at z = zr and z = zr + dz.

        For axis equal to 'z', the two lines are collinear
        and may contain overlapping receiver positions.

        Examples
        --------
        Generate two horizontal line arrays along the x-axis,
        separated vertically by 20 mm:

        >>> rec = Receiver()
        >>> rec.double_line_array(line_len=1.0, step=0.1,
        ...                       axis='x', start_at=0,
        ...                       zr=0.1, dz=0.02)
        >>> rec.plot_array()

        See Also
        --------
        line_array
        double_planar_array
        """
        if not np.isfinite(dz) or dz <= 0:
            raise ValueError("dz must be finite and positive.")

        # Generate the first line array
        rec1 = Receiver()
        rec1.line_array(line_len=line_len, step=step, axis=axis,
                        start_at=start_at, zr=zr)

        # Initialize the coordinate array
        coord_2line = np.zeros((int(2*rec1.coord.shape[0]),
                                rec1.coord.shape[1]))

        # Generate the second line array
        rec2 = Receiver()
        rec2.line_array(line_len=line_len, step=step, axis=axis,
                        start_at=start_at, zr=zr+dz)

        # Store the coordinates of both lines
        coord_2line[:int(rec1.coord.shape[0]), :] = rec1.coord
        coord_2line[int(rec1.coord.shape[0]):, :] = rec2.coord

        self.ax = step
        self.coord = coord_2line

    def planar_array(self, x_len=1.0, n_x=10,
                 y_len=1.0, n_y=10, zr=0.1):
        r"""
        Generate a regular planar receiver array in the xy-plane.

        The receivers are distributed over a rectangular aperture
        with uniform spatial sampling along the x and y axes.
        All receivers share the same z-coordinate.

        Parameters
        ----------
        x_len : float, default=1.0
            Aperture length along the x-axis, in m.
        n_x : int, default=10
            Number of receiver positions along the x-axis.
        y_len : float, default=1.0
            Aperture length along the y-axis, in m.
        n_y : int, default=10
            Number of receiver positions along the y-axis.
        zr : float, default=0.1
            Constant z-coordinate of the receiver plane, in m.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the aperture lengths are not finite and positive,
            if n_x or n_y is not an integer greater than or
            equal to two, or if zr is not finite.

        Notes
        -----
        The receiver coordinates span the intervals

        .. math::

            x \in [-L_x/2, L_x/2],

            y \in [-L_y/2, L_y/2],

            z = z_r,

        where :math:`L_x` and :math:`L_y` are the aperture
        lengths along the x and y axes, respectively.

        The actual spatial sampling intervals are

        .. math::

            \Delta x = \frac{L_x}{n_x-1},

            \Delta y = \frac{L_y}{n_y-1}.

        The method replaces ``self.coord`` with an array of
        shape (n_x * n_y, 3).

        The aperture lengths are stored in ``self.x_len``
        and ``self.y_len``.

        The nominal spacing parameters ``self.ax`` and
        ``self.ay`` are stored as x_len/n_x and y_len/n_y,
        respectively.

        Examples
        --------
        Generate a rectangular planar array with 110 receivers
        at a height of 0.1 m:

        >>> rec = Receiver()
        >>> rec.planar_array(x_len=0.65, n_x=11,
        ...                  y_len=0.57, n_y=10, zr=0.1)
        >>> rec.coord.shape
        (110, 3)

        >>> rec.plot_array()

        See Also
        --------
        planar_array_xz
        double_planar_array
        random_planar_array
        """
        # Validate input parameters
        if not np.isfinite(x_len) or x_len <= 0:
            raise ValueError("x_len must be finite and positive.")

        if not np.isfinite(y_len) or y_len <= 0:
            raise ValueError("y_len must be finite and positive.")

        if not isinstance(n_x, (int, np.integer)) or n_x < 2:
            raise ValueError("n_x must be an integer >= 2.")

        if not isinstance(n_y, (int, np.integer)) or n_y < 2:
            raise ValueError("n_y must be an integer >= 2.")

        if not np.isfinite(zr):
            raise ValueError("zr must be finite.")

        # Aperture dimensions
        self.x_len = x_len
        self.y_len = y_len

        # Nominal spacing parameters
        self.ax = self.x_len/(n_x-1)
        self.ay = self.y_len/(n_y-1)

        # Coordinates along each axis
        xc = np.linspace(-x_len/2, x_len/2, n_x)
        yc = np.linspace(-y_len/2, y_len/2, n_y)

        # Generate the spatial grid
        xv, yv = np.meshgrid(xc, yc)

        # Store receiver coordinates
        self.coord = np.zeros((n_x*n_y, 3))
        self.coord[:, 0] = xv.flatten()
        self.coord[:, 1] = yv.flatten()
        self.coord[:, 2] = zr
        
    def planar_array_xz(self, x_len=1.0, n_x=10,
                    z_len=1.0, n_z=10, zr=0, yr=0.0):
        r"""
        Generate a regular planar receiver array in the xz-plane.

        The receivers are distributed over a rectangular aperture
        with uniform spatial sampling along the x and z axes.
        All receivers share the same y-coordinate.

        This configuration is particularly useful for visualizing
        and reconstructing vertical cross-sections of sound fields.

        Parameters
        ----------
        x_len : float, default=1.0
            Aperture length along the x-axis, in m.
        n_x : int, default=10
            Number of receiver positions along the x-axis.
        z_len : float, default=1.0
            Final z-coordinate of the receiver array, in m.
        n_z : int, default=10
            Number of receiver positions along the z-axis.
        zr : float, default=0
            Initial z-coordinate of the receiver array, in m.
        yr : float, default=0.0
            Constant y-coordinate of the receiver plane, in m.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If x_len is not finite and positive, if n_x or
            n_z is not an integer greater than or equal to two,
            if the spatial coordinates are not finite, or if
            z_len is not greater than zr.

        Notes
        -----
        The receiver coordinates span the intervals

        .. math::

            x \in [-L_x/2, L_x/2],

            y = y_r,

            z \in [z_r, z_{\mathrm{len}}].

        The spatial sampling intervals are

        .. math::

            \Delta x = \frac{L_x}{n_x-1},

            \Delta z = \frac{z_{\mathrm{len}}-z_r}{n_z-1}.

        The method replaces ``self.coord`` with an array of
        shape (n_x * n_z, 3).

        The two-dimensional coordinate grids are stored in
        ``self.x_grid`` and ``self.z_grid``, both with shape
        (n_z, n_x). These grids can be used for spatial data
        visualization.

        Examples
        --------
        Generate a vertical receiver array at y = -0.1 m,
        extending from z = 0.1 m to z = 0.5 m:

        >>> rec = Receiver()
        >>> rec.planar_array_xz(x_len=0.5, n_x=20,
        ...                     z_len=0.5, n_z=15,
        ...                     zr=0.1, yr=-0.1)
        >>> rec.coord.shape
        (300, 3)

        >>> rec.plot_array()

        See Also
        --------
        planar_array
        brick_array
        """
        # Validate input parameters
        if not np.isfinite(x_len) or x_len <= 0:
            raise ValueError("x_len must be finite and positive.")

        if not isinstance(n_x, (int, np.integer)) or n_x < 2:
            raise ValueError("n_x must be an integer >= 2.")

        if not isinstance(n_z, (int, np.integer)) or n_z < 2:
            raise ValueError("n_z must be an integer >= 2.")

        if not np.all(np.isfinite([zr, yr, z_len])):
            raise ValueError("zr, yr and z_len must be finite.")

        if z_len <= zr:
            raise ValueError("z_len must be greater than zr.")

        # Coordinates along each axis
        xc = np.linspace(-x_len/2, x_len/2, n_x)
        zc = np.linspace(zr, z_len, n_z)

        # Generate and store the spatial grid
        self.x_grid, self.z_grid = np.meshgrid(xc, zc)

        # Store receiver coordinates
        self.coord = np.zeros((n_x*n_z, 3), dtype=np.float32)
        self.coord[:, 0] = self.x_grid.flatten()
        self.coord[:, 1] = yr
        self.coord[:, 2] = self.z_grid.flatten()
    
    def random_planar_array(self, x_len=0.8, y_len=0.6,
                            zr=0.1, nx=10, ny=10,
                            delta_xy=None, seed=0):
        r"""
        Generate an irregular planar receiver array using
        stratified random sampling.

        The rectangular aperture is subdivided into smaller
        rectangular cells. One receiver is randomly positioned
        within each cell, providing irregular spatial sampling
        while maintaining spatial coverage of the aperture.

        This configuration is useful for acoustic measurements,
        numerical simulations and inverse problems involving
        irregular spatial sampling.

        Parameters
        ----------
        x_len : float, default=0.8
            Aperture length along the x-axis, in m.
        y_len : float, default=0.6
            Aperture length along the y-axis, in m.
        zr : float, default=0.1
            Constant z-coordinate of the receiver plane, in m.
        nx : int, default=10
            Number of rectangular cells along the x-axis.
            Used when delta_xy is None.
        ny : int, default=10
            Number of rectangular cells along the y-axis.
            Used when delta_xy is None.
        delta_xy : float or None, default=None
            Characteristic spatial sampling distance, in m,
            used to determine the subdivision of the aperture.
            If specified, nx and ny are ignored.
        seed : int, default=0
            Seed of the random number generator, allowing
            reproducible receiver configurations.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the aperture lengths are not finite and positive,
            if zr is not finite, if nx or ny is not a positive
            integer when delta_xy is None, or if delta_xy is
            specified but is not finite and positive.

        Notes
        -----
        The receiver coordinates are distributed within the
        rectangular aperture defined by

        .. math::

            x \in [-L_x/2, L_x/2],

            y \in [-L_y/2, L_y/2],

            z = z_r.

        When delta_xy is None, the aperture is subdivided into
        nx * ny cells, with dimensions

        .. math::

            \Delta x = \frac{L_x}{n_x},

            \Delta y = \frac{L_y}{n_y}.

        When delta_xy is specified, the subdivision is
        determined using the characteristic length

        .. math::

            h = \frac{\mathrm{delta\_xy}}{\sqrt{2}}.

        The number of cells is then determined by the
        aperture dimensions and the resulting subdivision.

        Although the stratified sampling strategy promotes
        spatial coverage, it does not guarantee a minimum
        distance between neighboring receivers.

        The method replaces ``self.coord`` with an array of
        shape (Nr, 3), where Nr is the resulting number
        of receivers.

        The aperture dimensions are stored in ``self.x_len``
        and ``self.y_len``. The nominal spatial sampling
        parameters are stored in ``self.ax`` and ``self.ay``.

        Examples
        --------
        Generate an irregular planar array with 100 receivers:

        >>> rec = Receiver()
        >>> rec.random_planar_array(x_len=0.8, y_len=0.6,
        ...                         zr=0.1, nx=10, ny=10,
        ...                         seed=0)
        >>> rec.coord.shape
        (100, 3)

        Generate an irregular planar array using a prescribed
        characteristic sampling distance:

        >>> rec.random_planar_array(x_len=0.8, y_len=0.6,
        ...                         delta_xy=0.05, seed=0,
        ...                         plot=True)

        See Also
        --------
        planar_array
        random_3d_array
        random_3d_array_2
        """
        # Validate aperture dimensions
        if not np.isfinite(x_len) or x_len <= 0:
            raise ValueError("x_len must be finite and positive.")

        if not np.isfinite(y_len) or y_len <= 0:
            raise ValueError("y_len must be finite and positive.")

        if not np.isfinite(zr):
            raise ValueError("zr must be finite.")

        # Validate spatial discretization parameters
        if delta_xy is None:
            if not isinstance(nx, (int, np.integer)) or nx < 1:
                raise ValueError("nx must be a positive integer.")

            if not isinstance(ny, (int, np.integer)) or ny < 1:
                raise ValueError("ny must be a positive integer.")

        else:
            if not np.isfinite(delta_xy) or delta_xy <= 0:
                raise ValueError("delta_xy must be finite and positive.")
        # size of the array in x and y directions
        self.x_len = x_len
        self.y_len = y_len
                
        if delta_xy is None:
            number_pts_line = np.array([nx+1, ny+1])
            # spacing between the microphones in x and y directions
            self.ax = x_len/nx
            self.ay = y_len/ny
        else:
            delta_diagonal = delta_xy / np.sqrt(2) # the diagonal of each cube
            number_pts_line = np.ceil(np.array([self.x_len/delta_diagonal, 
                                        self.y_len/delta_diagonal]))
            # spacing between the microphones in x and y directions
            self.ax = delta_xy
            self.ay = delta_xy
        
        id_num_lesseq_than_1 = np.where(number_pts_line<=1)[0]
        number_pts_line[id_num_lesseq_than_1] = 2
        # lines x, y, z - vertices
        line_x = np.linspace(-self.x_len/2, self.x_len/2, int(number_pts_line[0]))
        line_y = np.linspace(-self.y_len/2, self.y_len/2, int(number_pts_line[1]))
        
        # line spacing
        dx = line_x[1]-line_x[0]
        dy = line_y[1]-line_y[0]
                
        # lines x, y, z - centers
        line_x_c = 0.5*(line_x[1:]-line_x[0:-1]) + line_x[0:-1]
        line_y_c = 0.5*(line_y[1:]-line_y[0:-1]) + line_y[0:-1]
        
        # center coordinates
        num_of_sq = int(len(line_x_c)*len(line_y_c))
        center_coord = np.zeros((num_of_sq, 3))
        counter = 0
        for xc in line_x_c:
            for yc in line_y_c:
                center_coord[counter, :] = np.array([xc, yc, zr])
                counter += 1
         
        # define a random point for each cube
        rng = np.random.default_rng(seed)
        self.coord = np.zeros((num_of_sq, 3))
        for sq_id in range(num_of_sq):
            xc = center_coord[sq_id, 0] - dx/2 + dx * rng.random()
            yc = center_coord[sq_id, 1] - dy/2 + dy * rng.random()
            self.coord[sq_id, :] = [xc, yc, zr]

    def double_planar_array(self, x_len=1.0, n_x=8,
                        y_len=1.0, n_y=8,
                        zr=0.01, dz=0.01):
        r"""
        Generate a regular double-layer planar receiver array.

        The receivers are distributed over two identical
        rectangular apertures parallel to the xy-plane,
        separated by a prescribed distance along the z-axis.

        This configuration is particularly useful for acoustic
        measurements and sound field reconstruction methods
        involving spatial sampling at two different heights.

        Parameters
        ----------
        x_len : float, default=1.0
            Aperture length along the x-axis, in m.
        n_x : int, default=8
            Number of receiver positions along the x-axis
            in each layer.
        y_len : float, default=1.0
            Aperture length along the y-axis, in m.
        n_y : int, default=8
            Number of receiver positions along the y-axis
            in each layer.
        zr : float, default=0.01
            Constant z-coordinate of the first receiver
            layer, in m.
        dz : float, default=0.01
            Vertical separation between the two receiver
            layers, in m.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the aperture lengths or layer separation are
            not finite and positive, if n_x or n_y is not
            an integer greater than or equal to two, or
            if zr is not finite.

        Notes
        -----
        Both receiver layers span the spatial intervals

        .. math::

            x \in [-L_x/2, L_x/2],

            y \in [-L_y/2, L_y/2].

        The z-coordinates of the two layers are given by

        .. math::

            z_1 = z_r,

            z_2 = z_r + \Delta z,

        where :math:`\Delta z` is the layer separation.

        The actual spatial sampling intervals within each
        layer are

        .. math::

            \Delta x = \frac{L_x}{n_x-1},

            \Delta y = \frac{L_y}{n_y-1}.

        The method replaces ``self.coord`` with an array of
        shape (2 * n_x * n_y, 3).

        The first n_x * n_y rows contain the coordinates
        of the first layer, while the remaining rows contain
        the coordinates of the second layer.

        Corresponding receivers in the two layers share
        identical x and y coordinates.

        The aperture dimensions are stored in ``self.x_len``
        and ``self.y_len``. The nominal spacing parameters
        ``self.ax`` and ``self.ay`` are stored as x_len/n_x
        and y_len/n_y, respectively.

        Examples
        --------
        Generate a double-layer planar array with 110
        receivers per layer and a layer separation of 30 mm:

        >>> rec = Receiver()
        >>> rec.double_planar_array(x_len=0.65, n_x=11,
        ...                         y_len=0.57, n_y=10,
        ...                         zr=0.015, dz=0.03)
        >>> rec.coord.shape
        (220, 3)

        >>> rec.plot_array()

        See Also
        --------
        planar_array
        double_line_array
        brick_array
        get_micpair_indices
        """
        # Validate aperture dimensions
        if not np.isfinite(x_len) or x_len <= 0:
            raise ValueError("x_len must be finite and positive.")

        if not np.isfinite(y_len) or y_len <= 0:
            raise ValueError("y_len must be finite and positive.")

        # Validate spatial discretization
        if not isinstance(n_x, (int, np.integer)) or n_x < 2:
            raise ValueError("n_x must be an integer >= 2.")

        if not isinstance(n_y, (int, np.integer)) or n_y < 2:
            raise ValueError("n_y must be an integer >= 2.")

        # Validate layer positions
        if not np.isfinite(zr):
            raise ValueError("zr must be finite.")

        if not np.isfinite(dz) or dz <= 0:
            raise ValueError("dz must be finite and positive.")

        # Aperture dimensions
        self.x_len = x_len
        self.y_len = y_len

        # Nominal spacing parameters
        self.ax = self.x_len/(n_x-1)
        self.ay = self.y_len/(n_y-1)

        # Coordinates along each axis
        xc = np.linspace(-x_len/2, x_len/2, n_x)
        yc = np.linspace(-y_len/2, y_len/2, n_y)

        # Generate the spatial grid
        xv, yv = np.meshgrid(xc, yc)

        # Initialize receiver coordinates
        self.coord = np.zeros((2 * n_x * n_y, 3),
                            dtype=np.float32)

        # First receiver layer
        self.coord[0:n_x*n_y, 0] = xv.flatten()
        self.coord[0:n_x*n_y, 1] = yv.flatten()
        self.coord[0:n_x*n_y, 2] = zr

        # Second receiver layer
        self.coord[n_x*n_y:, 0] = xv.flatten()
        self.coord[n_x*n_y:, 1] = yv.flatten()
        self.coord[n_x*n_y:, 2] = zr + dz
         
    def brick_array(self, x_len=1.0, n_x=8,
                    y_len=1.0, n_y=8,
                    z_len=1.0, n_z=8, zr=0.1):
        r"""
        Generate a regular three-dimensional receiver array
        within a rectangular parallelepiped.

        The receivers are distributed with uniform spatial
        sampling along each Cartesian axis.

        This configuration is useful for acoustic measurements,
        numerical simulations and volumetric sound field
        reconstruction.

        Parameters
        ----------
        x_len : float, default=1.0
            Aperture length along the x-axis, in m.
        n_x : int, default=8
            Number of receiver positions along the x-axis.
        y_len : float, default=1.0
            Aperture length along the y-axis, in m.
        n_y : int, default=8
            Number of receiver positions along the y-axis.
        z_len : float, default=1.0
            Aperture length along the z-axis, in m.
        n_z : int, default=8
            Number of receiver positions along the z-axis.
        zr : float, default=0.1
            Minimum z-coordinate of the receiver array, in m.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the aperture lengths are not finite and positive,
            if n_x, n_y or n_z is not an integer greater than
            or equal to two, or if zr is not finite.

        Notes
        -----
        The receiver coordinates span the spatial intervals

        .. math::

            x \in [-L_x/2, L_x/2],

            y \in [-L_y/2, L_y/2],

            z \in [z_r, z_r + L_z].

        The spatial sampling intervals along the three
        Cartesian axes are

        .. math::

            \Delta x = \frac{L_x}{n_x-1},

            \Delta y = \frac{L_y}{n_y-1},

            \Delta z = \frac{L_z}{n_z-1}.

        The total number of receivers is given by

        .. math::

            N_r = n_x n_y n_z.

        The method replaces ``self.coord`` with an array of
        shape (n_x * n_y * n_z, 3).

        The receiver coordinates are ordered such that the
        z-coordinate varies fastest, followed by the
        x-coordinate and then the y-coordinate.

        The horizontal aperture dimensions are stored in
        ``self.x_len`` and ``self.y_len``. The nominal spacing
        parameters ``self.ax`` and ``self.ay`` are stored as
        x_len/n_x and y_len/n_y, respectively.

        Examples
        --------
        Generate a regular volumetric receiver array with
        384 receivers:

        >>> rec = Receiver()
        >>> rec.brick_array(x_len=1.0, n_x=8,
        ...                 y_len=1.0, n_y=8,
        ...                 z_len=0.3, n_z=6, zr=0.1)
        >>> rec.coord.shape
        (384, 3)

        >>> rec.plot_array()

        See Also
        --------
        planar_array
        double_planar_array
        random_3d_array
        random_3d_array_2
        """
        # Validate aperture dimensions
        if not np.isfinite(x_len) or x_len <= 0:
            raise ValueError("x_len must be finite and positive.")

        if not np.isfinite(y_len) or y_len <= 0:
            raise ValueError("y_len must be finite and positive.")

        if not np.isfinite(z_len) or z_len <= 0:
            raise ValueError("z_len must be finite and positive.")

        # Validate spatial discretization
        if not isinstance(n_x, (int, np.integer)) or n_x < 2:
            raise ValueError("n_x must be an integer >= 2.")

        if not isinstance(n_y, (int, np.integer)) or n_y < 2:
            raise ValueError("n_y must be an integer >= 2.")

        if not isinstance(n_z, (int, np.integer)) or n_z < 2:
            raise ValueError("n_z must be an integer >= 2.")

        if not np.isfinite(zr):
            raise ValueError("zr must be finite.")

        # Horizontal aperture dimensions
        self.x_len = x_len
        self.y_len = y_len

        # Nominal spacing parameters
        self.ax = self.x_len/(n_x-1)
        self.ay = self.y_len/(n_y-1)

        # Coordinates along each Cartesian axis
        xc = np.linspace(-x_len/2, x_len/2, n_x)
        yc = np.linspace(-y_len/2, y_len/2, n_y)
        zc = np.linspace(zr, zr+z_len, n_z)

        # Generate the three-dimensional spatial grid
        xv, yv, zv = np.meshgrid(xc, yc, zc)

        # Store receiver coordinates
        self.coord = np.zeros((n_x*n_y*n_z, 3),
                            dtype=np.float32)

        self.coord[:, 0] = xv.flatten()
        self.coord[:, 1] = yv.flatten()
        self.coord[:, 2] = zv.flatten()

    def random_3d_array(self, x_len=1.0, y_len=1.0,
                        z_len=1.0, zr=0.1,
                        n_total=192, seed=0):
        r"""
        Generate an irregular three-dimensional receiver array
        using uniform random sampling.

        The receivers are randomly distributed within a
        rectangular parallelepiped. The total number of
        receivers is prescribed, but their relative distances
        are not controlled.

        This configuration is useful for acoustic measurements,
        numerical simulations and volumetric sound field
        reconstruction involving irregular spatial sampling.

        Parameters
        ----------
        x_len : float, default=1.0
            Aperture length along the x-axis, in m.
        y_len : float, default=1.0
            Aperture length along the y-axis, in m.
        z_len : float, default=1.0
            Aperture length along the z-axis, in m.
        zr : float, default=0.1
            Minimum z-coordinate of the sampling volume, in m.
        n_total : int, default=192
            Total number of receivers within the volume.
        seed : int, default=0
            Seed of the random number generator, allowing
            reproducible receiver configurations.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the aperture lengths are not finite and positive,
            if zr is not finite, or if n_total is not a
            positive integer.

        Notes
        -----
        The receivers are sampled uniformly within the
        spatial domain defined by

        .. math::

            x \in [-L_x/2, L_x/2],

            y \in [-L_y/2, L_y/2],

            z \in [z_r, z_r + L_z].

        The sampling strategy does not guarantee a minimum
        distance between receivers or uniform spatial coverage
        of the volume.

        The method replaces ``self.coord`` with an array of
        shape (n_total, 3).

        The horizontal aperture dimensions are stored in
        ``self.x_len`` and ``self.y_len``.

        The characteristic spatial sampling parameters
        ``self.ax`` and ``self.ay`` are estimated as

        .. math::

            a_x = \frac{L_x}{N_r^{1/3}},

            a_y = \frac{L_y}{N_r^{1/3}},

        where :math:`N_r` is the total number of receivers.
        These parameters do not represent actual distances
        between neighboring receivers.

        Examples
        --------
        Generate an irregular volumetric array containing
        200 receivers:

        >>> rec = Receiver()
        >>> rec.random_3d_array(x_len=0.3, y_len=0.3,
        ...                     z_len=0.25, zr=0.1,
        ...                     n_total=200, seed=0)
        >>> rec.coord.shape
        (200, 3)

        >>> rec.plot_array()

        See Also
        --------
        brick_array
        random_planar_array
        random_3d_array_2
        """
        # Validate aperture dimensions
        if not np.isfinite(x_len) or x_len <= 0:
            raise ValueError("x_len must be finite and positive.")

        if not np.isfinite(y_len) or y_len <= 0:
            raise ValueError("y_len must be finite and positive.")

        if not np.isfinite(z_len) or z_len <= 0:
            raise ValueError("z_len must be finite and positive.")

        if not np.isfinite(zr):
            raise ValueError("zr must be finite.")

        if not isinstance(n_total, (int, np.integer)) or n_total < 1:
            raise ValueError("n_total must be a positive integer.")

        # Horizontal aperture dimensions
        self.x_len = x_len
        self.y_len = y_len

        # Characteristic spatial sampling parameters
        self.ax = self.x_len/(n_total**(1/3))
        self.ay = self.y_len/(n_total**(1/3))

        # Initialize the random number generator
        rng = np.random.default_rng(seed)

        # Randomly sample the receiver coordinates
        xc = -x_len/2 + x_len * rng.random(n_total)
        yc = -y_len/2 + y_len * rng.random(n_total)
        zc = zr + z_len * rng.random(n_total)

        # Store receiver coordinates
        self.coord = np.zeros((n_total, 3), dtype=np.float32)
        self.coord[:, 0] = xc.flatten()
        self.coord[:, 1] = yc.flatten()
        self.coord[:, 2] = zc.flatten()
        
    def random_3d_array_2(self, x_len=0.8, y_len=0.6,
                      z_len=0.25, zr=0.1,
                      nx=10, ny=10, nz=10,
                      delta_xyz=None, seed=0):
        r"""
        Generate an irregular three-dimensional receiver array
        using stratified random sampling.

        The rectangular sampling volume is subdivided into
        smaller rectangular voxels. One receiver is randomly
        positioned within each voxel, providing irregular
        spatial sampling while maintaining spatial coverage
        of the volume.

        This configuration is useful for acoustic measurements,
        numerical simulations and volumetric sound field
        reconstruction involving irregular spatial sampling.

        Parameters
        ----------
        x_len : float, default=0.8
            Aperture length along the x-axis, in m.
        y_len : float, default=0.6
            Aperture length along the y-axis, in m.
        z_len : float, default=0.25
            Aperture length along the z-axis, in m.
        zr : float, default=0.1
            Minimum z-coordinate of the sampling volume, in m.
        nx : int, default=10
            Number of voxels along the x-axis.
            Used when delta_xyz is None.
        ny : int, default=10
            Number of voxels along the y-axis.
            Used when delta_xyz is None.
        nz : int, default=10
            Number of voxels along the z-axis.
            Used when delta_xyz is None.
        delta_xyz : float or None, default=None
            Characteristic spatial sampling distance, in m,
            used to determine the subdivision of the volume.
            If specified, nx, ny and nz are ignored.
        seed : int, default=0
            Seed of the random number generator, allowing
            reproducible receiver configurations.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the aperture lengths are not finite and positive,
            if zr is not finite, if nx, ny or nz is not a
            positive integer when delta_xyz is None, or if
            delta_xyz is specified but is not finite and positive.

        Notes
        -----
        The receivers are distributed within the spatial
        domain defined by

        .. math::

            x \in [-L_x/2, L_x/2],

            y \in [-L_y/2, L_y/2],

            z \in [z_r, z_r + L_z].

        When delta_xyz is None, the volume is subdivided
        into nx * ny * nz rectangular voxels, with dimensions

        .. math::

            \Delta x = \frac{L_x}{n_x},

            \Delta y = \frac{L_y}{n_y},

            \Delta z = \frac{L_z}{n_z}.

        When delta_xyz is specified, the subdivision is
        determined using the characteristic length

        .. math::

            h = \frac{\mathrm{delta\_xyz}}{\sqrt{3}}.

        The number of voxels is then determined by the
        aperture dimensions and the resulting subdivision.

        Although the stratified sampling strategy promotes
        spatial coverage, it does not guarantee a minimum
        distance between neighboring receivers.

        The method replaces ``self.coord`` with an array of
        shape (Nr, 3), where Nr is the resulting number
        of receivers.

        The aperture dimensions are stored in ``self.x_len``,
        ``self.y_len`` and ``self.z_len``. The nominal spatial
        sampling parameters are stored in ``self.ax`` and
        ``self.ay``.

        Examples
        --------
        Generate an irregular volumetric receiver array
        containing 330 receivers:

        >>> rec = Receiver()
        >>> rec.random_3d_array_2(x_len=0.3, y_len=0.3,
        ...                       z_len=0.25, zr=0.1,
        ...                       nx=10, ny=11, nz=3,
        ...                       seed=0)
        >>> rec.coord.shape
        (330, 3)

        Generate an irregular volumetric receiver array
        using a characteristic spatial sampling distance:

        >>> rec.random_3d_array_2(x_len=0.3, y_len=0.3,
        ...                       z_len=0.25, zr=0.1,
        ...                       delta_xyz=0.05, seed=0)
        >>> rec.plot_array()

        See Also
        --------
        brick_array
        random_planar_array
        random_3d_array
        """
        # Validate aperture dimensions
        if not np.isfinite(x_len) or x_len <= 0:
            raise ValueError("x_len must be finite and positive.")

        if not np.isfinite(y_len) or y_len <= 0:
            raise ValueError("y_len must be finite and positive.")

        if not np.isfinite(z_len) or z_len <= 0:
            raise ValueError("z_len must be finite and positive.")

        if not np.isfinite(zr):
            raise ValueError("zr must be finite.")

        # Validate spatial discretization parameters
        if delta_xyz is None:
            if not isinstance(nx, (int, np.integer)) or nx < 1:
                raise ValueError("nx must be a positive integer.")

            if not isinstance(ny, (int, np.integer)) or ny < 1:
                raise ValueError("ny must be a positive integer.")

            if not isinstance(nz, (int, np.integer)) or nz < 1:
                raise ValueError("nz must be a positive integer.")

        else:
            if not np.isfinite(delta_xyz) or delta_xyz <= 0:
                raise ValueError("delta_xyz must be finite and positive.")

        # Aperture dimensions
        self.x_len = x_len
        self.y_len = y_len
        self.z_len = z_len

        # Determine the number of grid vertices along each axis
        if delta_xyz is None:
            number_pts_line = np.array([nx+1, ny+1, nz+1])

            self.ax = x_len/nx
            self.ay = y_len/ny

        else:
            delta_diagonal = delta_xyz / np.sqrt(3)

            number_pts_line = np.ceil(np.array([
                self.x_len/delta_diagonal,
                self.y_len/delta_diagonal,
                self.z_len/delta_diagonal
            ]))

            self.ax = delta_xyz
            self.ay = delta_xyz

        # Ensure at least two grid vertices along each axis
        id_num_lesseq_than_1 = np.where(number_pts_line <= 1)[0]
        number_pts_line[id_num_lesseq_than_1] = 2

        # Grid vertices along each Cartesian axis
        line_x = np.linspace(-self.x_len/2, self.x_len/2,
                            int(number_pts_line[0]))

        line_y = np.linspace(-self.y_len/2, self.y_len/2,
                            int(number_pts_line[1]))

        line_z = np.linspace(zr, self.z_len + zr,
                            int(number_pts_line[2]))

        # Voxel dimensions
        dx = line_x[1] - line_x[0]
        dy = line_y[1] - line_y[0]
        dz = line_z[1] - line_z[0]

        # Voxel centers along each Cartesian axis
        line_x_c = 0.5*(line_x[1:] - line_x[:-1]) + line_x[:-1]
        line_y_c = 0.5*(line_y[1:] - line_y[:-1]) + line_y[:-1]
        line_z_c = 0.5*(line_z[1:] - line_z[:-1]) + line_z[:-1]

        # Compute the voxel center coordinates
        num_of_cubes = int(len(line_x_c) *
                        len(line_y_c) *
                        len(line_z_c))

        center_coord = np.zeros((num_of_cubes, 3))

        counter = 0
        for xc in line_x_c:
            for yc in line_y_c:
                for zc in line_z_c:
                    center_coord[counter, :] = [xc, yc, zc]
                    counter += 1

        # Initialize the random number generator
        rng = np.random.default_rng(seed)

        # Randomly position one receiver within each voxel
        self.coord = np.zeros((num_of_cubes, 3))

        for cube_id in range(num_of_cubes):
            xc = center_coord[cube_id, 0] - dx/2 + dx*rng.random()
            yc = center_coord[cube_id, 1] - dy/2 + dy*rng.random()
            zc = center_coord[cube_id, 2] - dz/2 + dz*rng.random()
            self.coord[cube_id, :] = [xc, yc, zc]
    
    def sunflower_circular_array(self, n_recs=100,
                                radius=1, alpha=2, zr=0.1):
        r"""
        Generate a circular planar receiver array using
        the sunflower sampling algorithm.

        The receivers are distributed over a circular aperture
        using a deterministic sampling strategy based on the
        golden angle. The resulting configuration provides
        approximately uniform spatial coverage without
        imposing a regular Cartesian grid.

        Parameters
        ----------
        n_recs : int, default=100
            Total number of receivers in the circular aperture.
        radius : float, default=1
            Radius of the circular aperture, in m.
        alpha : float, default=2
            Boundary sampling parameter. Larger values allocate
            more receivers to the circumference of the circular
            aperture.
        zr : float, default=0.1
            Constant z-coordinate of the receiver plane, in m.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If n_recs is not a positive integer, if radius
            is not finite and positive, if alpha is not
            finite and non-negative, or if zr is not finite.
        RuntimeError
            If alpha is too large to retain at least one
            receiver in the interior sampling group.

        Notes
        -----
        The angular coordinates are generated using the
        golden angle

        .. math::

            \gamma = \pi(3-\sqrt{5}).

        The azimuthal coordinate of receiver i is given by

        .. math::

            \phi_i = i\gamma,

        where i ranges from 1 to n_recs.

        The number of receivers explicitly allocated to
        the circumference is determined by

        .. math::

            N_b = \mathrm{round}(\alpha\sqrt{N_r}),

        where :math:`N_r` is the total number of receivers.

        The remaining radial coordinates are distributed
        according to a square-root law, promoting approximately
        uniform sampling over the circular area.

        The Cartesian coordinates are obtained from

        .. math::

            x_i = r_i\cos\phi_i,

            y_i = r_i\sin\phi_i,

            z_i = z_r.

        The method replaces ``self.coord`` with an array of
        shape (n_recs, 3).

        The sampling algorithm is deterministic and does
        not require a random number generator.

        Examples
        --------
        Generate a circular planar array with 50 receivers
        and a radius of 0.6 m:

        >>> rec = Receiver()
        >>> rec.sunflower_circular_array(n_recs=50,
        ...                              radius=0.6,
        ...                              alpha=1, zr=0.1)
        >>> rec.coord.shape
        (50, 3)

        >>> rec.plot_array()

        See Also
        --------
        sunflower_circular_array_n
        planar_array
        random_planar_array
        """
        # Validate input parameters
        if not isinstance(n_recs, (int, np.integer)) or n_recs < 1:
            raise ValueError("n_recs must be a positive integer.")

        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be finite and positive.")

        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and non-negative.")

        if not np.isfinite(zr):
            raise ValueError("zr must be finite.")

        # Initialize receiver coordinates
        self.coord = np.zeros((n_recs, 3))

        # Number of receivers in each sampling group
        n_exterior = int(np.round(alpha * np.sqrt(n_recs)))
        n_interior = n_recs - n_exterior

        # Ensure that the interior sampling group is non-empty
        if n_interior < 1:
            raise RuntimeError(
                f"Parameter 'alpha' is too large ({alpha}), all "
                f"points would end-up on the boundary."
            )

        # Generate the angular coordinates using the golden angle
        k_theta = np.pi * (3 - np.sqrt(5))
        angles = np.linspace(k_theta, k_theta * n_recs, n_recs)

        # Generate the radial coordinates
        r_interior = np.sqrt(np.linspace(0, 1, n_interior))
        r_exterior = np.ones((n_exterior,))
        r = radius * np.concatenate((r_interior, r_exterior))

        # Store Cartesian receiver coordinates
        self.coord[:, 0] = r * np.cos(angles)
        self.coord[:, 1] = r * np.sin(angles)
        self.coord[:, 2] = zr
        
    def sunflower_circular_array_n(self, n_recs=100,
                                radius=1, alpha=2, zr=0.1,
                                dist_bet_layers=[0.1, 0.1],
                                rotations=[45, 45]):
        r"""
        Generate a multilayer circular receiver array using
        the sunflower sampling algorithm.

        Each layer consists of a circular planar receiver
        array generated using the sunflower algorithm.
        Subsequent layers can be displaced along the z-axis
        and rotated about the z-axis.

        This configuration is useful for acoustic measurements,
        numerical simulations and sound field reconstruction
        involving irregular spatial sampling at multiple
        heights.

        Parameters
        ----------
        n_recs : int, default=100
            Number of receivers in each circular layer.
        radius : float, default=1
            Radius of each circular aperture, in m.
        alpha : float, default=2
            Boundary sampling parameter of the sunflower
            algorithm.
        zr : float, default=0.1
            Constant z-coordinate of the first receiver
            layer, in m.
        dist_bet_layers : array_like, default=[0.1, 0.1]
            Vertical separation distances between consecutive
            receiver layers, in m. The length of this sequence
            determines the number of additional layers.
        rotations : array_like, default=[45, 45]
            Rotation angles of the additional receiver layers
            about the z-axis, in degrees. Each rotation is
            defined relative to the first layer.
            Must have the same length as dist_bet_layers.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If dist_bet_layers or rotations is not
            one-dimensional, if their lengths differ, if
            the separation distances are not finite and
            positive, if the rotation angles are not finite,
            or if the sunflower array parameters are invalid.
        RuntimeError
            If alpha is too large to retain at least one
            receiver in the interior sampling group.

        Notes
        -----
        The number of receiver layers is given by

        .. math::

            N_L = 1 + N_d,

        where :math:`N_d` is the number of separation distances
        specified in dist_bet_layers.

        The z-coordinate of the first layer is :math:`z_r`.
        The z-coordinate of each subsequent layer is given by

        .. math::

            z_l = z_r + \sum_{j=1}^{l-1}\Delta z_j,

        where :math:`\Delta z_j` is the separation between
        consecutive layers.

        The vertical displacements are cumulative, whereas
        the rotation angles are defined independently
        relative to the first layer.

        Under the row-vector rotation convention adopted
        by this class, positive rotation angles correspond
        to clockwise rotations when viewed from the positive
        z-axis towards the origin.

        The total number of receivers is given by

        .. math::

            N_{\mathrm{total}} = N_L N_r,

        where :math:`N_r` is the number of receivers per layer.

        The method replaces ``self.coord`` with an array of
        shape (n_recs * num_of_layers, 3).

        The receiver coordinates are stored sequentially
        by layer, starting with the first layer.

        Examples
        --------
        Generate three circular receiver layers, each
        containing 50 receivers:

        >>> rec = Receiver()
        >>> rec.sunflower_circular_array_n(
        ...     n_recs=50, radius=0.6, alpha=2, zr=0.1,
        ...     dist_bet_layers=[0.2, 0.4],
        ...     rotations=[30, 30])
        >>> rec.coord.shape
        (150, 3)

        >>> rec.plot_array()

        See Also
        --------
        sunflower_circular_array
        double_planar_array
        rotate_array
        get_rotmtx_z
        """
        # Validate layer separation distances and rotations
        dist_bet_layers = np.asarray(dist_bet_layers, dtype=float)
        rotations = np.asarray(rotations, dtype=float)

        if dist_bet_layers.ndim != 1 or rotations.ndim != 1:
            raise ValueError(
                "dist_bet_layers and rotations must be one-dimensional."
            )

        if len(dist_bet_layers) != len(rotations):
            raise ValueError(
                "dist_bet_layers and rotations must have the same length."
            )

        if not np.all(np.isfinite(dist_bet_layers)) or \
                np.any(dist_bet_layers <= 0):
            raise ValueError(
                "Layer separation distances must be finite and positive."
            )

        if not np.all(np.isfinite(rotations)):
            raise ValueError("Rotation angles must be finite.")

        # Generate the first sunflower receiver layer
        self.sunflower_circular_array(
            n_recs=n_recs, radius=radius, alpha=alpha, zr=zr
        )

        # Store the coordinates of the first layer
        coords_1st_layer = self.coord

        # Initialize the multilayer receiver coordinates
        num_of_layers = len(dist_bet_layers) + 1
        self.coord = np.zeros((n_recs * num_of_layers, 3))
        self.coord[:n_recs, :] = coords_1st_layer

        # Generate the subsequent receiver layers
        delta_z = 0

        for dz_id, dz in enumerate(dist_bet_layers):

            rot_mxt = self.get_rotmtx_z(
                theta_deg=rotations[dz_id]
            )

            coords_nth_layer = coords_1st_layer @ rot_mxt

            self.coord[(dz_id+1)*n_recs:
                    (dz_id+2)*n_recs, :] = coords_nth_layer

            delta_z += dz

            self.coord[(dz_id+1)*n_recs:
                    (dz_id+2)*n_recs, 2] += delta_z
          
    def arc(self, radius=20.0, n_recs=36):
        r"""
        Generate a semicircular receiver array in the xz-plane.

        The receivers are uniformly distributed along an
        arc centered at the origin, with a constant radial
        distance and angular sampling interval.

        This configuration is particularly useful for acoustic
        measurements and numerical simulations involving
        sound directivity, scattering and diffusion.

        Parameters
        ----------
        radius : float, default=20.0
            Radius of the semicircular receiver array, in m.
        n_recs : int, default=36
            Total number of receivers along the arc,
            including both endpoints.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If radius is not finite and positive or if
            n_recs is not an integer greater than or equal
            to two.

        Notes
        -----
        The angular positions of the receivers are uniformly
        distributed over the interval

        .. math::

            \theta \in [0, \pi].

        The Cartesian coordinates are given by

        .. math::

            x_i = R\cos\theta_i,

            y_i = 0,

            z_i = R\sin\theta_i,

        where :math:`R` is the radius of the arc.

        The angular sampling interval is given by

        .. math::

            \Delta\theta = \frac{\pi}{N_r-1},

        where :math:`N_r` is the total number of receivers.

        The corresponding arc-length sampling interval is

        .. math::

            \Delta s = R\Delta\theta.

        The method replaces ``self.coord`` with an array
        of shape (n_recs, 3).

        The receivers are ordered from the positive x-axis
        towards the negative x-axis, passing through the
        upper half of the xz-plane.

        Examples
        --------
        Generate a semicircular receiver array with a
        radius of 5 m and an angular resolution of 5 degrees:

        >>> rec = Receiver()
        >>> rec.arc(radius=5.0, n_recs=37)
        >>> rec.coord.shape
        (37, 3)

        >>> rec.plot_array(x_lim=[-5.5, 5.5],
        ...                y_lim=[-1, 1],
        ...                z_lim=[0, 5.5])

        See Also
        --------
        hemispherical_array
        semigaussian_hemisphere
        rotate_array
        translate_array
        """
        # Validate input parameters
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be finite and positive.")

        if not isinstance(n_recs, (int, np.integer)) or n_recs < 2:
            raise ValueError("n_recs must be an integer >= 2.")

        # Generate angular coordinates
        thetas = np.linspace(0, np.pi, n_recs)

        # Initialize receiver coordinates
        self.coord = np.zeros((n_recs, 3), dtype=np.float32)

        # Convert to Cartesian coordinates
        self.coord[:, 0], self.coord[:, 1], self.coord[:, 2] = \
            sph2cart(radius, thetas, 0)
            
    def tetrahedron(self, radius=1, center=[0, 0, 0]):
        """
        Generate a tetrahedral receiver array.

        The four receivers are positioned at the vertices
        of a regular tetrahedron inscribed in a sphere.

        Parameters
        ----------
        radius : float, default=1
            Radius of the circumscribed sphere, in m.
        center : array_like, shape (3,), optional
            Cartesian coordinates of the center of the
            circumscribed sphere, in m.
            Default is [0, 0, 0].

        Returns
        -------
        None

        Notes
        -----
        The method replaces ``self.coord`` with an array
        of shape (4, 3).

        Only the vertex coordinates are generated.
        Mesh connectivity is not computed.

        Raises
        ------
        ValueError
            If radius is not finite and positive or if center
            does not contain three finite Cartesian coordinates.

        Examples
        --------
        >>> rec = Receiver()
        >>> rec.tetrahedron(radius=0.2, center=[0, 0, 0.2])
        >>> rec.coord.shape
        (4, 3)

        See Also
        --------
        octahedron
        cube
        dodecahedron
        icosahedron
        """
        center = self._validate_platonic_parameters(radius, center)
        ps = PlatonicSampler()
        ps.tetrahedron()
        self.coord = ps.verts*radius + np.array(center)
        
    def octahedron(self, radius=1, center=[0, 0, 0]):
        """
        Generate an octahedral receiver array.

        The six receivers are positioned at the vertices
        of a regular octahedron inscribed in a sphere.
        The receiver positions are aligned with the three
        Cartesian axes relative to the sphere center.

        Parameters
        ----------
        radius : float, default=1
            Radius of the circumscribed sphere, in m.
        center : array_like, shape (3,), optional
            Cartesian coordinates of the center of the
            circumscribed sphere, in m.
            Default is [0, 0, 0].

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If radius is not finite and positive or if center
            does not contain three finite Cartesian coordinates.
                    
        Notes
        -----
        The method replaces ``self.coord`` with an array
        of shape (6, 3).

        Only the vertex coordinates are generated.
        Mesh connectivity is not computed.

        Examples
        --------
        >>> rec = Receiver()
        >>> rec.octahedron(radius=0.2, center=[0, 0, 0.2])
        >>> rec.coord.shape
        (6, 3)

        See Also
        --------
        tetrahedron
        cube
        dodecahedron
        icosahedron
        """
        center = self._validate_platonic_parameters(radius, center)
        ps = PlatonicSampler()
        ps.octahedron()
        self.coord = ps.verts*radius + np.array(center)
    
    def cube(self, radius=1, center=[0, 0, 0]):
        """
        Generate a cubic receiver array.

        The eight receivers are positioned at the vertices
        of a cube inscribed in a sphere. The edges of the
        cube are aligned with the Cartesian axes.

        Parameters
        ----------
        radius : float, default=1
            Radius of the circumscribed sphere, in m.
        center : array_like, shape (3,), optional
            Cartesian coordinates of the center of the
            circumscribed sphere, in m.
            Default is [0, 0, 0].

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If radius is not finite and positive or if center
            does not contain three finite Cartesian coordinates.
                    
        Notes
        -----
        The method replaces ``self.coord`` with an array
        of shape (8, 3).

        Only the vertex coordinates are generated.
        Mesh connectivity is not computed.

        Examples
        --------
        >>> rec = Receiver()
        >>> rec.cube(radius=0.2, center=[0, 0, 0.2])
        >>> rec.coord.shape
        (8, 3)

        See Also
        --------
        tetrahedron
        octahedron
        dodecahedron
        icosahedron
        brick_array
        """
        center = self._validate_platonic_parameters(radius, center)
        ps = PlatonicSampler()
        ps.cube()
        self.coord = ps.verts*radius + np.array(center)
        
    def dodecahedron(self, radius=1, center=[0, 0, 0]):
        """
        Generate a dodecahedral receiver array based on
        face-center sampling.

        The twelve receivers are positioned at the centers
        of the pentagonal faces of a regular dodecahedron.

        This configuration is particularly relevant in
        acoustics, as it corresponds to the spatial
        arrangement of transducers in conventional
        dodecahedral omnidirectional sound sources.

        Parameters
        ----------
        radius : float, default=1
            Radial distance from the center of the solid
            to each receiver, in m.
        center : array_like, shape (3,), optional
            Cartesian coordinates of the center of the
            solid, in m. Default is [0, 0, 0].

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If radius is not finite and positive or if center
            does not contain three finite Cartesian coordinates.
            
        Notes
        -----
        Due to the duality between the dodecahedron and
        the icosahedron, the face-center directions of
        a regular dodecahedron correspond to the vertex
        directions of a regular icosahedron.

        The radius parameter represents the inscribed
        sphere radius of the underlying dodecahedron.

        The method replaces ``self.coord`` with an array
        of shape (12, 3).

        Mesh connectivity is not computed.

        Examples
        --------
        >>> rec = Receiver()
        >>> rec.dodecahedron(radius=0.2, center=[0, 0, 0.2])
        >>> rec.coord.shape
        (12, 3)

        See Also
        --------
        icosahedron
        tetrahedron
        octahedron
        cube
        """
        center = self._validate_platonic_parameters(radius, center)
        ps = PlatonicSampler()
        ps.dodecahedron()
        self.coord = ps.verts*radius + np.array(center)
    
    def icosahedron(self, radius=1, center=[0, 0, 0]):
        """
        Generate an icosahedral receiver array based on
        face-center sampling.

        The twenty receivers are positioned at the centers
        of the triangular faces of a regular icosahedron.

        This configuration provides a symmetric spatial
        sampling arrangement suitable for acoustic
        measurements and simulations.

        Parameters
        ----------
        radius : float, default=1
            Radial distance from the center of the solid
            to each receiver, in m.
        center : array_like, shape (3,), optional
            Cartesian coordinates of the center of the
            solid, in m. Default is [0, 0, 0].

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If radius is not finite and positive or if center
            does not contain three finite Cartesian coordinates.
                    
        Notes
        -----
        Due to the duality between the icosahedron and
        the dodecahedron, the face-center directions of
        a regular icosahedron correspond to the vertex
        directions of a regular dodecahedron.

        The radius parameter represents the inscribed
        sphere radius of the underlying icosahedron.

        The method replaces ``self.coord`` with an array
        of shape (20, 3).

        Mesh connectivity is not computed.

        Examples
        --------
        >>> rec = Receiver()
        >>> rec.icosahedron(radius=0.2, center=[0, 0, 0.2])
        >>> rec.coord.shape
        (20, 3)

        See Also
        --------
        dodecahedron
        tetrahedron
        octahedron
        cube
        """
        center = self._validate_platonic_parameters(radius, center)
        ps = PlatonicSampler()
        ps.icosahedron()
        self.coord = ps.verts*radius + np.array(center)

    @staticmethod
    def _validate_platonic_parameters(radius, center):
        """Validate the radius and center of a Platonic solid."""
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be finite and positive.")

        center = np.asarray(center, dtype=float)

        if center.shape != (3,):
            raise ValueError("center must contain three coordinates.")

        if not np.all(np.isfinite(center)):
            raise ValueError("center coordinates must be finite.")

        return center
        
    def adaptive_spherical_array(self, radius=1, delta_theta_deg=4):
        r"""
        Generate a spherical receiver array using adaptive
        azimuthal sampling.

        The receivers are distributed along rings of constant
        polar angle. The polar angular increment is fixed,
        whereas the number of azimuthal samples along each
        ring varies according to its circumference.

        This sampling strategy provides approximately uniform
        spatial coverage of the spherical surface while
        reducing the concentration of receivers near the poles.

        A triangular surface mesh is also generated for
        visualization and geometrical post-processing.

        Parameters
        ----------
        radius : float, default=1
            Radius of the spherical receiver array, in m.
        delta_theta_deg : float, default=4
            Angular increment between consecutive polar
            sampling angles, in degrees.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If radius is not finite and positive or if
            delta_theta_deg is not finite and within
            the interval (0, 90].

        Notes
        -----
        The polar angle is measured from the positive
        z-axis, ranging from 0 to 180 degrees.

        For each polar sampling angle, the number of
        azimuthal samples is determined by

        .. math::

            N_\phi(\vartheta) =
            \left\lceil 2N_\vartheta
            \sin\vartheta \right\rceil,

        where :math:`N_\vartheta` is the number of polar
        sampling angles and :math:`\vartheta` is the
        polar angle.

        The corresponding azimuthal angular increment is

        .. math::

            \Delta\phi(\vartheta) =
            \frac{2\pi}{N_\phi(\vartheta)}.

        At the poles, a single receiver is generated.

        The polar angle is converted to the elevation
        convention adopted by this package according to

        .. math::

            \theta = \frac{\pi}{2} - \vartheta.

        The sampling strategy provides approximately
        uniform spatial resolution over the spherical
        surface, but does not guarantee equal surface
        areas associated with individual receivers.

        The total number of receivers is determined by
        the prescribed polar angular increment.

        The method updates the following instance attributes:

        - ``coord``: Cartesian receiver coordinates,
            with shape (Nr, 3).
        - ``n_prop``: Number of receivers.
        - ``connectivities``: Triangular mesh connectivity,
            with shape (Nt, 3).
        - ``normals``: Triangle normal vectors.
        - ``triangle_areas``: Areas of the mesh triangles.
        - ``triangle_angles``: Angular separations between
            the position vectors of the triangle vertices.

        The triangular mesh is generated using the convex
        hull of the receiver coordinates.

        Examples
        --------
        Generate a spherical receiver array with a radius
        of 1 m and a polar angular increment of 20 degrees:

        >>> rec = Receiver()
        >>> rec.adaptive_spherical_array(
        ...     radius=1, delta_theta_deg=20)

        Visualize the receiver coordinates:

        >>> rec.plot_array(z_lim=[-1, 1])

        Visualize the corresponding triangular surface mesh:

        >>> rec.plot_array_mesh()

        See Also
        --------
        adaptive_hemispherical_array
        isospherical_array
        hemispherical_array
        compute_normals
        compute_triangle_areas
        compute_all_triangle_angles
        """
        # Validate input parameters
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be finite and positive.")

        if not np.isfinite(delta_theta_deg) or \
                not 0 < delta_theta_deg <= 90:
            raise ValueError(
                "delta_theta_deg must be within (0, 90]."
            )

        # Generate polar sampling angles
        theta_deg = np.arange(
            start=0,
            stop=180 + delta_theta_deg,
            step=delta_theta_deg
        )

        theta_deg = theta_deg[theta_deg <= 180]
        n_theta = len(theta_deg)

        x_list = []
        y_list = []
        z_list = []

        # Generate receivers along rings of constant polar angle
        for the_d in theta_deg:

            n_phi = int(np.ceil(
                2*n_theta*np.sin(np.deg2rad(the_d))
            ))

            if n_phi == 0:
                x, y, z = sph2cart(
                    radius, np.deg2rad(90-the_d), 0
                )

            else:
                d_phi = 360/n_phi

                phi_deg = np.linspace(
                    start=0,
                    stop=360-d_phi,
                    num=n_phi
                )

                theta_d = the_d * np.ones(len(phi_deg))
                radii = radius * np.ones(len(phi_deg))

                x, y, z = sph2cart(
                    radii,
                    np.deg2rad(90-theta_d),
                    np.deg2rad(phi_deg)
                )

            x_list.append(x)
            y_list.append(y)
            z_list.append(z)

        # Assemble Cartesian coordinates
        x_coord = np.hstack(x_list)
        y_coord = np.hstack(y_list)
        z_coord = np.hstack(z_list)

        self.coord = np.zeros((len(x_coord), 3))

        self.coord[:, 0] = x_coord
        self.coord[:, 1] = y_coord
        self.coord[:, 2] = z_coord

        # Remove duplicate coordinates
        self.coord = np.unique(self.coord, axis=0)

        # Generate triangular surface mesh
        tri = scipy.spatial.ConvexHull(self.coord)

        self.connectivities = tri.simplices
        self.n_prop = len(self.coord[:, 0])

        # Compute geometrical properties of the mesh
        self._compute_normals()
        self._correct_normals()
        self._compute_triangle_areas()
        self._compute_all_triangle_angles()

    def adaptive_hemispherical_array(self, radius=1,
                                 delta_theta_deg=4,
                                 use_rotation=True):
        r"""
        Generate a hemispherical receiver array using
        adaptive azimuthal sampling.

        The receivers are obtained from a spherical array
        generated using adaptive ring-based sampling.
        The resulting configuration provides approximately
        uniform spatial coverage of the upper hemisphere.

        This configuration is particularly useful for acoustic
        measurements, numerical simulations and sound field
        reconstruction involving reflection directivity,
        scattering and diffusion.

        A triangular surface mesh is also generated for
        visualization and geometrical post-processing.

        Parameters
        ----------
        radius : float, default=1
            Radius of the hemispherical receiver array, in m.
        delta_theta_deg : float, default=4
            Polar angular increment of the underlying
            spherical sampling grid, in degrees.
        use_rotation : bool, default=True
            Determines the orientation of the underlying
            spherical sampling pattern.

            If False, the hemisphere is obtained by retaining
            the receivers with non-negative z-coordinates.
            The sampling rings remain parallel to the xy-plane.

            If True, the hemisphere is obtained by retaining
            the receivers with non-negative x-coordinates
            and subsequently rotating the array about the
            y-axis by 90 degrees. This produces a sampling
            pattern with a well-defined meridional line
            along the y=0 plane.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If radius is not finite and positive or if
            delta_theta_deg is not finite and within
            the interval (0, 90].

        Notes
        -----
        The receiver coordinates are distributed over the
        upper hemispherical surface defined by

        .. math::

            x^2 + y^2 + z^2 = R^2,

            z \geq 0,

        where :math:`R` is the radius of the hemisphere.

        The sampling strategy is inherited from
        ``adaptive_spherical_array``, in which the number
        of azimuthal samples varies according to the
        circumference of each sampling ring.

        The number of receivers depends on the polar
        angular increment and the selected orientation
        of the spherical sampling pattern.

        The triangular mesh is generated using the convex
        hull of the retained receiver coordinates. Triangles
        whose centroids have non-positive z-coordinates
        are discarded to remove the planar base of the
        hemisphere.

        The method updates the following instance attributes:

        - ``coord``: Cartesian receiver coordinates,
            with shape (Nr, 3).
        - ``n_prop``: Number of receivers.
        - ``connectivities``: Triangular mesh connectivity,
            with shape (Nt, 3).
        - ``normals``: Triangle normal vectors.
        - ``triangle_areas``: Areas of the mesh triangles.
        - ``triangle_angles``: Angular separations between
            the position vectors of the triangle vertices.

        Examples
        --------
        Generate a hemispherical receiver array with a
        radius of 1 m and a polar angular increment of
        8 degrees:

        >>> rec = Receiver()
        >>> rec.adaptive_hemispherical_array(
        ...     radius=1, delta_theta_deg=8,
        ...     use_rotation=True)

        Visualize the receiver coordinates:

        >>> rec.plot_array()

        Visualize the triangular surface mesh:

        >>> rec.plot_array_mesh(z_lim=[0, 1])

        See Also
        --------
        adaptive_spherical_array
        hemispherical_array
        isospherical_array
        arc
        rotate_array
        """
        # Generate the underlying spherical receiver array
        self.adaptive_spherical_array(
            radius=radius,
            delta_theta_deg=delta_theta_deg
        )

        # Select and orient the hemisphere
        if use_rotation:
            self.coord = self.coord[self.coord[:, 0] >= 0]
            self.rotate_array(axis='y', theta_deg=90)
        else:
            self.coord = self.coord[self.coord[:, 2] >= 0]

        # Generate the triangular surface mesh
        tri = scipy.spatial.ConvexHull(self.coord)
        self.connectivities = tri.simplices

        # Retrieve the vertices of each triangle
        v0 = self.coord[self.connectivities[:, 0]]
        v1 = self.coord[self.connectivities[:, 1]]
        v2 = self.coord[self.connectivities[:, 2]]

        # Compute triangle centroids
        centroids = (v0 + v1 + v2) / 3.0

        # Retain triangles with centroids above the xy-plane
        self.connectivities = \
            self.connectivities[centroids[:, 2] > 0]

        # Store the number of receivers
        self.n_prop = len(self.coord[:, 0])

        # Compute geometrical properties of the mesh
        self._compute_normals()
        self._correct_normals()
        self._compute_triangle_areas()
        self._compute_all_triangle_angles()
        
    def isospherical_array(self, radius=1, n_rec_target=32):
        r"""
        Generate a spherical receiver array based on
        icosahedral subdivision.

        The receiver positions are obtained through the
        subdivision of a regular icosahedron and the
        projection of its vertices onto a spherical surface.

        This sampling strategy provides approximately
        uniform spatial coverage of the sphere and is
        particularly useful for acoustic measurements,
        numerical simulations and sound field reconstruction
        involving spherical spatial sampling.

        The triangular mesh connectivity is inherited from
        the subdivided icosahedral mesh, allowing surface
        visualization and geometrical post-processing.

        Parameters
        ----------
        radius : float, default=1
            Radius of the spherical receiver array, in m.
        n_rec_target : int, default=32
            Target number of receivers on the spherical
            surface. The actual number of receivers depends
            on the subdivision level of the icosahedron
            and may exceed the prescribed value.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If radius is not finite and positive or if
            n_rec_target is not a positive integer.

        Notes
        -----
        The receiver coordinates are distributed over the
        spherical surface defined by

        .. math::

            x^2 + y^2 + z^2 = R^2,

        where :math:`R` is the radius of the sphere.

        The sampling directions and triangular mesh
        connectivity are generated by RayInitialDirections.

        Although the resulting spatial distribution is
        approximately uniform, the distances between
        neighboring receivers and the areas of the mesh
        triangles are not necessarily identical.

        The method updates the following instance attributes:

        - ``coord``: Cartesian receiver coordinates,
            with shape (Nr, 3).
        - ``connectivities``: Triangular mesh connectivity,
            with shape (Nt, 3).
        - ``normals``: Triangle normal vectors.
        - ``triangle_areas``: Areas of the mesh triangles.
        - ``triangle_angles``: Angular separations between
            the position vectors of the triangle vertices.

        Examples
        --------
        Generate a spherical receiver array with a radius
        of 1 m and a target of 642 receivers:

        >>> rec = Receiver()
        >>> rec.isospherical_array(radius=1, n_rec_target=642)

        Visualize the receiver coordinates:

        >>> rec.plot_array(z_lim=[-1, 1])

        Visualize the triangular surface mesh:

        >>> rec.plot_array_mesh()

        See Also
        --------
        hemispherical_array
        adaptive_spherical_array
        adaptive_hemispherical_array
        compute_normals
        compute_triangle_areas
        compute_all_triangle_angles
        """
        # Validate input parameters
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be finite and positive.")

        if not isinstance(n_rec_target, (int, np.integer)) or \
                n_rec_target < 1:
            raise ValueError(
                "n_rec_target must be a positive integer."
            )

        # Generate sampling directions and mesh connectivity
        directions = RayInitialDirections()

        directions, n_sph, elements = directions.isotropic_rays(
            Nrays=int(n_rec_target)
        )

        self.coord = np.copy(directions)
        self.connectivities = np.copy(elements)

        # Scale the unit sphere to the prescribed radius
        r, theta, phi = cart2sph(
            self.coord[:, 0],
            self.coord[:, 1],
            self.coord[:, 2]
        )

        r = radius*r

        self.coord[:, 0], self.coord[:, 1], self.coord[:, 2] = \
            sph2cart(r, theta, phi)

        # Compute geometrical properties of the mesh
        self._compute_normals()
        self._correct_normals()
        self._compute_triangle_areas()
        self._compute_all_triangle_angles()           

    def hemispherical_array(self, radius=1, n_rec_target=32):
        r"""
        Generate a hemispherical receiver array based on
        icosahedral subdivision.

        The receiver positions are obtained from a spherical
        sampling grid generated through the subdivision of
        a regular icosahedron. Only receivers with
        non-negative z-coordinates are retained.

        This sampling strategy provides approximately
        uniform spatial coverage of the upper hemisphere
        and is particularly useful for acoustic measurements,
        numerical simulations and sound field reconstruction
        involving reflection directivity, scattering and
        diffusion.

        The triangular mesh connectivity is obtained from
        the original spherical mesh and corrected to account
        for the removal of receivers in the lower hemisphere.

        Parameters
        ----------
        radius : float, default=1
            Radius of the hemispherical receiver array, in m.
        n_rec_target : int, default=32
            Target number of receivers on the complete
            spherical surface before extracting the upper
            hemisphere.

            The actual number of receivers on the sphere
            depends on the subdivision level of the
            icosahedron. The final hemispherical array
            contains approximately half of these receivers,
            including those located on the equator.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If radius is not finite and positive or if
            n_rec_target is not a positive integer.

        Notes
        -----
        The receiver coordinates are distributed over the
        upper hemispherical surface defined by

        .. math::

            x^2 + y^2 + z^2 = R^2,

            z \geq 0,

        where :math:`R` is the radius of the hemisphere.

        The sampling directions and triangular mesh
        connectivity of the complete sphere are generated
        by RayInitialDirections.

        Triangles containing at least one vertex in the
        lower hemisphere are discarded. The remaining
        connectivity indices are updated to refer to the
        retained receiver coordinates.

        The method updates the following instance attributes:

        - ``coord``: Cartesian receiver coordinates,
            with shape (Nr, 3).
        - ``n_prop``: Number of retained receivers.
        - ``connectivities``: Triangular mesh connectivity
            of the hemisphere, with shape (Nt, 3).
        - ``normals``: Triangle normal vectors.
        - ``triangle_areas``: Areas of the mesh triangles.
        - ``triangle_angles``: Angular separations between
            the position vectors of the triangle vertices.

        Additional attributes associated with the original
        spherical sampling grid are also stored:

        - ``pdir_all``: Unit-radius sampling directions
            of the complete sphere.
        - ``connectivities_all``: Triangular mesh
            connectivity of the complete sphere.
        - ``id_dir``: Tuple containing the indices of
            the retained receiver directions.

        Examples
        --------
        Generate a hemispherical receiver array with a
        radius of 1 m from a spherical sampling grid
        with a target of 642 receivers:

        >>> rec = Receiver()
        >>> rec.hemispherical_array(radius=1, n_rec_target=642)

        Visualize the receiver coordinates:

        >>> rec.plot_array()

        Visualize the triangular surface mesh:

        >>> rec.plot_array_mesh(z_lim=[0, 1])

        See Also
        --------
        isospherical_array
        adaptive_spherical_array
        adaptive_hemispherical_array
        connectivity_correction
        arc
        """
        # Validate input parameters
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be finite and positive.")

        if not isinstance(n_rec_target, (int, np.integer)) or \
                n_rec_target < 1:
            raise ValueError(
                "n_rec_target must be a positive integer."
            )

        # Generate sampling directions and mesh connectivity
        directions = RayInitialDirections()

        directions, n_sph, elements = directions.isotropic_rays(
            Nrays=int(n_rec_target)
        )

        # Retain receivers in the upper hemisphere
        id_dir = np.where(directions[:, 2] >= 0)

        self.id_dir = id_dir
        self.coord = directions[id_dir[0], :]
        self.pdir_all = directions
        self.n_prop = len(self.coord[:, 0])

        # Correct the triangular mesh connectivity
        self.connectivities_all = elements
        self._connectivity_correction()

        # Scale the unit hemisphere to the prescribed radius
        r, theta, phi = cart2sph(
            self.coord[:, 0],
            self.coord[:, 1],
            self.coord[:, 2]
        )

        r = radius*r

        self.coord[:, 0], self.coord[:, 1], self.coord[:, 2] = \
            sph2cart(r, theta, phi)

        # Compute geometrical properties of the mesh
        self._compute_normals()
        self._correct_normals()
        self._compute_triangle_areas()
        self._compute_all_triangle_angles()

    def _connectivity_correction(self):
        """
        Correct the triangular mesh connectivity after
        extracting the upper hemisphere from a spherical mesh.

        Triangles containing at least one vertex in the lower
        hemisphere are discarded. The connectivity indices
        of the remaining triangles are updated to refer to
        the retained receiver coordinates.

        Returns
        -------
        None

        Notes
        -----
        This method requires the following instance attributes
        to have been previously defined:

        - ``pdir_all``: Cartesian coordinates of the sampling
            directions of the complete sphere, with shape
            (Nr_all, 3).
        - ``connectivities_all``: Triangular mesh connectivity
            of the complete sphere, with shape (Nt_all, 3).
        - ``id_dir``: Tuple containing the indices of the
            retained receiver directions.
        - ``coord``: Cartesian coordinates of the retained
            receivers, with shape (Nr, 3).

        The connectivity correction consists of two steps:

        1. Discard triangles containing vertices with negative
            z-coordinates.
        2. Map the original vertex indices to the corresponding
            indices in the hemispherical receiver array.

        The method updates the following instance attributes:

        - ``sign_vec``: z-coordinates of the vertices of
            each triangle in the original spherical mesh,
            with shape (3, Nt_all).
        - ``sign_z``: Signs of the corresponding z-coordinates.
        - ``p_rows``: Indices of the retained triangles.
        - ``connectivities``: Corrected triangular mesh
            connectivity, with shape (Nt, 3).

        This method does not modify the receiver coordinates
        or recompute the geometrical properties of the mesh,
        such as triangle normals and areas.

        The removal of triangles crossing the equator may
        leave an incomplete mesh near the hemispherical
        boundary.

        This method is called internally by
        ``hemispherical_array``.

        See Also
        --------
        hemispherical_array
        isospherical_array
        compute_normals
        compute_triangle_areas
        """

        # Identify triangles belonging to the upper hemisphere
        self.sign_vec = np.array([
            self.pdir_all[self.connectivities_all[:, 0], 2],
            self.pdir_all[self.connectivities_all[:, 1], 2],
            self.pdir_all[self.connectivities_all[:, 2], 2]
        ])

        self.sign_z = np.sign(self.sign_vec)

        n_rows = np.sum(self.sign_z.T < 0, axis=1)
        self.p_rows = np.where(n_rows == 0)[0]

        # Retain the corresponding triangles
        self.connectivities = self.connectivities_all[self.p_rows, :]

        # Map original vertex indices to new vertex indices
        index_map = np.full(len(self.pdir_all), -1, dtype=int)
        index_map[self.id_dir[0]] = np.arange(self.coord.shape[0])

        # Correct connectivity indices
        self.connectivities = index_map[self.connectivities]
    
    def _connectivity_correction_0(self,):
        """ Connectivity correction for mesh plotting
        """
        self.sign_vec = np.array([self.pdir_all[self.connectivities_all[:,0], 2],
                             self.pdir_all[self.connectivities_all[:,1], 2],
                             self.pdir_all[self.connectivities_all[:,2], 2]])
        self.sign_z = np.sign(self.sign_vec)
        n_rows = np.sum(self.sign_z.T < 0 , 1)
        self.p_rows = np.where(n_rows == 0)[0]
        self.connectivities = self.connectivities_all[self.p_rows,:]
        self.delta = self.id_dir[0]-np.arange(self.coord.shape[0])
        
        for jrow in np.arange(self.connectivities.shape[0]):
            for jcol in np.arange(self.connectivities.shape[1]):
                id_jc = np.where(self.id_dir[0] == self.connectivities[jrow, jcol])[0]
                delta = self.delta[id_jc].item()
                self.connectivities[jrow, jcol] = self.connectivities[jrow, jcol] - delta

    def _compute_normals(self):
        r"""
        Compute the normal vectors of the triangular mesh.

        The normal vector of each triangle is obtained
        from the cross product of two of its edges.

        Returns
        -------
        None

        Notes
        -----
        This method requires ``self.coord`` and
        ``self.connectivities`` to have been previously
        defined.

        For a triangle with vertices :math:`\mathbf{v}_1`,
        :math:`\mathbf{v}_2` and :math:`\mathbf{v}_3`,
        the normal vector is computed as

        .. math::

            \mathbf{n} =
            (\mathbf{v}_2-\mathbf{v}_1)
            \times
            (\mathbf{v}_3-\mathbf{v}_1).

        The normal vectors are not normalized. Their
        magnitudes correspond to twice the areas of
        the respective triangles.

        The orientation of each normal vector depends
        on the ordering of the triangle vertices.

        The method creates or replaces ``self.normals``,
        an array of shape (Nt, 3), where Nt is the
        number of triangles in the mesh.

        See Also
        --------
        _correct_normals
        _compute_triangle_areas
        """
        self.normals = np.zeros((self.connectivities.shape[0], 3))

        for jrow in np.arange(self.connectivities.shape[0]):

            pt_1 = self.coord[self.connectivities[jrow, 0]]
            pt_2 = self.coord[self.connectivities[jrow, 1]]
            pt_3 = self.coord[self.connectivities[jrow, 2]]

            u_vec = pt_2 - pt_1
            v_vec = pt_3 - pt_1

            nx = u_vec[1]*v_vec[2] - u_vec[2]*v_vec[1]
            ny = u_vec[2]*v_vec[0] - u_vec[0]*v_vec[2]
            nz = u_vec[0]*v_vec[1] - u_vec[1]*v_vec[0]

            self.normals[jrow, :] = np.array([nx, ny, nz])
            
    def _correct_normals(self):
        r"""
        Orient the triangle normal vectors outward.

        The orientation of each triangle normal vector
        is corrected relative to the origin of the
        coordinate system.

        Returns
        -------
        None

        Notes
        -----
        This method is intended for spherical and
        hemispherical meshes centered at the origin.

        The orientation of each normal vector is
        determined from the dot product

        .. math::

            \mathbf{n}\cdot\mathbf{r}_c,

        where :math:`\mathbf{n}` is the triangle normal
        vector and :math:`\mathbf{r}_c` is the position
        vector of the triangle centroid.

        If the dot product is negative, the normal
        vector and the ordering of the triangle vertices
        are reversed.

        The method modifies ``self.normals`` and
        ``self.connectivities`` in place.

        The magnitudes of the normal vectors are
        preserved.

        See Also
        --------
        _compute_normals
        """
        for jrow in np.arange(self.normals.shape[0]):

            vertices = self.coord[self.connectivities[jrow, :], :]
            centroid = np.mean(vertices, axis=0)

            if np.dot(self.normals[jrow, :], centroid) < 0:

                self.normals[jrow, :] = -self.normals[jrow, :]

                self.connectivities[jrow, :] = \
                    np.flip(self.connectivities[jrow, :])
    
    def _compute_triangle_areas(self):
        """
        Compute the areas of all triangles in the mesh.

        The area of each triangular face is calculated
        from its Cartesian vertex coordinates. The mean
        and standard deviation of the triangle areas
        are also computed.

        Returns
        -------
        None

        Notes
        -----
        This method requires ``self.coord`` and
        ``self.connectivities`` to have been previously
        defined.

        The method creates or replaces the following
        instance attributes:

        - ``triangle_areas``: Array of shape (Nt,)
        containing the individual triangle areas,
        in m².
        - ``triangle_areas_mean``: Mean triangle area,
        in m².
        - ``triangle_areas_std``: Population standard
        deviation of the triangle areas, in m².

        Here, Nt denotes the number of triangles
        in the mesh.

        The computed areas correspond to the planar
        triangular faces of the mesh, rather than
        spherical surface patches.

        See Also
        --------
        _triangle_area
        _compute_normals
        """
        self.triangle_areas = np.zeros(self.connectivities.shape[0])

        for jel, tri in enumerate(self.connectivities):

            vertices = self.coord[self.connectivities[jel, :], :]

            self.triangle_areas[jel] = self._triangle_area(vertices)

        self.triangle_areas_mean = np.mean(self.triangle_areas)
        self.triangle_areas_std = np.std(self.triangle_areas)
          
    def _triangle_area(self, vertices):
        r"""
        Compute the area of a triangle in three-dimensional
        space.

        Parameters
        ----------
        vertices : numpy.ndarray, shape (3, 3)
            Cartesian coordinates of the three triangle
            vertices, in m. Each row corresponds to
            one vertex.

        Returns
        -------
        area_tri : float
            Area of the triangle, in m².

        Notes
        -----
        Two edge vectors are obtained from the triangle
        vertices according to

        .. math::

            \mathbf{u} = \mathbf{v}_2-\mathbf{v}_1,

            \mathbf{v} = \mathbf{v}_3-\mathbf{v}_1.

        The angle between the edge vectors is given by

        .. math::

            \gamma = \arccos
            \left(
            \frac{\mathbf{u}\cdot\mathbf{v}}
            {\|\mathbf{u}\|\|\mathbf{v}\|}
            \right).

        The triangle area is then calculated as

        .. math::

            A = \frac{1}{2}
            \|\mathbf{u}\|\|\mathbf{v}\|\sin\gamma.

        The calculation assumes distinct vertices and
        nonzero edge lengths.

        See Also
        --------
        _compute_triangle_areas
        """
        # Compute the first edge vector
        ab = vertices[1] - vertices[0]
        ab_norm = np.linalg.norm(ab)

        # Compute the second edge vector
        ac = vertices[2] - vertices[0]
        ac_norm = np.linalg.norm(ac)

        # Compute the angle between the edge vectors
        theta = np.arccos(np.dot(ab, ac)/(ab_norm * ac_norm))

        # Compute the triangle area
        area_tri = 0.5 * ab_norm * ac_norm * np.sin(theta)

        return area_tri
        
    def _compute_all_triangle_angles(self):
        """
        Compute the angular separations between vertex
        directions for all triangles in the mesh.

        For each triangle, the angular separations between
        its three pairs of vertex position vectors are
        computed relative to the origin.

        These quantities can be used to characterize the
        angular sampling resolution of spherical and
        hemispherical receiver arrays.

        Returns
        -------
        None

        Notes
        -----
        This method requires ``self.coord`` and
        ``self.connectivities`` to have been previously
        defined.

        The method creates or replaces the following
        instance attributes:

        - ``triangle_angles``: Array of shape (Nt, 3)
        containing the three angular separations
        associated with each triangle, in degrees.
        - ``triangle_angles_mean``: Mean angular
        separation over all triangles, in degrees.
        - ``triangle_angles_std``: Population standard
        deviation of the angular separations,
        in degrees.

        Here, Nt denotes the number of triangles
        in the mesh.

        The computed angles are central angular
        separations relative to the origin, rather
        than the internal angles of the triangular faces.

        Edges shared by adjacent triangles contribute
        more than once to the angular statistics.

        See Also
        --------
        _compute_triangle_angles
        _compute_triangle_areas
        """
        self.triangle_angles = np.zeros(
            (self.connectivities.shape[0], 3)
        )

        for jel, tri in enumerate(self.connectivities):

            vertices = self.coord[self.connectivities[jel, :], :]

            self.triangle_angles[jel, :] = \
                self._compute_triangle_angles(vertices)

        self.triangle_angles_mean = np.mean(
            self.triangle_angles.flatten()
        )

        self.triangle_angles_std = np.std(
            self.triangle_angles.flatten()
        )
        
    def _compute_triangle_angles(self, vertices):
        r"""
        Compute the angular separations between the
        vertex position vectors of a triangle.

        Parameters
        ----------
        vertices : numpy.ndarray, shape (3, 3)
            Cartesian coordinates of the three triangle
            vertices, in m. Each row corresponds to
            one vertex.

        Returns
        -------
        thetas : numpy.ndarray, shape (3,)
            Angular separations between the vertex
            position vectors, in degrees.

            The angles are returned in the following
            order: (0, 1), (0, 2) and (1, 2).

        Notes
        -----
        The angular separation between two vertex
        position vectors is calculated as

        .. math::

            \gamma_{ij} =
            \arccos\left(
            \frac{\mathbf{r}_i\cdot\mathbf{r}_j}
            {\|\mathbf{r}_i\|\|\mathbf{r}_j\|}
            \right).

        The resulting angles are converted to degrees.

        For spherical and hemispherical receiver arrays
        centered at the origin, these angles represent
        the central angular separations between receivers.

        The angles are independent of the sphere radius,
        but depend on the position of the coordinate
        system origin.

        These are not the internal angles of the
        triangular face and do not necessarily sum
        to 180 degrees.

        All vertex position vectors must have nonzero
        magnitudes.

        See Also
        --------
        _compute_all_triangle_angles
        """
        thetas = np.zeros(3)
        indices = [[0, 1], [0, 2], [1, 2]]

        for j, ind in enumerate(indices):

            n1 = np.linalg.norm(vertices[ind[0], :])
            n2 = np.linalg.norm(vertices[ind[1], :])

            dot_prod = np.dot(
                vertices[ind[0], :],
                vertices[ind[1], :]
            )

            thetas[j] = np.rad2deg(
                np.arccos(dot_prod/(n1*n2))
            )

        return thetas
    
    def round_array(self, num_of_dec_cases=3):
        r"""
        Round the receiver coordinates to a prescribed precision.

        This operation is particularly useful for experimental
        measurements in which the spatial resolution of the
        receiver positioning system is limited.

        Parameters
        ----------
        num_of_dec_cases : int, default=3
            Number of decimal places to which the Cartesian
            coordinates are rounded.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If num_of_dec_cases is not an integer.

        Notes
        -----
        The receiver coordinates stored in ``self.coord``
        are updated.

        Since the coordinates are expressed in meters,
        the spatial rounding resolution is given by

        .. math::

            \Delta = 10^{-d},

        where :math:`d` is the number of decimal places.

        Rounding may modify the relative distances between
        receivers and may result in coincident receiver
        positions.

        For meshed receiver configurations, associated
        geometrical properties are not automatically
        recomputed.

        Examples
        --------
        Round the receiver coordinates to a spatial
        resolution of 1 mm:

        >>> rec = Receiver()
        >>> rec.planar_array()
        >>> rec.round_array(num_of_dec_cases=3)

        See Also
        --------
        translate_array
        rotate_array
        """
        if not isinstance(num_of_dec_cases, (int, np.integer)):
            raise ValueError("num_of_dec_cases must be an integer.")

        self.coord = np.round(
            self.coord, decimals=num_of_dec_cases
        )
        
    def translate_array(self, axis='x', delta=0.1):
        """
        Translate the receiver array along a Cartesian axis.

        Apply the same spatial displacement to all receiver
        positions, preserving the relative distances between
        receivers and the geometry of the array.

        Parameters
        ----------
        axis : {'x', 'y', 'z'}, default='x'
            Cartesian axis along which the translation is applied.
        delta : float, default=0.1
            Signed displacement along the selected axis, in m.
            Positive and negative values are allowed.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If axis is invalid or delta is not finite.

        Notes
        -----
        The receiver coordinates stored in ``self.coord``
        are modified in place.

        Examples
        --------
        Translate the receiver array by 10 cm along the z-axis:

        >>> rec = Receiver()
        >>> rec.translate_array(axis='z', delta=0.1)

        See Also
        --------
        rotate_array
        round_array
        """
        if axis not in ('x', 'y', 'z'):
            raise ValueError("axis must be 'x', 'y' or 'z'.")

        if not np.isfinite(delta):
            raise ValueError("delta must be finite.")

        if axis == 'x':
            self.coord[:, 0] += delta
        elif axis == 'y':
            self.coord[:, 1] += delta
        elif axis == 'z':
            self.coord[:, 2] += delta

    def rotate_array(self, axis='x', theta_deg=45):
        """
        Rotate the receiver array about a Cartesian axis.

        Apply a rigid rotation to all receiver positions about
        the selected Cartesian axis passing through the origin.

        Parameters
        ----------
        axis : {'x', 'y', 'z'}, default='x'
            Cartesian axis about which the rotation is applied.
        theta_deg : float, default=45
            Signed rotation angle, in degrees.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If axis is invalid or theta_deg is not finite.

        Notes
        -----
        The receiver coordinates stored in ``self.coord``
        are updated by right multiplication with the
        corresponding rotation matrix.

        Under this row-vector convention, positive angles
        correspond to clockwise rotations when viewed from
        the positive end of the rotation axis towards the
        origin.

        The rotation preserves the relative distances
        between receivers.

        For meshed receiver configurations, stored normal
        vectors are not automatically updated.

        Examples
        --------
        Rotate a linear receiver array about the z-axis:

        >>> rec = Receiver()
        >>> rec.line_array(axis='x')
        >>> rec.rotate_array(axis='z', theta_deg=-45)
        >>> rec.plot_array()

        See Also
        --------
        translate_array
        get_rotmtx_x
        get_rotmtx_y
        get_rotmtx_z
        """
        if axis not in ('x', 'y', 'z'):
            raise ValueError("axis must be 'x', 'y' or 'z'.")

        if not np.isfinite(theta_deg):
            raise ValueError("theta_deg must be finite.")

        if axis == 'x':
            rot_mxt = self.get_rotmtx_x(theta_deg=theta_deg)
        elif axis == 'y':
            rot_mxt = self.get_rotmtx_y(theta_deg=theta_deg)
        elif axis == 'z':
            rot_mxt = self.get_rotmtx_z(theta_deg=theta_deg)

        self.coord = self.coord @ rot_mxt

    @staticmethod
    def get_rotmtx_x(theta_deg=45):
        r"""
        Construct a rotation matrix about the x-axis.

        Parameters
        ----------
        theta_deg : float, default=45
            Rotation angle, in degrees.

        Returns
        -------
        rot_mtx : numpy.ndarray, shape (3, 3)
            Rotation matrix about the x-axis.

        Notes
        -----
        The rotation matrix is defined as

        .. math::

            \mathbf{R}_x(\theta) =
            \begin{bmatrix}
            1 & 0 & 0 \\
            0 & \cos\theta & -\sin\theta \\
            0 & \sin\theta & \cos\theta
            \end{bmatrix}.

        See Also
        --------
        rotate_array
        get_rotmtx_y
        get_rotmtx_z
        """
        theta_rad = np.deg2rad(theta_deg)

        rot_mtx = np.array([
            [1, 0, 0],
            [0, np.cos(theta_rad), -np.sin(theta_rad)],
            [0, np.sin(theta_rad), np.cos(theta_rad)]
        ])

        return rot_mtx

    @staticmethod
    def get_rotmtx_y(theta_deg=45):
        r"""
        Construct a rotation matrix about the y-axis.

        Parameters
        ----------
        theta_deg : float, default=45
            Rotation angle, in degrees.

        Returns
        -------
        rot_mtx : numpy.ndarray, shape (3, 3)
            Rotation matrix about the y-axis.

        Notes
        -----
        The rotation matrix is defined as

        .. math::

            \mathbf{R}_y(\theta) =
            \begin{bmatrix}
            \cos\theta & 0 & \sin\theta \\
            0 & 1 & 0 \\
            -\sin\theta & 0 & \cos\theta
            \end{bmatrix}.

        See Also
        --------
        rotate_array
        get_rotmtx_x
        get_rotmtx_z
        """
        theta_rad = np.deg2rad(theta_deg)

        rot_mtx = np.array([
            [np.cos(theta_rad), 0, np.sin(theta_rad)],
            [0, 1, 0],
            [-np.sin(theta_rad), 0, np.cos(theta_rad)]
        ])

        return rot_mtx

    @staticmethod
    def get_rotmtx_z(theta_deg=45):
        r"""
        Construct a rotation matrix about the z-axis.

        Parameters
        ----------
        theta_deg : float, default=45
            Rotation angle, in degrees.

        Returns
        -------
        rot_mtx : numpy.ndarray, shape (3, 3)
            Rotation matrix about the z-axis.

        Notes
        -----
        The rotation matrix is defined as

        .. math::

            \mathbf{R}_z(\theta) =
            \begin{bmatrix}
            \cos\theta & -\sin\theta & 0 \\
            \sin\theta & \cos\theta & 0 \\
            0 & 0 & 1
            \end{bmatrix}.

        See Also
        --------
        rotate_array
        get_rotmtx_x
        get_rotmtx_y
        """
        theta_rad = np.deg2rad(theta_deg)

        rot_mtx = np.array([
            [np.cos(theta_rad), -np.sin(theta_rad), 0],
            [np.sin(theta_rad), np.cos(theta_rad), 0],
            [0, 0, 1]
        ])

        return rot_mtx
    
    def compute_min_distances(self, coords):
        r"""
        Compute statistics of the nearest-neighbor distances
        in a set of spatial coordinates.

        For each spatial position, the minimum nonzero
        Euclidean distance to all other positions is computed.

        The resulting statistics can be used to characterize
        the spatial resolution and sampling uniformity of
        regular and irregular receiver arrays.

        Parameters
        ----------
        coords : numpy.ndarray, shape (Nr, 3)
            Cartesian coordinates of the receivers, in m,
            where Nr is the number of receivers.

        Returns
        -------
        max_distance : float
            Maximum nearest-neighbor distance, in m.
        mean_distance : float
            Mean nearest-neighbor distance, in m.
        std_distance : float
            Population standard deviation of the
            nearest-neighbor distances, in m.

        Notes
        -----
        For each receiver position :math:`\mathbf{r}_i`,
        the nearest-neighbor distance is calculated as

        .. math::

            d_i = \min_{\substack{j\\
            \|\mathbf{r}_i-\mathbf{r}_j\|>0}}
            \|\mathbf{r}_i-\mathbf{r}_j\|.

        Zero distances are excluded from the calculation.
        Therefore, coincident receiver positions are not
        considered when determining the nearest neighbor.

        At least two distinct spatial positions are required.

        A small standard deviation indicates a more uniform
        distribution of nearest-neighbor distances, but does
        not necessarily imply uniform spatial coverage.

        This method does not modify the receiver coordinates
        or any other instance attributes.

        Examples
        --------
        Evaluate the spatial sampling of a spherical
        receiver array:

        >>> rec = Receiver()
        >>> rec.isospherical_array(radius=1, n_rec_target=642)
        >>> d_max, d_mean, d_std = rec.compute_min_distances(
        ...     rec.coord)

        Evaluate the relative variability of the
        nearest-neighbor distances:

        >>> cv = d_std / d_mean

        See Also
        --------
        isospherical_array
        adaptive_spherical_array
        random_planar_array
        random_3d_array
        """
        distances = np.zeros(coords.shape[0])
        min_distance = np.zeros(coords.shape[0])

        for row, coord1 in enumerate(coords):
            for col, coord2 in enumerate(coords):
                distances[col] = np.linalg.norm(coord1 - coord2)

            min_distance[row] = np.amin(distances[distances != 0])

        return (
            np.amax(min_distance),
            np.mean(min_distance),
            np.std(min_distance)
        )
    
    def get_id_at_z(self, z=0.01):
        """
        Retrieve the indices of receivers at a given z-coordinate.

        This method identifies receivers located on a horizontal
        plane at a prescribed height. It can be used to select
        receiver coordinates and their corresponding acoustic
        data from multilayer or volumetric receiver arrays.

        Parameters
        ----------
        z : float, default=0.01
            Target z-coordinate, in m.

        Returns
        -------
        id_get : numpy.ndarray
            One-dimensional array of integer indices of the
            receivers whose z-coordinate matches the prescribed
            value. An empty array is returned if no receivers
            are found at the specified height.

        Notes
        -----
        The method uses an exact equality comparison between
        the receiver z-coordinates and the prescribed value.
        Consequently, floating-point precision may affect
        the identification of receivers.

        This method does not modify the receiver coordinates
        or any other instance attributes.

        Examples
        --------
        Generate a double-layer planar receiver array:

        >>> rec = Receiver()
        >>> rec.double_planar_array(zr=0.01, dz=0.02)

        Retrieve the indices of the receivers in the first layer:

        >>> id_layer = rec.get_id_at_z(z=0.01)

        Extract the corresponding receiver coordinates:

        >>> coord_layer = rec.coord[id_layer, :]

        See Also
        --------
        remove_z_coords
        double_planar_array
        brick_array
        get_rec_plane_list
        """
        id_get = np.where(self.coord[:, 2] == z)[0]
        return id_get
       
    def remove_z_coords(self, z=0.01, pres_data=None):
        """
        Remove receivers located at a prescribed z-coordinate.

        This method can be used to remove a horizontal
        receiver layer from a multilayer or volumetric array,
        together with its associated sound pressure data.

        Parameters
        ----------
        z : float, default=0.01
            Target z-coordinate to be removed, in m.
        pres_data : numpy.ndarray, optional
            Sound pressure data associated with the original
            receiver array, with shape (Nr, Nf).
            If None, only the receiver coordinates are processed.

        Returns
        -------
        new_array : Receiver
            New receiver object excluding the receivers
            located at the prescribed z-coordinate.
        new_pres_data : numpy.ndarray or None
            Sound pressure data associated with the retained
            receivers, or None if pres_data is None.

        Notes
        -----
        The receiver selection is based on an exact equality
        comparison between the receiver z-coordinates and z.
        Floating-point precision may therefore affect the
        identification of receivers.

        The original receiver object and pressure data
        remain unchanged.

        Mesh connectivity and other geometrical attributes
        are not transferred to the new receiver object.

        Examples
        --------
        Generate a double-layer planar receiver array:

        >>> rec = Receiver()
        >>> rec.double_planar_array(zr=0.01, dz=0.02)

        Remove the first receiver layer:

        >>> new_rec, _ = rec.remove_z_coords(z=0.01)

        See Also
        --------
        get_id_at_z
        get_new_array_data
        truncate_array_zmax
        truncate_array_zmin
        """
        id_remove = np.where(self.coord[:, 2] == z)[0]

        new_array, new_pres_data = self.get_new_array_data(
            id_remove, pres_data=pres_data
        )
        return new_array, new_pres_data
    
    def truncate_array_zmax(self, z_max=0.05, pres_data=None):
        """
        Truncate the receiver array above a prescribed height.

        Receivers with z-coordinates greater than the
        prescribed maximum value are removed.

        Parameters
        ----------
        z_max : float, default=0.05
            Maximum retained z-coordinate, in m.
        pres_data : numpy.ndarray, optional
            Sound pressure data associated with the original
            receiver array, with shape (Nr, Nf).
            If None, only the receiver coordinates are processed.

        Returns
        -------
        new_array : Receiver
            New receiver object containing the receivers
            at or below z_max.
        new_pres_data : numpy.ndarray or None
            Sound pressure data associated with the retained
            receivers, or None if pres_data is None.

        Notes
        -----
        Receivers located exactly at z_max are retained.

        The original receiver object and pressure data
        remain unchanged.

        Mesh connectivity and other geometrical attributes
        are not transferred to the new receiver object.

        Examples
        --------
        Generate a volumetric receiver array:

        >>> rec = Receiver()
        >>> rec.brick_array(zr=0.01, z_len=0.2)

        Retain receivers at or below a height of 0.1 m:

        >>> new_rec, _ = rec.truncate_array_zmax(z_max=0.1)

        See Also
        --------
        truncate_array_zmin
        remove_z_coords
        get_new_array_data
        """
        id_remove = np.where(self.coord[:, 2] > z_max)[0]

        new_array, new_pres_data = self.get_new_array_data(
            id_remove, pres_data=pres_data
        )

        return new_array, new_pres_data
    
    def truncate_array_zmin(self, z_min=0.05, pres_data=None):
        """
        Truncate the receiver array below a prescribed height.

        Receivers with z-coordinates smaller than the
        prescribed minimum value are removed.

        Parameters
        ----------
        z_min : float, default=0.05
            Minimum retained z-coordinate, in m.
        pres_data : numpy.ndarray, optional
            Sound pressure data associated with the original
            receiver array, with shape (Nr, Nf).
            If None, only the receiver coordinates are processed.

        Returns
        -------
        new_array : Receiver
            New receiver object containing the receivers
            at or above z_min.
        new_pres_data : numpy.ndarray or None
            Sound pressure data associated with the retained
            receivers, or None if pres_data is None.

        Notes
        -----
        Receivers located exactly at z_min are retained.

        The original receiver object and pressure data
        remain unchanged.

        Mesh connectivity and other geometrical attributes
        are not transferred to the new receiver object.

        Examples
        --------
        Generate a volumetric receiver array:

        >>> rec = Receiver()
        >>> rec.brick_array(zr=0.01, z_len=0.2)

        Retain receivers at or above a height of 0.1 m:

        >>> new_rec, _ = rec.truncate_array_zmin(z_min=0.1)

        See Also
        --------
        truncate_array_zmax
        remove_z_coords
        get_new_array_data
        """
        id_remove = np.where(self.coord[:, 2] < z_min)[0]

        new_array, new_pres_data = self.get_new_array_data(
            id_remove, pres_data=pres_data
        )

        return new_array, new_pres_data
    
    def truncate_array_radially(self, radius=0.3, pres_data=None):
        r"""
        Truncate the receiver array according to a maximum
        horizontal radial distance.

        Receivers whose horizontal distance from the z-axis
        exceeds the prescribed radius are removed.

        Parameters
        ----------
        radius : float, default=0.3
            Maximum retained horizontal radial distance,
            in m.
        pres_data : numpy.ndarray, optional
            Sound pressure data associated with the original
            receiver array, with shape (Nr, Nf).
            If None, only the receiver coordinates are processed.

        Returns
        -------
        new_array : Receiver
            New receiver object containing the receivers
            within the prescribed radial boundary.
        new_pres_data : numpy.ndarray or None
            Sound pressure data associated with the retained
            receivers, or None if pres_data is None.

        Notes
        -----
        The horizontal radial distance of each receiver
        is calculated as

        .. math::

            r_i = \sqrt{x_i^2+y_i^2}.

        Receivers satisfying

        .. math::

            r_i \leq R

        are retained, where :math:`R` is the prescribed radius.

        For horizontal planar arrays, this operation defines
        a circular selection region centered at x = y = 0.

        For volumetric arrays, the selection region is a
        cylinder aligned with the z-axis. The z-coordinate
        does not influence the receiver selection.

        The original receiver object and pressure data
        remain unchanged.

        Mesh connectivity and other geometrical attributes
        are not transferred to the new receiver object.

        Examples
        --------
        Generate a rectangular planar receiver array:

        >>> rec = Receiver()
        >>> rec.planar_array(x_len=1.0, y_len=1.0,
        ...                  n_x=21, n_y=21)

        Extract a circular receiver array:

        >>> new_rec, _ = rec.truncate_array_radially(radius=0.4)
        >>> new_rec.plot_array()

        See Also
        --------
        truncate_array_xmax
        truncate_array_ymax
        sunflower_circular_array
        get_new_array_data
        """
        horz_dist = np.sqrt(
            self.coord[:, 0]**2 + self.coord[:, 1]**2
        )

        id_remove = np.where(horz_dist > radius)[0]

        new_array, new_pres_data = self.get_new_array_data(
            id_remove, pres_data=pres_data
        )

        return new_array, new_pres_data
    
    def truncate_array_xmax(self, x_max=0.5, pres_data=None):
        r"""
        Truncate the receiver array symmetrically along
        the x-axis.

        Receivers whose absolute x-coordinate exceeds
        the prescribed maximum value are removed.

        Parameters
        ----------
        x_max : float, default=0.5
            Maximum retained absolute x-coordinate, in m.
        pres_data : numpy.ndarray, optional
            Sound pressure data associated with the original
            receiver array, with shape (Nr, Nf).
            If None, only the receiver coordinates are processed.

        Returns
        -------
        new_array : Receiver
            New receiver object containing the receivers
            within the prescribed x-coordinate boundaries.
        new_pres_data : numpy.ndarray or None
            Sound pressure data associated with the retained
            receivers, or None if pres_data is None.

        Notes
        -----
        Receivers satisfying

        .. math::

            -x_{\max} \leq x_i \leq x_{\max}

        are retained.

        The truncation is symmetric about the yz-plane
        and independent of the receiver y- and z-coordinates.

        The original receiver object and pressure data
        remain unchanged.

        Mesh connectivity and other geometrical attributes
        are not transferred to the new receiver object.

        Examples
        --------
        Generate a planar receiver array:

        >>> rec = Receiver()
        >>> rec.planar_array(x_len=1.0, y_len=1.0)

        Retain receivers between x = -0.2 m and x = 0.2 m:

        >>> new_rec, _ = rec.truncate_array_xmax(x_max=0.2)

        See Also
        --------
        truncate_array_ymax
        truncate_array_radially
        get_new_array_data
        """
        id_remove = np.where(
            np.abs(self.coord[:, 0]) > x_max
        )[0]

        new_array, new_pres_data = self.get_new_array_data(
            id_remove, pres_data=pres_data
        )

        return new_array, new_pres_data
    
    def truncate_array_ymax(self, y_max=0.5, pres_data=None):
        r"""
        Truncate the receiver array symmetrically along
        the y-axis.

        Receivers whose absolute y-coordinate exceeds
        the prescribed maximum value are removed.

        Parameters
        ----------
        y_max : float, default=0.5
            Maximum retained absolute y-coordinate, in m.
        pres_data : numpy.ndarray, optional
            Sound pressure data associated with the original
            receiver array, with shape (Nr, Nf).
            If None, only the receiver coordinates are processed.

        Returns
        -------
        new_array : Receiver
            New receiver object containing the receivers
            within the prescribed y-coordinate boundaries.
        new_pres_data : numpy.ndarray or None
            Sound pressure data associated with the retained
            receivers, or None if pres_data is None.

        Notes
        -----
        Receivers satisfying

        .. math::

            -y_{\max} \leq y_i \leq y_{\max}

        are retained.

        The truncation is symmetric about the xz-plane
        and independent of the receiver x- and z-coordinates.

        The original receiver object and pressure data
        remain unchanged.

        Mesh connectivity and other geometrical attributes
        are not transferred to the new receiver object.

        Examples
        --------
        Generate a planar receiver array:

        >>> rec = Receiver()
        >>> rec.planar_array(x_len=1.0, y_len=1.0)

        Retain receivers between y = -0.2 m and y = 0.2 m:

        >>> new_rec, _ = rec.truncate_array_ymax(y_max=0.2)

        See Also
        --------
        truncate_array_xmax
        truncate_array_radially
        get_new_array_data
        """
        id_remove = np.where(
            np.abs(self.coord[:, 1]) > y_max
        )[0]

        new_array, new_pres_data = self.get_new_array_data(
            id_remove, pres_data=pres_data
        )

        return new_array, new_pres_data
        
    def get_new_array_data(self, id_remove, pres_data=None):
        """
        Generate a new receiver array and associated data
        by removing selected receiver indices.

        Parameters
        ----------
        id_remove : array_like of int
            Indices of the receivers to be removed.
        pres_data : numpy.ndarray, optional
            Sound pressure data associated with the original
            receiver array, with shape (Nr, Nf), where Nr
            is the number of receivers and Nf is the number
            of frequencies. The data may be real or complex.
            If None, only the receiver coordinates are processed.

        Returns
        -------
        new_array : Receiver
            New receiver object containing the retained
            Cartesian receiver coordinates.
        new_pres_data : numpy.ndarray or None
            Sound pressure data associated with the retained
            receivers, with shape (Nr_new, Nf).
            Returns None if pres_data is None.

        Notes
        -----
        The same receiver indices are removed from the
        coordinate array and the first axis of the pressure
        data array, preserving their spatial correspondence.

        The original receiver object and pressure data
        remain unchanged.

        Only the receiver coordinates are transferred to
        the new receiver object. Additional geometrical
        attributes, such as triangular mesh connectivity,
        normal vectors and triangle areas, are not transferred
        or recomputed.

        Although intended primarily for sound pressure data,
        the method can also process other receiver-associated
        quantities, provided that the first axis corresponds
        to the receiver indices.

        Examples
        --------
        Generate a linear receiver array:

        >>> rec = Receiver()
        >>> rec.line_array(line_len=1.0, step=0.1)

        Remove the first two receivers:

        >>> new_rec, _ = rec.get_new_array_data([0, 1])

        See Also
        --------
        remove_z_coords
        truncate_array_zmax
        truncate_array_zmin
        truncate_array_radially
        truncate_array_xmax
        truncate_array_ymax
        """
        new_pres_data = None
        new_array = Receiver()

        new_array.coord = np.delete(
            self.coord, id_remove, axis=0
        )

        if pres_data is not None:
            new_pres_data = np.delete(
                pres_data, id_remove, axis=0
            )

        return new_array, new_pres_data
    
    def get_micpair_indices(self):
        r"""
        Identify corresponding receiver indices across
        horizontal planes.

        For each receiver in the lowest horizontal plane,
        the closest receiver in each subsequent plane is
        identified based on the horizontal distance between
        their Cartesian coordinates.

        This method is particularly useful for establishing
        spatial correspondence between receivers in
        double-layer and multilayer arrays, for example,
        when estimating pressure gradients or normal
        particle velocity.

        Returns
        -------
        id_z_ord : list of numpy.ndarray
            List of integer receiver index arrays, ordered
            according to increasing z-coordinate.

            The first element contains the receiver indices
            of the lowest horizontal plane. Each subsequent
            element contains the corresponding receiver
            indices in another horizontal plane.

            All arrays in the returned list have the same
            length, equal to the number of receivers in
            the lowest plane.

        Notes
        -----
        The lowest horizontal plane is used as the reference
        plane for establishing receiver correspondence.

        For a reference receiver i and a receiver j in
        another plane, the horizontal distance is

        .. math::

            d_{ij} = \sqrt{(x_j-x_i)^2+(y_j-y_i)^2}.

        The receiver minimizing this distance is selected
        independently in each subsequent plane.

        The z-coordinate does not contribute to the
        distance calculation.

        The correspondence is not necessarily one-to-one.
        If the receiver distributions differ between planes,
        multiple reference receivers may be associated with
        the same receiver in another plane.

        No maximum horizontal distance is imposed when
        establishing receiver correspondence.

        This method does not modify the receiver coordinates
        or any other instance attributes.

        Examples
        --------
        Generate a double-layer planar receiver array:

        >>> rec = Receiver()
        >>> rec.double_planar_array(
        ...     n_x=10, n_y=10, zr=0.01, dz=0.02)

        Identify corresponding microphone pairs:

        >>> id_pairs = rec.get_micpair_indices()

        Retrieve the coordinates of the corresponding
        receivers in the lower and upper planes:

        >>> coord_lower = rec.coord[id_pairs[0], :]
        >>> coord_upper = rec.coord[id_pairs[1], :]

        See Also
        --------
        get_rec_id_list
        get_rec_plane_list
        double_rec
        double_line_array
        double_planar_array
        sunflower_circular_array_n
        """
        # Receiver indices grouped by horizontal plane
        id_z_list = self.get_rec_id_list()

        # Use the lowest plane as the reference
        id_z_ord = []
        id_z_ord.append(id_z_list[0])

        for jl in range(len(id_z_list)-1):

            id_2_loop = id_z_list[jl+1]

            xy_coords_z = np.array([
                self.coord[id_2_loop, 0],
                self.coord[id_2_loop, 1]
            ]).T

            id_min_all = []

            for jel in range(len(id_z_list[0])):

                xy_coord_zmin = np.array([
                    self.coord[id_z_list[0][jel], 0],
                    self.coord[id_z_list[0][jel], 1]
                ])

                id_min = np.argmin(
                    np.linalg.norm(
                        xy_coords_z - xy_coord_zmin,
                        axis=1
                    )
                )

                id_min_all.append(id_min)

            id_z_ord.append(
                np.array(id_z_list[jl+1][id_min_all])
            )

        return id_z_ord
    
    def get_rec_id_list(self):
        """
        Group receiver indices according to their z-coordinates.

        The receiver indices are separated into groups
        corresponding to horizontal planes of constant
        z-coordinate. The groups are ordered according
        to increasing z-coordinate.

        Returns
        -------
        id_z_list : list of numpy.ndarray
            List containing one array of integer receiver
            indices for each distinct z-coordinate.

            The first element corresponds to the lowest
            receiver plane and the last element corresponds
            to the highest receiver plane.

        Notes
        -----
        The number of elements in the returned list is
        equal to the number of distinct z-coordinates
        in the receiver array.

        Each group may contain a different number of
        receivers. Within each group, the original
        ordering of the receiver indices is preserved.

        The grouping is based on exact equality between
        z-coordinates. Floating-point precision may
        therefore affect the identification of receivers
        belonging to the same horizontal plane.

        This method does not modify the receiver coordinates
        or any other instance attributes.

        Examples
        --------
        Generate a double-layer planar receiver array:

        >>> rec = Receiver()
        >>> rec.double_planar_array(
        ...     n_x=10, n_y=10, zr=0.01, dz=0.02)

        Retrieve the receiver indices of each layer:

        >>> id_z_list = rec.get_rec_id_list()
        >>> len(id_z_list)
        2

        Extract the coordinates of the lowest layer:

        >>> coord_lower = rec.coord[id_z_list[0], :]

        See Also
        --------
        get_id_at_z
        get_micpair_indices
        get_rec_plane_list
        """
        # Identify all distinct z-coordinates in ascending order
        z_vals = np.sort(np.unique(self.coord[:, 2]))

        id_z_list = []

        for jz, z in enumerate(z_vals):
            id_get = np.where(self.coord[:, 2] == z)[0]
            id_z_list.append(id_get)

        return id_z_list
    
    def get_rec_plane_list(self, z_vals):
        """
        Retrieve receiver coordinates grouped by prescribed
        horizontal planes.

        The receiver coordinates are separated into groups
        corresponding to the specified z-coordinates.

        Parameters
        ----------
        z_vals : array_like of float
            Sequence of z-coordinates defining the horizontal
            receiver planes, in m.

        Returns
        -------
        rec_plane_list : list of numpy.ndarray
            List containing the Cartesian receiver coordinates
            associated with each prescribed horizontal plane.

            Each element is an array of shape (Nr_i, 3),
            where Nr_i is the number of receivers in the
            corresponding plane.

            The elements of the list follow the order of
            the prescribed z-coordinates in z_vals.

        Notes
        -----
        Each horizontal plane may contain a different
        number of receivers.

        If no receivers are found at a prescribed
        z-coordinate, the corresponding element is
        an empty array of shape (0, 3).

        The receiver selection is based on an exact equality
        comparison between the receiver z-coordinates and
        the prescribed values. Floating-point precision
        may therefore affect the identification of receivers.

        The original ordering of the receivers within
        each horizontal plane is preserved.

        This method does not modify the receiver coordinates
        or any other instance attributes.

        Examples
        --------
        Generate a double-layer planar receiver array:

        >>> rec = Receiver()
        >>> rec.double_planar_array(
        ...     n_x=10, n_y=10, zr=0.01, dz=0.02)

        Identify the available horizontal planes:

        >>> z_vals = np.unique(rec.coord[:, 2])

        Retrieve the receiver coordinates of each plane:

        >>> rec_plane_list = rec.get_rec_plane_list(z_vals)
        >>> rec_plane_list[0].shape
        (100, 3)

        See Also
        --------
        get_id_at_z
        get_rec_id_list
        get_micpair_indices
        """
        rec_plane_list = []

        for jz, z in enumerate(z_vals):
            id_get = np.where(self.coord[:, 2] == z)[0]
            rec_plane_list.append(self.coord[id_get, :])

        return rec_plane_list

    def plot_array(self, x_lim = [-1,1], y_lim = [-1,1], z_lim = [0, 1]):
        """
        Visualize the receiver coordinates in three-dimensional space.

        Generates a 3D scatter plot of the receiver positions.
        The figure title automatically indicates the total
        number of receivers in the array.

        Parameters
        ----------
        x_lim : array_like, default=[-1, 1]
            Lower and upper limits of the x-axis, in m.
        y_lim : array_like, default=[-1, 1]
            Lower and upper limits of the y-axis, in m.
        z_lim : array_like, default=[0, 1]
            Lower and upper limits of the z-axis, in m.

        Returns
        -------
        None
            Creates and displays a Matplotlib figure.

        Notes
        -----
        This method can be used with any receiver geometry,
        regardless of its spatial distribution or the
        availability of mesh connectivities.

        The axis limits are prescribed independently of the
        spatial extent of the receiver array.

        The receiver coordinates are not modified.

        Examples
        --------
        >>> rec = Receiver()
        >>> rec.planar_array(x_len=0.5, y_len=0.5,
        ...                  n_x=11, n_y=11, zr=0.1)
        >>> rec.plot_array()

        See Also
        --------
        plot_array_mesh
        pyacoucore.plotting.plot_coords
        """
        title = "Receiver array (num of receivers: {})".format(self.coord.shape[0])
        plot_coords(self.coord, title = title,  
                    x_lim = x_lim, y_lim = y_lim, z_lim = z_lim,
                    marker='o', s=12, color='blue', alpha = 0.7)
        plt.show()
        
    def plot_array_mesh(self, x_lim = [-1,1], y_lim = [-1,1], z_lim = [-1, 1]):
        """
        Visualize the receiver array and its triangular surface mesh.

        Generates a 3D plot containing the receiver positions
        and the triangular surface elements defined by the
        mesh connectivities.

        This method is particularly useful for inspecting
        surface discretizations and verifying the mesh
        connectivity of spherical and hemispherical
        receiver arrays.

        Parameters
        ----------
        x_lim : array_like, default=[-1, 1]
            Lower and upper limits of the x-axis, in m.
        y_lim : array_like, default=[-1, 1]
            Lower and upper limits of the y-axis, in m.
        z_lim : array_like, default=[-1, 1]
            Lower and upper limits of the z-axis, in m.

        Returns
        -------
        None
            Creates and displays a Matplotlib figure.

        Raises
        ------
        AttributeError
            If the receiver array does not have the
            connectivities attribute.

        Notes
        -----
        This method requires an existing triangular mesh
        defined by the coord and connectivities attributes.

        No mesh generation or connectivity correction is
        performed. The method only visualizes the existing
        spatial discretization.

        The receiver coordinates and mesh connectivities
        are not modified.

        Examples
        --------
        Visualize an icosahedron-based spherical receiver
        array and its triangular mesh:

        >>> rec = Receiver()
        >>> rec.isospherical_array(radius=1, n_rec_target=642)
        >>> rec.plot_array_mesh()

        See Also
        --------
        plot_array
        isospherical_array
        hemispherical_array
        adaptive_spherical_array
        adaptive_hemispherical_array
        pyacoucore.plotting.plot_mesh
        """
        plot_mesh(self.coord, self.connectivities, 
              x_lim = x_lim, y_lim = y_lim, z_lim = z_lim,
              marker='o', s=12, color='blue', alpha = 0.7)
        plt.show()

    def save(self, filename = 'qdt', path = ''):
        """
        Save the receiver array state to a pickle file.

        Stores the instance attributes, including the receiver
        coordinates, mesh connectivities and any other available
        geometrical information.

        Parameters
        ----------
        filename : str, default='qdt'
            Name of the file, without the .pkl extension.
        path : str or pathlib.Path, default=''
            Directory where the file will be saved.
            If empty, the current working directory is used.

        Returns
        -------
        None

        Notes
        -----
        Only the instance attributes are serialized, rather
        than the entire Receiver object.

        If a file with the same name already exists in the
        specified directory, it will be overwritten.

        Examples
        --------
        >>> rec = Receiver()
        >>> rec.isospherical_array(radius=1, n_rec_target=642)
        >>> rec.save(filename='spherical_array')

        See Also
        --------
        load
        pyacoucore.utils.save
        """
        save(self, filename = filename, path = path)

    def load(self, filename = 'qdt', path = ''):
        """
        Load a previously saved receiver array state.

        Restores the instance attributes from a pickle file,
        including the receiver coordinates and any additional
        geometrical and mesh information stored in the file.

        Parameters
        ----------
        filename : str, default='qdt'
            Name of the file, without the .pkl extension.
        path : str or pathlib.Path, default=''
            Directory containing the saved file.
            If empty, the current working directory is used.

        Returns
        -------
        None

        Notes
        -----
        The current Receiver instance is updated in place.
        Attributes stored in the file overwrite the corresponding
        attributes of the current instance.

        Existing attributes that are not present in the saved
        file are retained.

        A new Receiver instance can be created and subsequently
        populated with the attributes of a previously saved array.

        Warnings
        --------
        Only load pickle files from trusted sources. Loading
        a malicious pickle file can execute arbitrary code.

        Examples
        --------
        >>> rec = Receiver()
        >>> rec.load(filename='spherical_array')
        >>> rec.plot_array_mesh()

        See Also
        --------
        save
        pyacoucore.utils.load
        """
        load(self, filename = filename, path = path)

    def export_coords(self, filename='receiver_coords', path=''):
        """
        Export receiver coordinates to a text file.

        Each line contains three space-separated numerical
        values corresponding to the x-, y- and z-coordinates
        of a receiver, in m. No header is included.

        Parameters
        ----------
        filename : str, default='receiver_coords'
            Name of the file, without the .txt extension.
        path : str or pathlib.Path, default=''
            Directory where the file will be saved.
            If empty, the current working directory is used.

        Returns
        -------
        None

        Examples
        --------
        >>> rec = Receiver()
        >>> rec.planar_array()
        >>> rec.export_coords(filename='planar_array')
        """
        filepath = Path(path) / (filename + '.txt')
        np.savetxt(filepath, self.coord, fmt='%.8f')

    
class PlatonicSampler:
    """
    Generate unit-radius vertex coordinates of Platonic solids.

    Auxiliary class used by Receiver to construct symmetric
    spatial receiver configurations.

    Attributes
    ----------
    verts : numpy.ndarray, shape (Nv, 3)
        Cartesian coordinates of the vertices of the selected
        Platonic solid. All vertices lie on a unit sphere
        centered at the origin.
    """
    def __init__(self,):
        pass
    
    def tetrahedron(self,):
        self.verts = np.array([[ 1,1,1], [-1,-1,1],
                               [-1,1,-1], [1,-1,-1]], dtype=float)
        self.verts /= np.linalg.norm(self.verts, axis=1)[:, None]
        
    def octahedron(self,):
        self.verts = np.array([[ 1,0,0], [-1,0,0], [0, 1,0],
                               [0,-1,0], [0,0, 1], [0,0,-1]], dtype=float)
        
    def cube(self,):
        self.verts = np.array([[-1,-1,-1], [-1,-1, 1], [-1, 1,-1],
                               [-1, 1, 1], [ 1,-1,-1], [ 1,-1, 1],
                               [ 1, 1,-1], [ 1, 1, 1]], dtype=float)
        self.verts /= np.linalg.norm(self.verts, axis=1)[:, None]
        
    def dodecahedron(self,):
        phi = (1 + np.sqrt(5)) / 2
        self.verts = np.array([[0,1,phi], [0,-1,phi], [0,1,-phi],
                               [0,-1,-phi], [1,phi,0], [-1,phi,0],
                               [1,-phi,0], [-1,-phi,0], [phi,0, 1],
                               [phi,0,-1], [-phi,0,1], [-phi,0,-1]], dtype=float)
        self.verts /= np.linalg.norm(self.verts, axis=1)[:, None]
        
    def icosahedron(self,):
        phi = (1 + np.sqrt(5)) / 2
        a = 1/phi
        self.verts = np.array([[1,1,1], [1,1,-1], [1,-1,1],
                               [1, -1,-1], [-1,1,1], [-1,1,-1],
                               [-1,-1,1], [-1,-1,-1], 
                               [0,a,phi], [0,a,-phi], [0,-a,phi],
                               [0,-a,-phi], [a,phi,0], [a,-phi,0],
                               [-a,phi,0], [-a,-phi,0], [phi,0,a],
                               [phi,0,-a], [-phi,0,a], [-phi,0,-a]], dtype=float)
        self.verts /= np.linalg.norm(self.verts, axis=1)[:, None]