"""
Acoustic source configuration.

This module provides classes for defining the spatial coordinates
and volume velocities of acoustic sources in three-dimensional space.
"""

import numpy as np
from pyacoucore.utils import sph2cart, cart2sph

class Source:
    r"""
    Define a single acoustic source or an array of sources.

    Source positions can be specified using either Cartesian or
    spherical coordinates. Both coordinate representations are
    stored internally.

    Parameters
    ----------
    coord_cart : array_like or None, optional
        Cartesian coordinates (x, y, z), in m.
        Shape (3,) for a single source or (Ns, 3) for multiple
        sources, where Ns is the number of sources.
        Default is None.
    coord_sph : array_like or None, optional
        Spherical coordinates (r, theta, phi), where r is the
        radial distance in m, theta is the elevation angle
        and phi is the azimuth angle, both in rad.
        Shape (3,) or (Ns, 3). Default is None.
    q : complex or array_like, optional
        Source volume velocity, in m³/s.
        A scalar assigns the same volume velocity to all sources.
        Alternatively, an array of shape (Ns,) specifies individual
        volume velocities. Default is 1.0.

    Attributes
    ----------
    coord : numpy.ndarray
        Cartesian source coordinates, in m, with shape (Ns, 3).
    coord_sph : numpy.ndarray
        Spherical source coordinates, with shape (Ns, 3).
    q : numpy.ndarray
        Complex volume velocities, in m³/s, with shape (Ns,).
    ns : int
        Number of sources.

    Raises
    ------
    ValueError
        If both coordinate systems are specified, the coordinates
        are invalid or the volume velocities are incompatible with
        the number of sources.

    Notes
    -----
    If neither coordinate system is specified, a single source
    is placed at (0, 0, 1) m.

    The spherical coordinate convention uses elevation measured
    from the xy-plane and azimuth measured from the positive
    x-axis towards the positive y-axis.

    The Cartesian coordinates are related to the spherical
    coordinates by

    .. math::

        x = r \cos\theta \cos\phi,

    .. math::

        y = r \cos\theta \sin\phi,

    .. math::

        z = r \sin\theta.

    Volume velocities are represented as complex numbers to
    account for the amplitude and phase of each source.

    Examples
    --------
    Define a single source:

    >>> from pyacoucore import Source
    >>> source = Source(coord_cart=[0, 0, 0.3])
    >>> source.ns
    1

    Define two sources operating in opposite phase:

    >>> source = Source(
    ...     coord_cart=[[-0.1, 0, 1], [0.1, 0, 1]],
    ...     q=[1.0, -1.0]
    ... )
    >>> source.ns
    2

    Define a source using spherical coordinates:

    >>> source = Source(coord_sph=[1.0, 0.0, 0.0])

    See Also
    --------
    pyacoucore.utils.sph2cart
    pyacoucore.utils.cart2sph
    """

    def __init__(self, coord_cart=None, coord_sph=None, q=1.0):

        # Check coordinate input
        if coord_cart is not None and coord_sph is not None:
            raise ValueError(
                "Specify either Cartesian or spherical "
                "coordinates, not both.")

        # Default source position
        if coord_cart is None and coord_sph is None:
            coord_cart = [0.0, 0.0, 1.0]

        # Cartesian coordinates
        if coord_sph is None:
            self.coord = self._validate_coordinates(coord_cart)
            r, theta, phi = cart2sph(self.coord[:, 0], self.coord[:, 1], self.coord[:, 2])
            self.coord_sph = np.column_stack((r, theta, phi))
        # Spherical coordinates
        else:
            self.coord_sph = self._validate_coordinates(coord_sph)
            self._validate_spherical_coordinates(self.coord_sph)

            x, y, z = sph2cart(self.coord_sph[:, 0], self.coord_sph[:, 1], self.coord_sph[:, 2])
            self.coord = np.column_stack((x, y, z))
        # Number of sources
        self.ns = self.coord.shape[0]
        # Source volume velocities
        self.q = self._validate_volume_velocity(q)

    @staticmethod
    def _validate_coordinates(coord):
        """Validate coordinates and return an array of shape (Ns, 3)."""

        coord = np.array(coord, dtype=float, copy=True)

        # Convert single-source coordinates to shape (1, 3)
        if coord.ndim == 1:
            coord = coord[np.newaxis, :]

        # Check array dimensions
        if coord.ndim != 2 or coord.shape[1] != 3:
            raise ValueError(
                "Coordinates must have shape (3,) or (Ns, 3)."
            )

        # Check number of sources
        if coord.shape[0] == 0:
            raise ValueError(
                "At least one source must be specified."
            )

        # Check finite values
        if not np.all(np.isfinite(coord)):
            raise ValueError(
                "Source coordinates must be finite."
            )

        return coord

    @staticmethod
    def _validate_spherical_coordinates(coord_sph):
        """Validate radial distances, elevation and azimuth angles."""

        r = coord_sph[:, 0]
        theta = coord_sph[:, 1]
        phi = coord_sph[:, 2]

        if np.any(r < 0):
            raise ValueError(
                "Radial distances must be non-negative."
            )

        if np.any(np.abs(theta) > np.pi / 2):
            raise ValueError(
                "Elevation angles must be between "
                "-pi/2 and pi/2 radians."
            )

        if np.any(np.abs(phi) > np.pi):
            raise ValueError(
                "Azimuth angles must be between "
                "-pi and pi radians."
            )

    def _validate_volume_velocity(self, q):
        """Validate volume velocities and return a complex array of shape (Ns,)."""
        
        q = np.array(q, dtype=complex, copy=True)
        # Apply a scalar volume velocity to all sources
        if q.ndim == 0:
            q = np.full(self.ns, q.item(), dtype=complex)
        # Check array dimensions
        elif q.ndim != 1 or q.size != self.ns:
            raise ValueError(
                "Volume velocity must be a scalar or a "
                "one-dimensional array with one value per source."
            )

        # Check finite values
        if not np.all(np.isfinite(q)):
            raise ValueError("Volume velocities must be finite.")

        return q

    
