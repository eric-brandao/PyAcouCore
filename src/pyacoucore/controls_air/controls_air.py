"""
Algorithm controls and atmospheric properties for acoustic applications.

This module provides the ControlsAir class, which manages frequency
discretization and physical properties of air for computational acoustics.

It supports linear, user-defined and third-octave-based frequency
discretizations, as well as the calculation of sound speed, air density,
acoustic wavenumber and atmospheric absorption.

The class is intended to provide a common configuration interface for
acoustic forward and inverse problems.
"""

import numpy as np

class ControlsAir:
    """
    Manage frequency discretization and physical properties of air.

    This class provides a common interface for configuring acoustic
    simulations and inverse problems. It stores atmospheric conditions,
    acoustic properties of air and frequency-dependent quantities.

    Frequency discretization can be defined using a linear spacing,
    a user-supplied frequency vector or logarithmically spaced
    frequencies within nominal third-octave bands.

    Parameters
    ----------
    c0 : float, optional
        Sound speed in air, in m/s. Default is 343.
    rho0 : float, optional
        Air density, in kg/m³. Default is 1.21.
    temperature : float, optional
        Air temperature, in degrees Celsius. Default is 20.0.
    rel_hu : float, optional
        Relative humidity, in percent, between 0 and 100.
        Default is 50.0.
    p_atm : float, optional
        Atmospheric pressure, in Pa. Default is 101325.0.
    freq_init : float, optional
        Initial frequency of the linear frequency vector, in Hz.
        Default is 100.0.
    freq_end : float, optional
        Upper frequency limit of the linear frequency vector, in Hz.
        Default is 10000.0.
    freq_step : float, optional
        Frequency spacing of the linear frequency vector, in Hz.
        Default is 10.0.
    freq_vec : array_like or None, optional
        User-defined frequency vector, in Hz. Must be one-dimensional,
        non-empty, finite, non-negative and strictly increasing.
        If provided, the linear frequency parameters are ignored.
        Default is None.

    Attributes
    ----------
    c0 : float
        Sound speed in air, in m/s.
    rho0 : float
        Air density, in kg/m³.
    temperature : float
        Air temperature, in degrees Celsius.
    rel_hu : float
        Relative humidity, in percent.
    p_atm : float
        Atmospheric pressure, in Pa.
    freq : numpy.ndarray
        Frequency vector, in Hz, with shape (Nf,), where Nf is the
        number of frequency bins.
    freq_init : float
        First frequency of the current frequency vector, in Hz.
    freq_end : float
        Last frequency of the current frequency vector, in Hz.
    freq_step : float or None
        Frequency spacing, in Hz, if the frequency vector is
        approximately uniformly spaced and contains at least two
        elements. Otherwise, None.
    w : numpy.ndarray
        Angular frequency vector, in rad/s, with shape (Nf,).
    k0 : numpy.ndarray
        Acoustic wavenumber vector, in rad/m, with shape (Nf,).
    m : numpy.ndarray or None
        Atmospheric absorption coefficient, in inverse meters,
        with shape (Nf,). None if the coefficient has not been
        calculated or the frequency vector has been reassigned.

    Raises
    ------
    ValueError
        If the atmospheric properties or frequency parameters
        are invalid.

    Notes
    -----
    The sound speed and air density supplied during initialization
    are independent of the atmospheric conditions. To estimate
    these quantities from temperature, relative humidity and
    atmospheric pressure, call ``standardized_c0_rho0()``.

    The angular frequency and acoustic wavenumber are defined as

    .. math::

        \\omega = 2 \\pi f,

    .. math::

        k_0 = \\frac{\\omega}{c_0}.

    Atmospheric absorption is not calculated automatically.
    Call ``air_absorption()`` after setting the desired frequency
    vector and atmospheric conditions.

    Examples
    --------
    Initialize the class using a linear frequency discretization:

    >>> from pyacoucore import ControlsAir
    >>> controls = ControlsAir(freq_init=100, freq_end=1000,
    ...                        freq_step=10)
    >>> controls.freq.size
    91

    Initialize the class using a custom frequency vector:

    >>> controls = ControlsAir(freq_vec=[100, 500, 1000])
    >>> controls.freq
    array([ 100.,  500., 1000.])

    Calculate air properties from atmospheric conditions:

    >>> controls.standardized_c0_rho0()
    >>> controls.air_absorption()

    See Also
    --------
    set_linear_frequency : Generate a linear frequency vector.
    set_frequency_vector : Assign a custom frequency vector.
    octave_spk : Generate third-octave-based frequencies.
    standardized_c0_rho0 : Estimate sound speed and air density.
    air_absorption : Calculate atmospheric absorption.
    """
    def __init__(self, c0 = 343, rho0 = 1.21, temperature = 20.0, rel_hu = 50.0, p_atm = 101325.0, 
                 freq_init = 100.0, freq_end = 10000.0, freq_step = 10, freq_vec = None):
        self.c0 = c0
        self.rho0 = rho0
        self.temperature = temperature
        self.rel_hu = rel_hu
        self.p_atm = p_atm
        self._validate_air_properties()
        if freq_vec is None:
            self.set_linear_frequency(freq_init=freq_init, freq_end=freq_end, freq_step=freq_step)
        else:
            self.set_frequency_vector(freq_vec)

    def _validate_air_properties(self):
        """
        Validate the atmospheric and acoustic properties of air.

        Check the physical admissibility of sound speed, air density,
        temperature, relative humidity and atmospheric pressure.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If sound speed, air density or atmospheric pressure
            is non-positive or non-finite, temperature is non-finite
            or not above absolute zero, or relative humidity is
            outside the interval from 0 to 100 percent.

        Notes
        -----
        This method checks basic physical admissibility but does
        not establish the validity of the empirical models over
        the entire accepted parameter range.
        """

        if not np.isfinite(self.c0) or self.c0 <= 0:
            raise ValueError("Sound speed must be positive and finite.")

        if not np.isfinite(self.rho0) or self.rho0 <= 0:
            raise ValueError("Air density must be positive and finite.")

        if not np.isfinite(self.temperature) or self.temperature <= -273.15:
            raise ValueError("Temperature must be above absolute zero.")

        if not 0 <= self.rel_hu <= 100:
            raise ValueError("Relative humidity must be between 0 and 100%.")

        if not np.isfinite(self.p_atm) or self.p_atm <= 0:
            raise ValueError("Atmospheric pressure must be positive and finite.")

    def set_linear_frequency(self, freq_init=100.0,
                         freq_end=10000.0, freq_step=10.0):
        """
        Generate a linearly spaced frequency vector.

        The frequency vector starts at freq_init and increases in
        increments of freq_step up to the specified upper frequency
        limit, subject to floating-point precision.

        Parameters
        ----------
        freq_init : float, optional
            Initial frequency, in Hz. Must be non-negative.
            Default is 100.0.
        freq_end : float, optional
            Upper frequency limit, in Hz. Must be greater than or
            equal to freq_init. Default is 10000.0.
        freq_step : float, optional
            Frequency spacing, in Hz. Must be positive.
            Default is 10.0.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If any frequency parameter is non-finite, freq_init is
            negative, freq_end is smaller than freq_init or
            freq_step is non-positive.

        Notes
        -----
        The upper frequency limit is included only when it coincides
        with a frequency bin, within numerical tolerance.

        This method updates the frequency vector, its limits,
        the frequency spacing, the angular frequency and the
        acoustic wavenumber. Previously calculated atmospheric
        absorption is invalidated.

        Examples
        --------
        >>> controls = ControlsAir()
        >>> controls.set_linear_frequency(100, 125, 10)
        >>> controls.freq
        array([100., 110., 120.])

        See Also
        --------
        set_frequency_vector : Assign a user-defined frequency vector.
        octave_spk : Generate third-octave-based frequencies.
        """

        if not np.all(np.isfinite([freq_init, freq_end, freq_step])):
            raise ValueError("Frequency parameters must be finite.")

        if freq_init < 0:
            raise ValueError("Initial frequency must be non-negative.")

        if freq_end < freq_init:
            raise ValueError("Final frequency must not precede initial frequency.")

        if freq_step <= 0:
            raise ValueError("Frequency step must be positive.")

        n_steps = int(np.floor(
            (freq_end - freq_init) / freq_step + 1e-10
        ))

        freq = freq_init + freq_step * np.arange(n_steps + 1)

        self.set_frequency_vector(freq)

    def set_frequency_vector(self, freq_vec):
        """
        Assign a user-defined frequency vector.

        The supplied frequency vector is converted into a
        one-dimensional NumPy array of floating-point values.
        A copy is stored to prevent subsequent modifications of
        the input array from affecting the object's internal state.

        Parameters
        ----------
        freq_vec : array_like
            Frequency vector, in Hz, with shape (Nf,).
            Frequencies must be finite, non-negative and strictly
            increasing. At least one frequency must be provided.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the frequency vector is empty, multidimensional,
            contains non-finite or negative values, or is not
            strictly increasing.

        Notes
        -----
        The frequency spacing is determined automatically using
        numpy.allclose to check for approximate uniform spacing.

        For non-uniform frequency vectors or vectors containing
        a single frequency, freq_step is set to None.

        The angular frequency and acoustic wavenumber are
        recalculated, and previously calculated atmospheric
        absorption is invalidated.

        Examples
        --------
        >>> controls = ControlsAir()
        >>> controls.set_frequency_vector([100, 200, 500, 1000])
        >>> controls.freq
        array([ 100.,  200.,  500., 1000.])
        >>> controls.freq_step is None
        True

        See Also
        --------
        set_linear_frequency : Generate a linear frequency vector.
        octave_spk : Generate third-octave-based frequencies.
        """

        freq = np.array(freq_vec, dtype=float, copy=True)

        if freq.ndim != 1 or freq.size == 0:
            raise ValueError(
                "Frequency vector must be non-empty and one-dimensional."
            )

        if not np.all(np.isfinite(freq)):
            raise ValueError("Frequencies must be finite.")

        if np.any(freq < 0):
            raise ValueError("Frequencies must be non-negative.")

        df = np.diff(freq)

        if np.any(df <= 0):
            raise ValueError("Frequencies must be strictly increasing.")

        self.freq = freq
        self.freq_init = freq[0]
        self.freq_end = freq[-1]

        # Determine whether the frequency vector is uniformly spaced
        if df.size > 0 and np.allclose(df, df[0]):
            self.freq_step = df[0]
        else:
            self.freq_step = None

        self._update_frequency_properties()

    def octave_spk(self, tol=0.1, n_freq_per_band=3):
        r"""
        Generate logarithmically spaced frequencies within third-octave bands.

        Select nominal third-octave center frequencies within the current
        frequency range and generate a prescribed number of logarithmically
        spaced frequency bins inside each selected band.

        Parameters
        ----------
        tol : float, optional
            Frequency offset from each band edge, in Hz.
            Must be finite and non-negative. Default is 0.1.
        n_freq_per_band : int, optional
            Number of frequency bins generated within each third-octave
            band. Must be a positive integer. Default is 3.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If tol is negative or non-finite, n_freq_per_band is not
            a positive integer, no nominal center frequencies are
            found within the current frequency range, or tol is
            too large for any selected band.

        Notes
        -----
        For a nominal third-octave center frequency :math:`f_c`,
        the lower and upper band limits are calculated as

        .. math::

            f_l = f_c 2^{-1/6},

        .. math::

            f_u = f_c 2^{1/6}.

        The frequency bins within each band are logarithmically
        spaced between :math:`f_l + \mathrm{tol}` and
        :math:`f_u - \mathrm{tol}`.

        If n_freq_per_band is one, only the offset lower band
        edge is included.

        The resulting frequency vector is sorted and exact
        duplicate frequencies are removed.

        Since nominal rather than exact center frequencies
        are used, adjacent bands may overlap slightly.

        The resulting frequency vector may extend beyond the
        original frequency limits, since band selection is based
        on the nominal center frequencies.

        This method updates the frequency-dependent attributes
        and invalidates previously calculated atmospheric
        absorption.

        Examples
        --------
        >>> controls = ControlsAir(freq_init=100, freq_end=1000)
        >>> controls.octave_spk(n_freq_per_band=5)

        See Also
        --------
        set_linear_frequency : Generate a linear frequency vector.
        set_frequency_vector : Assign a user-defined frequency vector.
        """

        if not np.isfinite(tol) or tol < 0:
            raise ValueError("Tolerance must be non-negative and finite.")

        if not isinstance(n_freq_per_band, (int, np.integer)):
            raise ValueError("Number of frequencies must be an integer.")

        if n_freq_per_band < 1:
            raise ValueError("Number of frequencies must be positive.")

        freq_13 = np.array([
            16, 20, 25, 31.5, 40, 50, 63, 80,
            100, 125, 160, 200, 250, 315, 400,
            500, 630, 800, 1000, 1250, 1600,
            2000, 2500, 3150, 4000, 5000,
            6300, 8000, 10000, 12500, 16000, 20000
        ])

        # Select nominal center frequencies
        mask = (
            (freq_13 >= self.freq_init) &
            (freq_13 <= self.freq_end)
        )

        freq_13_target = freq_13[mask]

        if freq_13_target.size == 0:
            raise ValueError(
                "No third-octave bands within the frequency range."
            )

        # Third-octave band limits
        fd = 2**(1/6)

        flower = freq_13_target / fd
        fupper = freq_13_target * fd

        # Generate frequency bins
        freq = []

        for fl, fu in zip(flower, fupper):

            fstart = fl + tol
            fend = fu - tol

            if fstart >= fend:
                raise ValueError(
                    "Tolerance is too large for the selected band."
                )

            freq_band = np.geomspace(
                fstart, fend, num=n_freq_per_band
            )

            freq.append(freq_band)
        freq = np.unique(np.concatenate(freq))
        self.set_frequency_vector(freq)

    def _update_frequency_properties(self):
        r"""
        Update frequency-dependent acoustic quantities.

        Calculate the angular frequency and acoustic wavenumber
        from the current frequency vector and sound speed.

        Returns
        -------
        None

        Notes
        -----
        The updated quantities are

        .. math::

            \omega = 2 \pi f,

        .. math::

            k_0 = \frac{\omega}{c_0}.

        Previously calculated atmospheric absorption is invalidated
        by setting m to None.
        """

        self.w = 2.0 * np.pi * self.freq
        self.k0 = self.w / self.c0

        # Invalidate previously calculated air absorption
        self.m = None



    def standardized_c0_rho0(self,):
        r"""
        Estimate sound speed and air density from atmospheric conditions.

        Calculate the sound speed and density of air using the current
        temperature, relative humidity and atmospheric pressure.

        The calculation overwrites the previously assigned values of
        c0 and rho0 and updates the acoustic wavenumber.

        Returns
        -------
        None

        Notes
        -----
        The density of moist air is calculated as

        .. math::

            \rho_0 = \frac{p_{\mathrm{atm}}}{RT}
            - \left(\frac{1}{R} - \frac{1}{R_v}\right)
            \frac{h_r p_v}{T},

        where

        - :math:`T` is the absolute temperature, in K.
        - :math:`p_{\mathrm{atm}}` is the atmospheric pressure, in Pa.
        - :math:`R` is the specific gas constant of dry air.
        - :math:`R_v` is the specific gas constant of water vapor.
        - :math:`h_r` is the relative humidity expressed as a fraction.
        - :math:`p_v` is the saturation vapor pressure, in Pa.

        The sound speed is calculated as

        .. math::

            c_0 = \sqrt{\frac{\gamma p_{\mathrm{atm}}}{\rho_0}},

        where the specific heat ratio is given by

        .. math::

            \gamma = \frac{c_p}{c_v}.

        The saturation vapor pressure and the specific heat at
        constant pressure are estimated using polynomial expressions
        of the absolute temperature.

        The acoustic wavenumber is subsequently updated as

        .. math::

            k_0 = \frac{\omega}{c_0}.

        Examples
        --------
        >>> controls = ControlsAir(temperature=25.0, rel_hu=60.0)
        >>> controls.standardized_c0_rho0()
        >>> print(controls.c0)
        >>> print(controls.rho0)

        See Also
        --------
        air_absorption : Calculate frequency-dependent atmospheric
            absorption.
        """
        temp_kelvin = self.temperature + 273.15 # temperature in [K]
        R = 287.031 # gas constant
        rvp = 461.521 # gas constant for water vapor
        # pvp from Pierce Acoustics 1955 - pag. 555
        pvp = 0.0658 * temp_kelvin**3 - 53.7558 * temp_kelvin**2 \
            + 14703.8127 * temp_kelvin - 1345485.0465
        # Constant pressure specific heat
        cp = 4168.8 * (0.249679 - 7.55179e-5 * temp_kelvin \
            + 1.69194e-7 * temp_kelvin**2 \
            - 6.46128e-11 * temp_kelvin**3)
        cv = cp - R # Constant volume specific heat
        gam = cp / cv # specific heat constant ratio
        # Air density
        self.rho0 = self.p_atm / (R * temp_kelvin) \
            - (1/R - 1/rvp) * self.rel_hu/100 * pvp/temp_kelvin
        # Air sound speed
        self.c0 = (gam * self.p_atm/self.rho0)**0.5
        # Wave-number
        self.k0 = self.w / self.c0

    def air_absorption(self, ):
        """
        Calculate the frequency-dependent atmospheric absorption coefficient.

        Estimate atmospheric absorption at each frequency bin using the
        current temperature, relative humidity and atmospheric pressure.

        The calculation accounts for classical atmospheric absorption
        and molecular relaxation processes associated with oxygen
        and nitrogen.

        Returns
        -------
        None

        Notes
        -----
        The calculated atmospheric absorption coefficient is stored
        in the attribute m, in inverse meters, as a NumPy array
        with shape (Nf,), where Nf is the number of frequency bins.

        Atmospheric absorption depends on the frequency vector and
        the atmospheric conditions. This method should be called
        again whenever any of these quantities are modified.

        Changing the frequency vector through the frequency-setting
        methods invalidates previously calculated absorption values
        by setting m to None.

        Examples
        --------
        >>> controls = ControlsAir(temperature=20.0, rel_hu=50.0)
        >>> controls.air_absorption()
        >>> controls.m.shape == controls.freq.shape
        True

        See Also
        --------
        standardized_c0_rho0 : Estimate sound speed and air density.
        set_frequency_vector : Assign a user-defined frequency vector.
        set_linear_frequency : Generate a linear frequency vector.
        """
        T_0 = 293.15 # Reference temperature [k]
        T_01 = 273.15 # 0 [C] in [k]
        temp_kelvin = self.temperature + 273.15 # Input temp in [k]
        patm_atm = self.p_atm / 101325 # atmosferic pressure [atm]
        F = self.freq / patm_atm         # relative frequency
        a_ps_ar = np.zeros(F.shape)
        # Saturation pressure
        psat = patm_atm * 10**(-6.8346 * (T_01/temp_kelvin)**1.261 \
            + 4.6151)
        h = patm_atm * self.rel_hu *(psat/patm_atm)
        # Oxygen gas molecule (N2) relaxation frequency
        F_rO = 1/patm_atm * (24 + 4.04 * 10**4 * h * (0.02 + h) \
            / (0.391 + h))
        # Nytrogen gas molecule (N2) relaxation frequency
        F_rN = 1/patm_atm * (T_0/temp_kelvin)**(1/2) * \
            (9 + 280 * h *np.exp(-4.17 * ((T_0/temp_kelvin)**(1/3) - 1)) )
        # Air absorption in [dB/m]
        alpha_ps = 100 * F**2 / patm_atm * (1.84 \
            * 10**(-11) * (temp_kelvin/T_0)**(1/2) \
                + (temp_kelvin/T_0)**(-5/2) \
            * (0.01278 * np.exp(-2239.1/temp_kelvin) \
                / (F_rO + F**2 / F_rO) \
            + 0.1068*np.exp(-3352/temp_kelvin) / (F_rN + F**2 / F_rN)))
        a_ps_ar = alpha_ps * 20 / np.log(10)
        # Air absorption in [1/m]
        self.m = (1/100) * a_ps_ar * patm_atm \
            / (10 * np.log10(np.exp(1)))