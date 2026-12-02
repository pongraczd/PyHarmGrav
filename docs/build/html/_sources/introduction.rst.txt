Introduction
============

PyHarmGrav is a Python package for spherical harmonic analysis and synthesis
of Earth's gravity field. Its main computational backend is **PyHarm**, the
Python interface to Blažej Bucha's `CHarm library
<https://www.charmlib.org/build/html/index.html>`_. PyHarmGrav relies on
CHarm for the spherical harmonic transforms used in its analysis and synthesis.
It provides a Python API as well as command-line (CLI) and graphical (GUI)
interfaces.

The package supports spherical harmonic synthesis at scattered points given
in either ellipsoidal or spherical coordinates, as well as on regular grids.
Available quantities include:

*  topography [m]
* :math:`W` gravity potential, :math:`V`: gravitational potential, :math:`T`: disturbing potential [m²/s²]
* :math:`\Delta g` : gravity anomaly, :math:`\delta g`: gravity disturbance [mGal]
* :math:`\mathbf{g}`:  north-east-down gravity vector, :math:`|\mathbf{g}|`: scalar gravity [m/s²]
* :math:`V_{xz}`, :math:`V_{yz}`, :math:`V_{xy}`, :math:`V_{xx}`, :math:`V_{yy}`, :math:`V_{zz}`, and :math:`V_{\Delta}`: gravitational gradients
* :math:`W_{xz}`, :math:`W_{yz}`, :math:`W_{xy}`, :math:`W_{xx}`, :math:`W_{yy}`, :math:`W_{zz}`, and :math:`W_{\Delta}`: gravity gradients
* :math:`T_{xz}`, :math:`T_{yz}`, :math:`T_{xy}`, :math:`T_{xx}`, :math:`T_{yy}`, :math:`T_{zz}`, and :math:`T_{\Delta}`: gravity anomaly gradients
* :math:`N` : geoid undulation, :math:`\zeta` : height anomaly, :math:`\zeta_{\mathrm{ell}}` : generalized height anomaly [m]
* :math:`\xi`, :math:`\eta`, and :math:`\theta`: the north component, east component, and magnitude of the vertical deflection [arcsec].

Uncertainty propagation uses `SHBundle
<https://www.gis.uni-stuttgart.de/en/research/downloads/shbundle/>`_ routines
for associated Legendre functions through a CPython and NumPy interface.
PyHarmGrav can propagate coefficient variances from the standard deviations
in a GFC file. The API also supports propagating a separately supplied full
covariance matrix.

PyHarmGrav can work with multiple reference ellipsoids when computing the
normal gravity field. It also includes coordinate transformations,
tide-system conversion, topographic-data handling, and spherical harmonic
analysis utilities for modelling Earth's crust.

References
------------------------

.. [Bucha2026] Bucha, B. (2026). CHarm: C/Python library for spherical
   harmonic transforms in planetary geodesy. *Earth Science Informatics*,
   19, article 29. https://doi.org/10.1007/s12145-026-02076-z

.. [Roth2015] Roth, M., Antoni, M., Devaraju, B., Weigelt, M., and Sneeuw, N.
   (2015). SHBundle: spherical harmonic synthesis/analysis until very high
   degree/order. Geodätische Woche, Stuttgart, 15–17 September.
   `Poster <https://www.gis.uni-stuttgart.de/forschung/doc/ROTH_2015a.pdf>`__.
