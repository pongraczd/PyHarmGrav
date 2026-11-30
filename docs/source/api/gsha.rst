Spherical harmonic analysis (``gsha``)
=======================================

The :mod:`pyharmgrav.gsha` submodule provides tools for constructing layered
Earth models, performing spherical harmonic analysis, and computing isostatic
models.

.. py:module:: pyharmgrav.gsha

Layered Earth models
--------------------

.. autoclass:: pyharmgrav.gsha.CrustLayer

.. autoclass:: pyharmgrav.gsha.CrustModel
   :members:
   :member-order: bysource

Spherical harmonic analysis
---------------------------

Use :meth:`CrustModel.model_SH_analysis` for the full model or
:func:`layer_SH_analysis` for a single layer supplied as arrays.

.. autofunction:: pyharmgrav.gsha.layer_SH_analysis

Isostatic and layer utilities
-----------------------------

.. autofunction:: pyharmgrav.gsha.Airy_iso_surf

.. autofunction:: pyharmgrav.gsha.layerVolume

.. autofunction:: pyharmgrav.gsha.check_scalar
