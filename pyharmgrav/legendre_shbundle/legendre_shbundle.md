# SHBundle Legendre Python interface

This module exposes SHBundle's C routines (version 4, 04.2021) for associated Legendre functions through a CPython and NumPy interface adapted from `Legendre_mex.c`.
SHBundle was developed by N. Sneeuw, M. Weigelt, B. Devaraju, M. Roth, M. Antoni et. al. and its latest version is provided via download from the Institute of Geodesy (GIS), University of Stuttgart:
[https://www.gis.uni-stuttgart.de/en/research/downloads/shbundle/](https://www.gis.uni-stuttgart.de/en/research/downloads/shbundle/)
PyHarmGrav incorporated these routines and adds `Legendre_python.c` as the NumPy interface.

## License

This package is free software; you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation; either version 3 of the License, or (at your option) any later version.
This package is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

## Interface

```python
from pyharmgrav.legendre_shbundle import assoc_legendre

P = assoc_legendre(degree, theta)
P, dP = assoc_legendre(degree, theta, order=5, derivatives=1)
P, dP, ddP = assoc_legendre(degree, theta, order=5, derivatives=2)
```

The full signature is:

```python
assoc_legendre(
    degree,
    theta,
    order=None,
    method="plm",
    speed_od=False,
    derivatives=0,
)
```

- `degree`: scalar or array-like of degrees. When `speed_od=True`, pass a
  scalar maximum degree/order `Lmax`.
- `theta`: scalar or array-like of co-latitudes in radians.
- `order`: associated order in PLM mode; defaults to zero and is clamped to
  `[0, Lmax]`, like the MEX function.
- `method`: `"plm"` for ordinary computation or `"xnum"` for X-number-
  stabilized computation. This choice is independent of the output mode.
- `speed_od`: if true, use the optimized calculation of all degree/order
  pairs through `Lmax`; otherwise use PLM mode.
- `derivatives`: `0`, `1`, or `2`. This is the highest derivative that is
  actually computed and controls the return value.

All results have NumPy `float64` dtype and are Fortran-contiguous so their
shape and in-memory ordering match MATLAB:

- PLM mode: `(len(theta), len(degree))`.
- `speed_od=True`: `((Lmax + 1) * (Lmax + 2) // 2, len(theta))`. Rows are ordered
  `00, 10, 20, ..., 11, 21, ..., 22, ...`, matching `assoc_legendre_mex`.

Examples:

```python
import numpy as np
from pyharmgrav.legendre_shbundle import assoc_legendre

theta = np.deg2rad([20.0, 25.0])
P = assoc_legendre(np.arange(11), theta)

P, dP = assoc_legendre(np.arange(11), theta, order=5, derivatives=1)

stable_P = assoc_legendre(np.arange(2001), theta, method="xnum")

all_P, all_dP = assoc_legendre(
    200, theta, method="plm", speed_od=True, derivatives=1
)

stable_all_P = assoc_legendre(2000, theta, method="xnum", speed_od=True)
```
