from .legendre_shbundle import assoc_legendre
import pyharm as ph
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from collections.abc import Callable
from threadpoolctl import ThreadpoolController
import math
import os
import dask.array as da

_ARRAY_CHUNK_THRESHOLD = 256 * 1024**2  # 256 MiB
_DESIGN_MATRIX_BATCH_BYTES = 64 * 1024**2  # per construction worker
_COVARIANCE_BATCH_BYTES = 64 * 1024**2  # row block when preparing reduced covariance
_LEGENDRE_XNUM_THRESHOLD = 1000


def _numpy_blas_controller():
    """Select NumPy's bundled BLAS without querying other native thread pools.

    A process-wide limiter queries even libraries excluded by user_api. In a
    mixed environment this can initialize an unused MKL/Intel OpenMP runtime
    alongside pyharm's LLVM OpenMP. NumPy wheels bundle their own BLAS in the
    package directory or its adjacent numpy.libs directory.
    """
    controller = ThreadpoolController()
    numpy_dir = os.path.normcase(os.path.dirname(np.__file__))
    bundled_dirs = (numpy_dir + os.sep, numpy_dir + '.libs' + os.sep)
    bundled_blas = [
        lib.filepath for lib in controller.lib_controllers
        if lib.user_api == 'blas'
        and os.path.normcase(lib.filepath).startswith(bundled_dirs)
    ]
    if bundled_blas:
        return controller.select(filepath=bundled_blas)
    # System/Conda builds can share BLAS libraries outside NumPy's package.
    return controller.select(user_api='blas')


class _ArrayView:
    """Expose array slices to Dask without an eager full-array copy."""

    def __init__(self, array):
        self.array = array
        self.shape = array.shape
        self.ndim = array.ndim
        self.dtype = array.dtype

    def __getitem__(self, key):
        return np.asarray(self.array[key])


def _source_dir(array):
    """Directory holding the file behind ``array`` if it is a file-backed memmap, else None.

    Derived matrix files use this directory. Assume it is writable; file
    creation errors propagate to the caller without choosing another directory.
    """
    filename = array.filename if isinstance(array, np.memmap) else None
    if filename is None:
        return None
    return os.path.dirname(os.path.abspath(filename))


def _matrix_path(covmat, directory, name, nmax):
    """Persistent output beside the covariance, or in cwd for an in-memory source."""
    filename = covmat.filename if isinstance(covmat, np.memmap) else None
    source = os.path.splitext(os.path.basename(filename))[0] if filename is not None else 'covariance'
    return os.path.join(directory or os.getcwd(), f'{name}_{source}_nmax{nmax}.npy')


def _persistent_memmap(stack, shape, dtype, filename):
    """Overwrite a named .npy file and close its mapping without deleting the file."""
    print(f'Writing matrix file: {filename}')
    arr = np.lib.format.open_memmap(filename, dtype=dtype, mode='w+', shape=shape)
    # ExitStack runs both callbacks even if flushing fails, and never deletes.
    stack.callback(arr._mmap.close)
    stack.callback(arr.flush)
    return arr


def _prepare_covariance(covmat, covmat_type, nmax, nmax_max, stack, directory):
    """Return the degree-2..nmax covariance block as a full square matrix.

    Memmap inputs use a persistent CXX_<source>_nmax<N>.npy file, overwritten
    on each call. ``stack`` flushes and closes the mapping but keeps the file.
    Ordinary arrays stay in RAM unless a directory is explicitly requested.
    """
    if covmat_type == 'full' and nmax == nmax_max:
        return covmat
    n_sel = (nmax + 1)**2 - 4
    use_memmap = isinstance(covmat, np.memmap) or directory is not None
    out = None
    if use_memmap:
        filename = _matrix_path(covmat, directory, 'CXX', nmax)
        out = _persistent_memmap(stack, (n_sel, n_sel), covmat.dtype, filename)
    if covmat_type == 'upper':
        return decompress_symmetric_matrix(covmat, nmax=nmax, out=out)
    indices = np.flatnonzero(generate_CSnm(covmat.shape[0])[:, 1] <= nmax)
    if out is None:
        return covmat[np.ix_(indices, indices)]
    rows = max(1, _COVARIANCE_BATCH_BYTES // (covmat.shape[1] * covmat.itemsize))
    for first in range(0, indices.size, rows):
        out[first:first + rows] = covmat[indices[first:first + rows]][:, indices]
    return out


def _check_sorted(arr):
    """
    Check if an array is sorted in ascending or descending order.
    Raises a ValueError if the array is not sorted.
    """
    is_sorted = lambda a: (np.all(a[:-1] <= a[1:]) or np.all(a[:-1] >= a[1:]))
    if is_sorted(arr) == False:
        raise ValueError('array is not sorted')


def _normalize_radii(r, lat) -> np.ndarray:
    """Return one finite positive radius per latitude or scattered point."""
    r = np.asarray(r, dtype=float)
    lat_shape = np.shape(lat)
    if r.ndim == 0:
        r = np.full(lat_shape, r.item())
    elif r.shape != lat_shape:
        raise ValueError('r must be a scalar or an array of the same shape as lat')
    if not np.all(np.isfinite(r)) or np.any(r <= 0):
        raise ValueError('r must contain finite positive radii')
    return r


def gshs_point(pnt : ph.crd.PointSctr | ph.crd.PointGrid |None,shcs : ph.shc.Shc | np.ndarray,nmax : int, error : None|str = None,lat : np.ndarray | None = None,
               lon : np.ndarray | None = None,r : np.ndarray | float | int | None = None, ptype : str | None = None,
                quantity: str = 'potential',n_workers : int = 1, GM : float|None=None,R : float|None=None ,covmat_type: str|None=None,
                custom_degree_weights: Callable | None = None) -> np.ndarray:
    """Evaluate a spherical-harmonic model at scattered points or a grid.
    Spherical coordinates are expected in radians for latitude and longitude, and m for radius.
    Coordinates may be supplied either as pyharm.crd.PointSctr or pyharm.crd.PointGrid instances,
    or as separate arrays. If a point container is provided, the ``lat``, ``lon``, ``r``, and ``ptype``
    arguments must be omitted. If a point container is not provided, the coordinates must be supplied explicitly.

    Legendre evaluation uses ``plm`` when the maximum synthesis degree is
    below 1000 and ``xnum`` at degree 1000 and above.

    For full covariance propagation, disk-backed intermediate matrices remain
    as AT_<source>_nmax<N>.npy and CXX_<source>_nmax<N>.npy beside the covariance
    file (or in the working directory for an in-memory source). Existing files
    with those names are overwritten; the caller is responsible for deleting them.

    :param pnt: Point container to evaluate. If provided, ``lat``, ``lon``,
        ``r``, and ``ptype`` must be omitted. If ``None``, coordinates must be
        supplied explicitly.
    :type pnt: pyharm.crd.PointSctr or pyharm.crd.PointGrid or None
    :param shcs: Spherical-harmonic coefficient model. For ``error='full'``,
        provide a covariance matrix instead.
    :type shcs: pyharm.shc.Shc or numpy.ndarray
    :param nmax: Maximum spherical-harmonic degree to use, or ``None`` to use
        the maximum degree of the coefficient model.
    :type nmax: int or None
    :param error: Error-propagation mode. ``None`` returns field values,
        ``'variance_only'`` propagates coefficient variances, and ``'full'``
        propagates a full covariance matrix.
    :type error: str or None
    :param lat: Latitudes in radians when ``pnt`` is ``None``.
    :type lat: numpy.ndarray or None
    :param lon: Longitudes in radians when ``pnt`` is ``None``.
    :type lon: numpy.ndarray or None
    :param r: Finite positive radial coordinates in the model's units when
        ``pnt`` is ``None``. Both layouts accept a scalar or an array with
        the same shape as ``lat`` (one radius per latitude for grids).
    :type r: numpy.ndarray or float or int or None
    :param ptype: Input layout when ``pnt`` is ``None``. Use ``'sctr'`` or
        ``'scattered'`` for scattered points, or ``'grid'`` for a grid.
        Defaults to ``'sctr'`` when omitted.
    :type ptype: str or None
    :param n_workers: Number of worker threads to use for parallel
        computation. For ``error='full'``, this controls only design-matrix
        construction. Final covariance multiplication uses the existing BLAS
        and Dask threading settings independently of this parameter.
    :type n_workers: int
    :param GM: Gravitational parameter, required for full covariance
        propagation.
    :type GM: float or None
    :param R: Reference radius, required for full covariance propagation.
    :type R: float or None
    :param covmat_type: Covariance-matrix layout for ``error='full'``: use
        ``'full'`` for a full matrix or ``'upper'`` for its packed upper
        triangle. Required for full covariance propagation.
    :type covmat_type: str or None
    :param quantity: The physical quantity to evaluate. Must be one of
        ``'none'``, ``'potential'``, ``'gravity'``, ``'gravity_gradient'`` or ``'gravity_anomaly'``.
        This function does not remove the normal field from the coefficients;
        that correction must be made before calling it. With original
        coefficients, ``'potential'`` returns total potential. With
        coefficients corrected for the normal field, it returns disturbing
        potential. Use ``'gravity_gradient'`` only with corrected coefficients.
        To compute gravity disturbance rather than gravity anomaly, use
        ``'gravity'`` with corrected coefficients.
    :type quantity: str
    :param custom_degree_weights: Optional callable taking the degree array
        ``n = 0, ..., nmax`` and returning one multiplier per degree or a
        scalar. Only allowed with ``quantity='none'`` to avoid double
        scaling. Applied to both field synthesis and uncertainty propagation.
    :type custom_degree_weights: callable or None
    :return: Evaluated values. Scattered input returns a one-dimensional
        array; grid input returns an array with shape
        ``(lat.size, lon.size)``.
    :rtype: numpy.ndarray

    :raises ValueError: If mutually exclusive arguments are supplied, if
        ``pnt`` has an unsupported type, or if ``ptype`` has an unsupported
        value, or if custom degree weights are supplied with a quantity
        other than ``'none'``.
    """
    if custom_degree_weights is not None and quantity != 'none':
        raise ValueError("custom_degree_weights can only be used with quantity='none' to avoid double scaling")
    assert quantity in ('none','potential','gravity','gravity_gradient','gravity_anomaly'), 'Unsupported value for quantity'
    if isinstance(pnt,ph.crd.PointSctr):
        if (lat is not None) or (lon is not None) or (r is not None):
            raise ValueError('Cannot specify pnt and (lat,lon,r,ptype) too, they are mutually exclusive if pnt is given (lat,lon,r,ptype) must be all None')
        lat = pnt.lat
        lon = pnt.lon
        r = pnt.r
        f = _gshs_point_sctr(lat,lon,r,shcs,nmax,error,quantity,n_workers=n_workers,covmat_type=covmat_type,GM=GM,R=R,custom_degree_weights=custom_degree_weights)
    elif isinstance(pnt,ph.crd.PointGrid):
        if (lat is not None) or (lon is not None) or (r is not None):
            raise ValueError('Cannot specify pnt and (lat,lon,r,ptype) too, they are mutually exclusive if pnt is given (lat,lon,r,ptype) must be all None')
        lat = pnt.lat
        lon = pnt.lon
        r = pnt.r
        f = _gshs_point_grid(lat,lon,r,shcs,nmax,error,quantity,n_workers=n_workers,covmat_type=covmat_type,GM=GM,R=R,custom_degree_weights=custom_degree_weights)
    elif pnt is None:
        if ptype is None:
            ptype = 'sctr'
        if (lat is None) or (lon is None) or (r is None):
            raise ValueError()
        if ptype in ('scattered','sctr'):
            f = _gshs_point_sctr(lat,lon,r,shcs,nmax,error,quantity,n_workers=n_workers,covmat_type=covmat_type,GM=GM,R=R,custom_degree_weights=custom_degree_weights)
        elif ptype == 'grid':
            f = _gshs_point_grid(lat,lon,r,shcs,nmax,error,quantity,n_workers=n_workers,covmat_type=covmat_type,GM=GM,R=R,custom_degree_weights=custom_degree_weights)
        else:
            raise ValueError('Unsupported value for ptype')
    else:
        raise ValueError('Unsupported input data type for pnt')
    return f

def _gshs_point_sctr(lat : np.ndarray,lon : np.ndarray,r : np.ndarray | float | int,shcs : ph.shc.Shc | np.ndarray,nmax : int|None,error : None|str,quantity : str,n_workers : int = 1, covmat_type : None|str=None, GM : float|None=None, R : float|None=None, custom_degree_weights: Callable | None = None) -> np.ndarray:
    # Full covariance preserves the existing BLAS and Dask threading settings.
    if error == 'full':
        assert covmat_type is not None,'covmat_type must be specified'
        assert isinstance(shcs, np.ndarray),"covariance marix must be a numpy array"
        assert (GM is not None) and (R is not None), "GM and R must be specified for covariance matrix"
        return _gshs_point_err_covmat_serial(lat,lon,r,shcs,nmax,GM,R,quantity,type='sctr',covmat_type=covmat_type,n_workers=n_workers,custom_degree_weights=custom_degree_weights)

    r = _normalize_radii(r, lat)
    # The workers use NumPy BLAS and serial Legendre routines.
    with _numpy_blas_controller().limit(limits=1):
        def worker(lat_chunk, lon_chunk, r_chunk):
            if error in [None,'variance_only']:
                assert isinstance(shcs, ph.shc.Shc),"shcs must be a ph.shc.Shc object"
                error_bool: bool = True if error is not None else False
                return _gshs_point_serial(lat_chunk, lon_chunk, r_chunk, shcs, nmax, error_bool, quantity, type='sctr',custom_degree_weights=custom_degree_weights)
        if n_workers > 1:
            n_workers = min(n_workers, len(lat))
            print(f"Using {n_workers} threads for parallel computation.")
            lat_chunks = np.array_split(lat, n_workers)
            lon_chunks = np.array_split(lon, n_workers)
            r_chunks = np.array_split(r, n_workers)
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                results = executor.map(worker, lat_chunks, lon_chunks, r_chunks)
                return np.concatenate(list(results)) # type: ignore
        else:
            return worker(lat,lon,r) # type: ignore

def _gshs_point_grid(lat : np.ndarray,lon : np.ndarray,r : np.ndarray | float | int,shcs : ph.shc.Shc|np.ndarray,nmax : int|None,error : None|str,quantity : str,n_workers : int = 1, covmat_type : None|str=None, GM : float|None=None, R : float|None=None, custom_degree_weights: Callable | None = None) -> np.ndarray:
    # Full covariance preserves the existing BLAS and Dask threading settings.
    if error == 'full':
        assert covmat_type is not None,'covmat_type must be specified'
        assert isinstance(shcs, np.ndarray),"covariance marix must be a numpy array"
        assert (GM is not None) and (R is not None), "GM and R must be specified for covariance matrix"
        return _gshs_point_err_covmat_serial(lat,lon,r,shcs,nmax,GM,R,quantity,type='grid',covmat_type=covmat_type,n_workers=n_workers,custom_degree_weights=custom_degree_weights)

    r = _normalize_radii(r, lat)
    # The workers use NumPy BLAS and serial Legendre routines.
    with _numpy_blas_controller().limit(limits=1):
        def worker(lat_chunk, lon_chunk, r_chunk):
            if error in [None,'variance_only']:
                assert isinstance(shcs, ph.shc.Shc),"shcs must be a ph.shc.Shc object"
                error_bool: bool = True if error is not None else False
                return _gshs_point_serial(lat_chunk, lon_chunk, r_chunk, shcs, nmax, error_bool, quantity, type='grid',custom_degree_weights=custom_degree_weights)
        if n_workers > 1:
            n_workers = min(n_workers, len(lat))
            print(f"Using {n_workers} threads for parallel computation.")
            lat_chunks = np.array_split(lat, n_workers)
            lon_chunks = [lon for _ in range(n_workers)]
            r_chunks = np.array_split(r, n_workers)
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                results = executor.map(worker, lat_chunks, lon_chunks, r_chunks)
                return np.concatenate(list(results)) #type:ignore
        else:
            return worker(lat,lon,r) # type: ignore


def _get_factors(quantity : str,n : np.ndarray,GM : float,R : float,custom_degree_weights: Callable | None = None) -> tuple[float,np.ndarray,np.ndarray]:
    if custom_degree_weights is not None and quantity != 'none':
        raise ValueError("custom_degree_weights can only be used with quantity='none' to avoid double scaling")
    if quantity == 'none':
        tk = 1
        tf = np.ones(n.shape)
        tl = n
    elif quantity == 'potential':
        tk = GM / R
        tf = np.ones(n.shape)
        tl = n + 1
    elif quantity == 'gravity':
        tk = GM / R**2 * 1e5 # [mGal]
        tf = n + 1
        tl = n + 2
    elif quantity == 'gravity_anomaly':
        tk = GM / R**2 * 1e5 # [mGal]
        tf = n - 1
        tl = n + 2
    elif quantity == 'gravity_gradient':
        tk = GM / R**3 * 1e9 # [Eotvos]
        tf = (n + 1) * (n + 2)
        tl = n + 3
    else:
        raise ValueError('Unsupported value for quantity')
    if custom_degree_weights is not None:
        tf = tf * custom_degree_weights(n)
    return (tk, tf, tl)

def _gshs_point_serial(lat : np.ndarray,lon : np.ndarray,r : np.ndarray|float|int,shcs : ph.shc.Shc,nmax : int|None,error : bool,quantity : str,type : str, custom_degree_weights: Callable | None = None) -> np.ndarray:
    r = _normalize_radii(r, lat)
    if type == 'grid':
        _check_sorted(lat)
        _check_sorted(lon)

    # Get the reference radius and gravitational parameter from the model.
    R = shcs.r
    GM = shcs.mu
    # Select the requested maximum degree and truncate the model if necessary.
    if nmax is None:
        nmax = shcs.nmax
    if nmax < shcs.nmax:
        shcs = ph.shc.Shc.from_copy(shcs,nmax=nmax,nmax_shcs_out=nmax)
    elif nmax < shcs.nmax:
        raise ValueError('nmax must be greater than or equal to shcs.nmax')
    # Convert the coefficient vectors into degree/order matrices.
    C_nm_all, S_nm_all = _shcs_matrix_from_object(shcs)
    # use broadcasting instead of materializing repeated radius and degree matrices.
    # Prepare colatitudes, degrees, and radial scaling factors for all points.
    theRAD = np.pi / 2 - lat
    n = np.arange(nmax + 1)
    # accumulate each order immediately.
    # This avoids retaining four additional (number_of_points, nmax + 1) matrices for the longitude terms.
    if type == 'grid':
        field = np.zeros((len(lat), len(lon)))
    else:
        field = np.zeros(len(lat))
    cos_lon = np.cos(lon)
    sin_lon = np.sin(lon)
    cos_m_lon = np.ones(len(lon))
    sin_m_lon = np.zeros(len(lon))
    
    tk, tf, tl = _get_factors(quantity,n,GM,R,custom_degree_weights=custom_degree_weights)
    legendre_method = 'plm' if nmax < _LEGENDRE_XNUM_THRESHOLD else 'xnum'

    for m in range(0,nmax+1):
        # calculate only the valid triangular n >= m part.
        # Degrees below the order are identically zero.  Excluding them cuts
        # the Python/NumPy work and temporary array traffic roughly in half.
        degrees = n[m:]
        Cnm = C_nm_all[m:, m]
        Snm = S_nm_all[m:, m]
        TF = tf[None, :] * (R / r[:, None]) ** (tl[None, :]) # type: ignore
        # At high degrees, preserve tiny diagonal seeds to prevent
        # underflow rounding from producing spurious latitude bands.
        TFP = TF[:, m:] * assoc_legendre(degrees, theRAD, order=m, method=legendre_method)

        if error:
            TFP2 = TFP**2
            contribution_c = TFP2 @ (Cnm**2)
            contribution_s = TFP2 @ (Snm**2)
            if type == 'grid':
                field += np.outer(contribution_c, cos_m_lon**2) + np.outer(contribution_s, sin_m_lon**2)
            else:
                field += contribution_c * cos_m_lon**2 + contribution_s * sin_m_lon**2
        else:
            contribution_c = TFP @ Cnm
            contribution_s = TFP @ Snm
            if type == 'grid':
                field += np.outer(contribution_c, cos_m_lon) + np.outer(contribution_s, sin_m_lon)
            else:
                field += contribution_c * cos_m_lon + contribution_s * sin_m_lon

        # advance cos(m*lon) and sin(m*lon) by recurrence
        # instead of constructing full point-by-order trigonometric matrices.
        if m < nmax:
            next_cos_m_lon = cos_m_lon * cos_lon - sin_m_lon * sin_lon
            sin_m_lon = sin_m_lon * cos_lon + cos_m_lon * sin_lon
            cos_m_lon = next_cos_m_lon

    if error:
        field = np.sqrt(field)
    
    # Scale the field or its standard deviation by GM/R.
    return field * tk

def _gshs_point_err_covmat_serial(lat : np.ndarray,lon : np.ndarray,r : np.ndarray|float|int,covmat : np.ndarray,nmax : int|None, GM: float, R: float, quantity : str,type : str, covmat_type = 'full', n_workers: int = 1,custom_degree_weights: Callable | None = None) -> np.ndarray:
    """Propagate degree-2-and-higher coefficient covariance to standard deviations.

    Coefficients are ordered by order, degree, then cosine/sine. Packed upper
    triangles use row-major order. Grid radii are scalar or one per latitude;
    scattered radii are scalar or one per point.

    n_workers controls only AT construction. Final covariance multiplication
    preserves the existing BLAS and Dask threading settings. Chunked
    propagation submits the full AT and CXX arrays in one lazy Dask graph.
    AT uses AT_<source>_nmax<N>.npy at or above the chunking threshold.
    Prepared covariance matrices from memmap inputs use CXX_<source>_nmax<N>.npy.
    These are ordinary persistent files next to the source covariance; an
    in-memory source uses the current working directory for disk-backed AT.
    Existing files with those names are overwritten. Mappings are flushed and
    closed on success or failure, but files remain for the caller to delete.
    File creation errors propagate; the system temporary directory is never
    used. Calls targeting the same filenames must not run concurrently.
    The source covariance remains open and unchanged.
    """
    if type not in ('grid', 'sctr', 'scattered'):
        raise ValueError('Invalid value for `type`')
    if covmat_type not in ('full', 'upper'):
        raise ValueError('Invalid value for `covmat_type`')
    if isinstance(n_workers, (bool, np.bool_)) or not isinstance(n_workers, (int, np.integer)) or n_workers < 1:
        raise ValueError('n_workers must be a positive integer')
    n_workers = int(n_workers)

    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    if lat.ndim != 1 or lon.ndim != 1 or lat.size == 0 or lon.size == 0:
        raise ValueError('lat and lon must be non-empty one-dimensional arrays')
    if not np.all(np.isfinite(lat)) or not np.all(np.isfinite(lon)):
        raise ValueError('lat and lon must contain finite values')
    if type != 'grid' and lon.shape != lat.shape:
        raise ValueError('lat and lon must have the same shape for scattered points')

    r = _normalize_radii(r, lat)

    if type == 'grid':
        _check_sorted(lat)
        _check_sorted(lon)
        size = len(lat) * len(lon)
    else:
        size = len(lat)

    covmat = np.asanyarray(covmat)
    if not np.issubdtype(covmat.dtype, np.number) or np.iscomplexobj(covmat):
        raise ValueError('covmat must contain real numeric values')
    if covmat_type == 'full':
        if covmat.ndim != 2 or covmat.shape[0] != covmat.shape[1]:
            raise ValueError('A full covariance matrix must be two-dimensional and square')
        n_covmat = covmat.shape[0]
    else:
        if covmat.ndim != 1:
            raise ValueError('A packed upper covariance matrix must be one-dimensional')
        discriminant = 1 + 8 * covmat.size
        root = math.isqrt(discriminant)
        if root * root != discriminant:
            raise ValueError('Invalid size for a packed upper covariance matrix')
        n_covmat = (root - 1) // 2

    nmax_max = math.isqrt(n_covmat + 4) - 1
    if (nmax_max + 1)**2 != n_covmat + 4 or nmax_max < 2:
        raise ValueError('Incompatible size of covariance matrix')

    if nmax is None:
        nmax = nmax_max
    elif isinstance(nmax, (bool, np.bool_)) or not isinstance(nmax, (int, np.integer)):
        raise ValueError('nmax must be an integer or None')
    nmax = int(nmax)
    if nmax < 2:
        raise ValueError('nmax must be at least 2')
    if nmax > nmax_max:
        raise ValueError('Invalid value for nmax (too high)')

    n = np.arange(nmax + 1)
    tk, tf, tl = _get_factors(quantity,n,GM,R,custom_degree_weights=custom_degree_weights)

    directory = _source_dir(covmat)
    threshold = _ARRAY_CHUNK_THRESHOLD
    with ExitStack() as stack:
        print('Preparing covariance matrix ...')
        CXX = _prepare_covariance(covmat, covmat_type, nmax, nmax_max, stack, directory)
        n_covmat = CXX.shape[0]
        AT_shape = (size, n_covmat)
        chunk_AT = size * n_covmat * np.dtype(float).itemsize >= threshold
        if chunk_AT:
            AT = _persistent_memmap(stack, AT_shape, float,
                                    _matrix_path(covmat, directory, 'AT', nmax))
        else:
            AT = np.zeros(AT_shape)

        def fill_rows(indices):
            # Workers write disjoint row views of one AT; none receives CXX.
            start, stop = int(indices[0]), int(indices[-1]) + 1
            rows_per_lat = len(lon) if type == 'grid' else 1
            # Finish a bounded row region before touching the next one. Large
            # column sweeps through a memmap otherwise revisit evicted pages.
            if chunk_AT:
                bytes_per_lat = rows_per_lat * n_covmat * AT.itemsize
                rows_per_batch = max(1, _DESIGN_MATRIX_BATCH_BYTES // bytes_per_lat)
            else:
                rows_per_batch = stop - start
            for first in range(start, stop, rows_per_batch):
                last = min(first + rows_per_batch, stop)
                AT_chunk = AT[first * rows_per_lat:last * rows_per_lat]
                lon_chunk = lon if type == 'grid' else lon[first:last]
                _fill_design_matrix(AT_chunk,lat[first:last],lon_chunk,r[first:last],nmax,R,tf,tl,type)

        if n_workers > 1:
            design_workers = min(n_workers, len(lat))
            print(f"Using {design_workers} threads to build the design matrix.")
            with ThreadPoolExecutor(max_workers=design_workers) as executor:
                list(executor.map(fill_rows, np.array_split(np.arange(len(lat)), design_workers)))
        else:
            fill_rows(np.arange(len(lat)))
        if isinstance(AT, np.memmap):
            AT.flush()
        print('Computing design matrix finished. Multiplying with covariance matrix ...')
        # Reuse the single prepared CXX without copying/hashing its contents.
        if CXX.nbytes > threshold or chunk_AT:
            print('Using dask to chunk the full covariance and design matrices')
            CXX_da = da.from_array(_ArrayView(CXX), chunks=(2000, 2000), name=False, asarray=False) #type:ignore
            AT_da = da.from_array(_ArrayView(AT), chunks=(2000, 2000), name=False, asarray=False) #type:ignore
            # Let Dask schedule all point and coefficient chunks together.
            field_err_da = da.sum((AT_da @ CXX_da) * AT_da,axis=1)
            field_err = field_err_da.compute(scheduler='threads')
        else:
            field_err = np.sum((AT @ CXX) * AT,axis=1)
    if type == 'grid':
        field_err = field_err.reshape(len(lat),len(lon))
    return abs(tk) * np.sqrt(field_err)
    

def _fill_design_matrix(AT,lat,lon,r,nmax,R,tf,tl,type):
    """Fill a row view of AT using the original serial design-matrix formulas."""
    size = AT.shape[0]
    n = np.arange(nmax + 1)
    # Each row is a point; grid rows have longitude varying fastest.
    theRAD = np.pi / 2 - lat
    cos_lon = np.cos(lon)
    sin_lon = np.sin(lon)
    cos_m_lon = np.ones(len(lon))
    sin_m_lon = np.zeros(len(lon))

    TF = tf[None, :] * (R / r[:, None]) ** tl[None, :]
    legendre_method = 'plm' if nmax < _LEGENDRE_XNUM_THRESHOLD else 'xnum'
    start_col = 0
    for m in range(0,nmax+1):
        first_degree = max(2, m)
        degrees = n[first_degree:]
        if m>0:
            len_deg = len(degrees)*2
        else:
            len_deg = len(degrees)
        # Use the same degree-dependent method as coefficient synthesis.
        TFP = TF[:, first_degree:] * assoc_legendre(degrees, theRAD, order=m, method=legendre_method)
        if type == 'grid':
            if m>0:
                AT[:,start_col:start_col+len_deg:2] =  (TFP[:, None, :] * cos_m_lon[None, :, None]).reshape(size, len(degrees))
                AT[:,start_col+1:start_col+len_deg:2] =  (TFP[:, None, :] * sin_m_lon[None, :, None]).reshape(size, len(degrees))
            else:
                AT[:,start_col:start_col+len_deg] =  (TFP[:, None, :] * cos_m_lon[None, :, None]).reshape(size, len(degrees))
        else:
            if m>0:
                AT[:,start_col:start_col+len_deg:2] = TFP * cos_m_lon[:, None]
                AT[:,start_col+1:start_col+len_deg:2] = TFP * sin_m_lon[:, None]
            else:
                AT[:,start_col:start_col+len_deg] = TFP * cos_m_lon[:, None]
        # advance cos(m*lon) and sin(m*lon) by recurrence
        # instead of constructing full point-by-order trigonometric matrices.
        if m < nmax:
            next_cos_m_lon = cos_m_lon * cos_lon - sin_m_lon * sin_lon
            sin_m_lon = sin_m_lon * cos_lon + cos_m_lon * sin_lon
            cos_m_lon = next_cos_m_lon

        start_col += len_deg


def _shcs_matrix(shcs_arr: np.ndarray,nmax :int) -> np.ndarray:
    """Convert a 1D array of spherical harmonic coefficients into a 2D matrix.
    Input:  
        shcs_arr    : 1D numpy array of spherical harmonic coefficients of structure [C_00, C_10,C_n0,C_11,..,C_nn] or [S_00, S_10,S_n0,S_11,..,S_nn]
        nmax        : maximum degree of the spherical harmonic coefficients 
    Output:
        shcs_matrix : 2D numpy array of shape (nmax+1, nmax+1) containing the spherical harmonic coefficients
    """
    shcs_matrix = np.zeros((nmax+1,nmax+1))
    index = np.arange(0,nmax+1,1)
    n_index, m_index = np.meshgrid(index, index,indexing='ij')
    cond = n_index < m_index
    n_index[cond] = -1
    m_index[cond] = -1

    n_index = n_index.flatten(order='F')
    n_index = n_index[n_index >= 0]

    m_index = m_index.flatten(order='F')
    m_index = m_index[m_index >= 0]

    shcs_matrix[n_index,m_index] = shcs_arr
    return shcs_matrix

def _shcs_matrix_from_object(shcs: ph.shc.Shc) -> tuple[np.ndarray,np.ndarray]:
    """Convert a pyharm.shc.Shc object into degree/order matrices for C_nm and S_nm.
    Input:
        shcs: pyharm.shc.Shc object
    Output:
        C_nm: 2D numpy array of shape (nmax+1, nmax+1) containing the C_nm coefficients
        S_nm: 2D numpy array of shape (nmax+1, nmax+1) containing the S_nm coefficients 
    """
    C_nm = _shcs_matrix(shcs.c,shcs.nmax)
    S_nm = _shcs_matrix(shcs.s,shcs.nmax)
    return C_nm, S_nm


def decompress_symmetric_matrix(mat_sym: np.ndarray,mmap: str | None = None,nmax: int | None = None,out: np.ndarray | None = None) -> np.ndarray:
    """Expand a packed upper triangle to a full symmetric matrix.

    ``mmap`` is a file name for a new persistent memmap result; ``out`` is a
    preallocated destination array (e.g. a temporary memmap). Use at most one.
    """
    if mmap is not None and out is not None:
        raise ValueError("Specify at most one of mmap and out.")
    if mat_sym.ndim != 1:
        raise ValueError("mat_sym must be a 1D packed triangle.")
    # Recover matrix dimension using exact integer arithmetic.
    discriminant = 1 + 8 * mat_sym.size
    root = math.isqrt(discriminant)
    if root * root != discriminant:
        raise ValueError("Invalid size for symmetric matrix.")
    size = (root - 1) // 2
    if nmax is None:
        indices = np.arange(size, dtype=np.intp)
    else:
        CSnm = generate_CSnm(size)
        indices = np.flatnonzero(CSnm[:, 1] <= nmax)
    selected_size = indices.size
    shape = (selected_size, selected_size)
    if out is not None:
        if out.shape != shape:
            raise ValueError(f"out must have shape {shape}.")
        mat = out
    elif mmap is None:
        mat = np.empty(shape, dtype=mat_sym.dtype)
    else:
        if not isinstance(mmap, str):
            raise ValueError("mmap must be a string or None.")
        if selected_size == 0:
            raise ValueError("Cannot memory-map an empty matrix.")
        mat = np.memmap(mmap, dtype=mat_sym.dtype, mode="w+", shape=shape)
    for k, i in enumerate(indices):
        i = int(i)
        # Start of original row i in the packed upper triangle.
        row_start = i * size - i * (i - 1) // 2
        # Extract only retained columns on or above the diagonal.
        values = mat_sym[row_start + indices[k:] - i]
        mat[k, k:] = values
        mat[k:, k] = values
    if isinstance(mat, np.memmap):
        mat.flush()
    return mat

def generate_CSnm(n_covmat: int) -> np.ndarray:
    """
    Generate [CS, n, m] indices ordered by m, n, CS.
    CS = 0: cosine
    CS = 1: sine
    Assumes complete spherical harmonics from nmin to nmax.
    """
    nmax = math.sqrt( n_covmat + 4) - 1
    if math.isclose(nmax,int(nmax)):
        nmax = int(nmax)
    else:
        raise ValueError('Incorrect size for covariance matrix')
    # Generate all valid (m, n) pairs, ordered by m then n
    m, n = np.triu_indices(nmax + 1)
    valid = n >= 2
    m, n = m[valid], n[valid]
    # m=0: only C; m>0: C followed by S
    repeats = 1 + (m > 0)
    CSnm = np.empty((n_covmat, 3), dtype=np.int16)
    CSnm[:, 1] = np.repeat(n, repeats)
    CSnm[:, 2] = np.repeat(m, repeats)
    CSnm[:, 0] = 0
    # Mark sine coefficients
    starts = np.cumsum(repeats) - repeats
    CSnm[starts[m > 0] + 1, 0] = 1
    return CSnm
