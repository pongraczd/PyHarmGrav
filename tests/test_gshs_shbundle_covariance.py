"""Run with python -m unittest discover -s tests -v."""

from contextlib import ExitStack, chdir, contextmanager
from concurrent.futures import ThreadPoolExecutor
import errno
from pathlib import Path
import tempfile
import threading
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import pyharm as ph
from threadpoolctl import LibController

from pyharmgrav import gshs_shbundle as synthesis


class CovarianceDesignMatrixTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(chdir(self.directory))
        rng = np.random.default_rng(42)
        matrix = rng.normal(size=(12, 12))
        self.covariance = matrix @ matrix.T + np.eye(12)
        self.lat = np.linspace(-1.0, 1.0, 7)
        self.lon = np.linspace(-2.0, 2.0, 7)

    def evaluate(self, covariance, degree, layout='sctr', workers=3, covmat_type='full'):
        return synthesis.gshs_point(
            None, covariance, degree, error='full',
            lat=self.lat, lon=self.lon, r=np.full(self.lat.shape, 1.1),
            ptype=layout, quantity='none', n_workers=workers,
            GM=1.0, R=1.0, covmat_type=covmat_type,
        )

    @contextmanager
    def mapped(self, values, readonly=False):
        with tempfile.TemporaryDirectory() as directory:
            source = np.memmap(
                Path(directory) / 'input.dat', dtype=values.dtype,
                mode='w+', shape=values.shape,
            )
            source[:] = values
            source.flush()
            if readonly:
                source._mmap.close()
                source = np.memmap(
                    Path(directory) / 'input.dat', dtype=values.dtype,
                    mode='r', shape=values.shape,
                )
            try:
                yield source
            finally:
                source._mmap.close()

    @contextmanager
    def tracked_persistent_maps(self):
        paths, mappings = [], []
        original_map = synthesis._persistent_memmap
        lock = threading.Lock()

        def persistent_map(*args, **kwargs):
            mapping = original_map(*args, **kwargs)
            with lock:
                paths.append(Path(mapping.filename))
                mappings.append(mapping)
            return mapping

        with patch.object(synthesis, '_persistent_memmap', side_effect=persistent_map):
            yield paths, mappings

    def assert_persistent_maps_closed(self, paths, mappings):
        self.assertTrue(paths)
        self.assertEqual(len(paths), len(mappings))
        self.assertTrue(all(mapping._mmap.closed for mapping in mappings))
        self.assertTrue(all(path.is_file() for path in paths))
        for path, mapping in zip(paths, mappings):
            reopened = np.load(path)
            self.assertEqual(reopened.shape, mapping.shape)
            self.assertEqual(reopened.dtype, mapping.dtype)

    def test_reduced_covariance_files_persist_and_are_overwritten(self):
        covariance = np.eye(21)
        for storage in ('full', 'upper'):
            values = covariance if storage == 'full' else covariance[np.triu_indices(21)]
            with self.mapped(values, readonly=True) as source:
                directory = Path(source.filename).parent
                written = set(directory.iterdir())
                for degree in (2, 3, 2):
                    with self.subTest(storage=storage, degree=degree):
                        expected = self.evaluate(values, degree, 'grid', covmat_type=storage)
                        output = directory / f'CXX_input_nmax{degree}.npy'
                        output.write_bytes(b'An old file to truncate' * 1000)
                        with self.tracked_persistent_maps() as (paths, mappings):
                            actual = self.evaluate(source, degree, 'grid', covmat_type=storage)
                        self.assertEqual(paths, [output])
                        self.assert_persistent_maps_closed(paths, mappings)
                        np.testing.assert_array_equal(np.load(output), np.eye((degree + 1)**2 - 4))
                        self.assertLess(output.stat().st_size, 10000)
                        written.add(output)
                        self.assertEqual(set(directory.iterdir()), written)
                        np.testing.assert_allclose(actual, expected, rtol=1e-13)
                        self.assertFalse(source._mmap.closed)
                        np.testing.assert_array_equal(source, values)

    def test_persistent_maps_are_closed_and_retained_after_failures(self):
        for storage in ('full', 'upper'):
            values = self.covariance if storage == 'full' else self.covariance[np.triu_indices(12)]
            for stage in ('preparation', 'construction', 'propagation'):
                with self.subTest(storage=storage, stage=stage), self.mapped(values, readonly=True) as source:
                    directory = Path(source.filename).parent
                    before = set(directory.iterdir())
                    if stage == 'preparation':
                        target = 'generate_CSnm' if storage == 'full' else 'decompress_symmetric_matrix'
                        fail = patch.object(synthesis, target, side_effect=RuntimeError(stage))
                    elif stage == 'construction':
                        fail = patch.object(synthesis, '_fill_design_matrix', side_effect=RuntimeError(stage))
                    else:
                        fail = patch.object(synthesis.da.Array, 'compute', side_effect=RuntimeError(stage))
                    with self.tracked_persistent_maps() as (paths, mappings):
                        with patch.object(synthesis, '_ARRAY_CHUNK_THRESHOLD', 1), fail:
                            with self.assertRaisesRegex(RuntimeError, stage):
                                self.evaluate(source, 2, covmat_type=storage)
                    self.assertEqual(len(paths), 1 if stage == 'preparation' else 2)
                    self.assert_persistent_maps_closed(paths, mappings)
                    self.assertEqual(set(directory.iterdir()), before | set(paths))
                    self.assertFalse(source._mmap.closed)
                    np.testing.assert_array_equal(source, values)

    def test_different_degrees_use_different_covariance_files_concurrently(self):
        covariance = np.eye(21)
        original_prepare = synthesis._prepare_covariance
        for storage in ('full', 'upper'):
            values = covariance if storage == 'full' else covariance[np.triu_indices(21)]
            expected = [self.evaluate(values, degree, covmat_type=storage) for degree in (2, 3)]
            barrier = threading.Barrier(2)

            def prepare(*args, **kwargs):
                result = original_prepare(*args, **kwargs)
                self.assertIsInstance(result, np.memmap)
                barrier.wait(timeout=10)
                return result

            with self.subTest(storage=storage), self.mapped(values, readonly=True) as source:
                directory = Path(source.filename).parent
                before = set(directory.iterdir())
                with self.tracked_persistent_maps() as (paths, mappings):
                    with patch.object(synthesis, '_prepare_covariance', side_effect=prepare):
                        with ThreadPoolExecutor(max_workers=2) as executor:
                            futures = [executor.submit(self.evaluate, source, degree, workers=1, covmat_type=storage) for degree in (2, 3)]
                            actual = [future.result(timeout=15) for future in futures]
                self.assertEqual(len(paths), 2)
                self.assertEqual({path.name for path in paths}, {'CXX_input_nmax2.npy', 'CXX_input_nmax3.npy'})
                self.assert_persistent_maps_closed(paths, mappings)
                for result, reference in zip(actual, expected):
                    np.testing.assert_allclose(result, reference, rtol=1e-13)
                self.assertEqual(set(directory.iterdir()), before | set(paths))
                self.assertFalse(source._mmap.closed)
                np.testing.assert_array_equal(source, values)

    def test_design_matrix_uses_covariance_directory_without_writability_check(self):
        for storage in ('full', 'upper'):
            values = self.covariance if storage == 'full' else self.covariance[np.triu_indices(12)]
            for degree in (2, 3):
                expected = self.evaluate(values, degree, 'grid', covmat_type=storage)
                with self.subTest(storage=storage, degree=degree), self.mapped(values, readonly=True) as source:
                    directory = Path(source.filename).parent
                    before = set(directory.iterdir())
                    with self.tracked_persistent_maps() as (paths, mappings):
                        with patch.object(synthesis.os, 'access', return_value=False) as access, \
                                patch.object(synthesis, '_ARRAY_CHUNK_THRESHOLD', 1):
                            actual = self.evaluate(source, degree, 'grid', covmat_type=storage)
                    access.assert_not_called()
                    self.assertEqual(len(mappings), 1 if storage == 'full' and degree == 3 else 2)
                    self.assertEqual(paths[-1].name, f'AT_input_nmax{degree}.npy')
                    self.assertEqual(mappings[-1].shape, (self.lat.size * self.lon.size, (degree + 1)**2 - 4))
                    self.assertTrue(all(path.parent == directory for path in paths))
                    self.assert_persistent_maps_closed(paths, mappings)
                    self.assertEqual(set(directory.iterdir()), before | set(paths))
                    np.testing.assert_allclose(actual, expected, rtol=1e-13)
                    self.assertFalse(source._mmap.closed)
                    np.testing.assert_array_equal(source, values)

    def test_permission_error_propagates_without_temp_directory_fallback(self):
        error = PermissionError(errno.EACCES, 'Access denied')
        for storage in ('full', 'upper'):
            values = self.covariance if storage == 'full' else self.covariance[np.triu_indices(12)]
            with self.subTest(storage=storage), self.mapped(values, readonly=True) as source:
                directory = Path(source.filename).parent
                before = set(directory.iterdir())
                with patch.object(np.lib.format, 'open_memmap', side_effect=error) as create, \
                        patch.object(tempfile, 'TemporaryFile', side_effect=AssertionError('No temporary files')):
                    with self.assertRaises(PermissionError) as caught:
                        self.evaluate(source, 2, 'grid', covmat_type=storage)
                self.assertIs(caught.exception, error)
                create.assert_called_once()
                self.assertEqual(Path(create.call_args.args[0]).parent, directory)
                self.assertEqual(set(directory.iterdir()), before)
                self.assertFalse(source._mmap.closed)
                np.testing.assert_array_equal(source, values)

    def test_file_creation_errors_are_not_retried(self):
        error = OSError(errno.ENOSPC, 'No space left on device')
        with ExitStack() as stack, patch.object(np.lib.format, 'open_memmap', side_effect=error) as create:
            with self.assertRaises(OSError) as caught:
                synthesis._persistent_memmap(stack, (5, 5), float, 'matrix.npy')
        self.assertIs(caught.exception, error)
        create.assert_called_once()

    def test_in_memory_covariance_uses_cwd_and_overwrites_design_file(self):
        output = self.directory / 'AT_covariance_nmax3.npy'
        previous_size = None
        for layout in ('grid', 'sctr'):
            expected = self.evaluate(self.covariance, 3, layout)
            with patch.object(synthesis, '_ARRAY_CHUNK_THRESHOLD', 1), \
                    patch.object(tempfile, 'TemporaryFile', side_effect=AssertionError('No temporary files')), \
                    patch.object(tempfile, 'gettempdir', side_effect=AssertionError('No default temp directory')):
                actual = self.evaluate(self.covariance, 3, layout)
            design = np.load(output)
            self.assertEqual(design.shape, (expected.size, 12))
            np.testing.assert_allclose(np.sqrt(np.sum((design @ self.covariance) * design, axis=1)), actual.ravel(), rtol=1e-13)
            np.testing.assert_allclose(actual, expected, rtol=1e-13)
            if previous_size is not None:
                self.assertLess(output.stat().st_size, previous_size)
            previous_size = output.stat().st_size

    def test_full_packed_and_truncated_results_match(self):
        packed = self.covariance[np.triu_indices(12)]
        for layout in ('sctr', 'grid'):
            for degree in (None, 2, 3):
                retained = synthesis.generate_CSnm(12)[:, 1] <= (degree or 3)
                selected = self.covariance[np.ix_(retained, retained)]
                expected = self.evaluate(selected, None, layout, workers=1)
                for storage, values in (('full', self.covariance), ('upper', packed)):
                    for mapped in (False, True):
                        with self.subTest(layout=layout, degree=degree, storage=storage, mapped=mapped):
                            if mapped:
                                with self.mapped(values) as source:
                                    actual = self.evaluate(source, degree, layout, covmat_type=storage)
                                    np.testing.assert_array_equal(source, values)
                            else:
                                actual = self.evaluate(values, degree, layout, covmat_type=storage)
                            np.testing.assert_allclose(actual, expected, rtol=1e-13)

    def test_identity_covariance_matches_addition_theorem(self):
        for degree in (2, 3):
            for layout in ('sctr', 'grid'):
                with self.subTest(degree=degree, layout=layout):
                    result = synthesis.gshs_point(
                        None, np.eye(12), degree, error='full',
                        lat=self.lat, lon=self.lon, r=1.0, ptype=layout,
                        quantity='none', n_workers=3,
                        GM=1.0, R=1.0, covmat_type='full',
                    )
                    expected = np.sqrt(sum(2*n + 1 for n in range(2, degree + 1)))
                    np.testing.assert_allclose(result, expected, rtol=1e-13)

    def test_covariance_matches_original_coefficient_synthesis(self):
        # Build an independent design matrix using coefficient synthesis,
        # then apply the original sqrt(diag(A C A.T)) formula.
        radii = np.linspace(1.05, 1.2, self.lat.size)
        for layout in ('sctr', 'grid'):
            lon = self.lon if layout == 'sctr' else self.lon[:4]
            for degree in (2, 3):
                indices = synthesis.generate_CSnm(12)
                retained = indices[:, 1] <= degree
                covariance = self.covariance[np.ix_(retained, retained)]
                for quantity in ('none', 'potential', 'gravity', 'gravity_anomaly', 'gravity_gradient'):
                    with self.subTest(layout=layout, degree=degree, quantity=quantity):
                        columns = []
                        for cs, n, m in indices[retained]:
                            model = ph.shc.Shc.from_zeros(degree, mu=2.0, r=1.0)
                            model.set_coeffs(int(n), int(m), c=float(cs == 0), s=float(cs == 1))
                            field = synthesis._gshs_point_serial(
                                self.lat, lon, radii, model, degree, False, quantity, layout,
                            )
                            columns.append(field.ravel())
                        design = np.stack(columns, axis=1)
                        expected = np.sqrt(np.einsum('ij,jk,ik->i', design, covariance, design))
                        actual = synthesis.gshs_point(
                            None, self.covariance, degree, error='full',
                            lat=self.lat, lon=lon, r=radii, ptype=layout,
                            quantity=quantity, n_workers=3, GM=2.0, R=1.0, covmat_type='full',
                        )
                        np.testing.assert_allclose(actual.ravel(), expected, rtol=1e-13)

    def test_only_design_matrix_is_dispatched_to_workers(self):
        original_fill = synthesis._fill_design_matrix
        original_sum = np.sum
        caller = threading.get_ident()
        for layout in ('sctr', 'grid'):
            for storage in ('full', 'upper'):
                with self.subTest(layout=layout, storage=storage):
                    values = self.covariance if storage == 'full' else self.covariance[np.triu_indices(12)]
                    views = []

                    def fill(matrix, *args):
                        self.assertNotEqual(threading.get_ident(), caller)
                        views.append(matrix)
                        return original_fill(matrix, *args)

                    def propagate(*args, **kwargs):
                        self.assertEqual(threading.get_ident(), caller)
                        self.assertEqual(len(views), 3)
                        return original_sum(*args, **kwargs)

                    with patch.object(synthesis, '_gshs_point_err_covmat_serial', wraps=synthesis._gshs_point_err_covmat_serial) as solve, \
                            patch.object(synthesis, 'decompress_symmetric_matrix', wraps=synthesis.decompress_symmetric_matrix) as unpack, \
                            patch.object(synthesis, '_fill_design_matrix', side_effect=fill), \
                            patch.object(np, 'sum', side_effect=propagate) as contract:
                        self.evaluate(values, 2, layout, covmat_type=storage)
                    self.assertEqual(solve.call_count, 1)
                    self.assertEqual(unpack.call_count, int(storage == 'upper'))
                    self.assertEqual(contract.call_count, 1)
                    self.assertTrue(all(view.base is views[0].base for view in views))
                    self.assertEqual(sum(view.shape[0] for view in views), self.lat.size * (self.lon.size if layout == 'grid' else 1))
                    for i, view in enumerate(views):
                        for other in views[i + 1:]:
                            self.assertFalse(np.shares_memory(view, other))

    def test_native_covariance_is_used_once_on_caller(self):
        calls = []

        class TrackedCovariance(np.ndarray):
            def __rmatmul__(self, design):
                calls.append((threading.get_ident(), self))
                return design @ np.asarray(self)

        covariance = self.covariance.view(TrackedCovariance)
        self.evaluate(covariance, None)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], threading.get_ident())
        self.assertIs(calls[0][1], covariance)
        np.testing.assert_array_equal(covariance, self.covariance)

    def test_full_covariance_preserves_blas_threads_and_other_modes_limit_them(self):
        controller = synthesis._numpy_blas_controller()

        def blas_threads():
            return {info['filepath']: info['num_threads'] for info in controller.info()}

        original_serial = synthesis._gshs_point_serial
        test = self
        with controller.limit(limits=2):
            configured = blas_threads()
            self.assertTrue(configured)
            self.assertTrue(all(count == 2 for count in configured.values()))

            class TrackedCovariance(np.ndarray):
                def __rmatmul__(self, design):
                    test.assertEqual(blas_threads(), configured)
                    return design @ np.asarray(self)

            covariance = self.covariance.view(TrackedCovariance)
            for layout in ('sctr', 'grid'):
                for workers in (1, 3):
                    with self.subTest(error='full', layout=layout, workers=workers):
                        with patch.object(synthesis, '_numpy_blas_controller', side_effect=AssertionError('Full covariance must not control BLAS threads')):
                            self.evaluate(covariance, None, layout, workers)
                        self.assertEqual(blas_threads(), configured)

            def serial(*args, **kwargs):
                self.assertTrue(all(count == 1 for count in blas_threads().values()))
                return original_serial(*args, **kwargs)

            model = ph.shc.Shc.from_zeros(3, mu=1.0, r=1.0)
            model.c[:] = 0.1
            with patch.object(synthesis, '_gshs_point_serial', side_effect=serial):
                for layout in ('sctr', 'grid'):
                    for error in (None, 'variance_only'):
                        with self.subTest(error=error, layout=layout):
                            synthesis.gshs_point(
                                None, model, 3, error=error, lat=self.lat, lon=self.lon,
                                r=np.ones(self.lat.shape), ptype=layout, quantity='none', n_workers=3,
                            )
                            self.assertEqual(blas_threads(), configured)

    def test_worker_failure_prevents_covariance_propagation(self):
        with patch.object(synthesis, '_fill_design_matrix', side_effect=RuntimeError('AT failed')), \
                patch.object(np, 'sum', wraps=np.sum) as contract:
            with self.assertRaisesRegex(RuntimeError, 'AT failed'):
                self.evaluate(self.covariance, 3)
            contract.assert_not_called()

    def test_design_matrix_storage_switches_at_threshold(self):
        original_fill = synthesis._fill_design_matrix
        for layout in ('sctr', 'grid'):
            expected = self.evaluate(self.covariance, 3, layout, workers=1)
            point_count = self.lat.size * (self.lon.size if layout == 'grid' else 1)
            design_nbytes = point_count * 12 * np.dtype(float).itemsize
            for threshold in (design_nbytes, design_nbytes + 1):
                with self.subTest(layout=layout, threshold=threshold):
                    matrices = []

                    def fill(matrix, *args):
                        matrices.append(matrix)
                        self.assertEqual(isinstance(matrix, np.memmap), threshold == design_nbytes)
                        return original_fill(matrix, *args)

                    with patch.object(synthesis, '_ARRAY_CHUNK_THRESHOLD', threshold), \
                            patch.object(synthesis, '_fill_design_matrix', side_effect=fill):
                        actual = self.evaluate(self.covariance, 3, layout, workers=1)
                    np.testing.assert_allclose(actual, expected, rtol=1e-13)
                    if threshold == design_nbytes:
                        self.assertTrue(matrices[0]._mmap.closed)

    def test_mapped_design_matrix_matches_numpy_without_full_copy(self):
        original_fill = synthesis._fill_design_matrix
        for layout in ('sctr', 'grid'):
            for workers in (1, 3):
                for storage in ('full', 'upper'):
                    with self.subTest(layout=layout, workers=workers, storage=storage):
                        values = self.covariance if storage == 'full' else self.covariance[np.triu_indices(12)]
                        expected = self.evaluate(values, 2, layout, workers=1, covmat_type=storage)

                        def fill(matrix, *args):
                            self.assertIsInstance(matrix, np.memmap)
                            self.assertFalse(matrix._mmap.closed)
                            return original_fill(matrix, *args)

                        with self.tracked_persistent_maps() as (paths, mappings):
                            with patch.object(synthesis, '_ARRAY_CHUNK_THRESHOLD', 1), \
                                    patch.object(synthesis, '_fill_design_matrix', side_effect=fill), \
                                    patch.object(np.memmap, 'copy', side_effect=AssertionError('AT copied into RAM')):
                                actual = self.evaluate(values, 2, layout, workers=workers, covmat_type=storage)
                        np.testing.assert_allclose(actual, expected, rtol=1e-13)
                        self.assertEqual(paths, [self.directory / 'AT_covariance_nmax2.npy'])
                        self.assert_persistent_maps_closed(paths, mappings)

    def test_large_design_matrix_is_chunked_even_with_small_covariance(self):
        # 49 x 12 design values exceed 2 KiB; the 12 x 12 covariance does not.
        expected = self.evaluate(self.covariance, 3, 'grid', workers=1)
        original_from_array = synthesis.da.from_array

        def from_array(array, **kwargs):
            # Exercise multiple row and coefficient chunks with this small fixture.
            kwargs['chunks'] = (3, 2)
            return original_from_array(array, **kwargs)

        with patch.object(synthesis, '_ARRAY_CHUNK_THRESHOLD', 2048), \
                patch.object(synthesis.da, 'from_array', side_effect=from_array) as wrap:
            actual = self.evaluate(self.covariance, 3, 'grid')
        np.testing.assert_allclose(actual, expected, rtol=1e-13)
        self.assertEqual(wrap.call_count, 2)
        self.assertIs(wrap.call_args_list[0].args[0].array, self.covariance)
        self.assertIsInstance(wrap.call_args_list[1].args[0].array, np.memmap)
        self.assertTrue(wrap.call_args_list[1].args[0].array._mmap.closed)

    def test_mapped_design_matrix_is_retained_after_failure(self):
        original_fill = synthesis._fill_design_matrix
        for stage in ('construction', 'propagation'):
            with self.subTest(stage=stage):
                def fill(matrix, *args):
                    if stage == 'construction':
                        raise RuntimeError('construction failed')
                    return original_fill(matrix, *args)

                with self.tracked_persistent_maps() as (paths, mappings):
                    with patch.object(synthesis, '_ARRAY_CHUNK_THRESHOLD', 1), \
                            patch.object(synthesis, '_fill_design_matrix', side_effect=fill), \
                            patch.object(synthesis.da.Array, 'compute', side_effect=RuntimeError('propagation failed')):
                        with self.assertRaisesRegex(RuntimeError, stage + ' failed'):
                            self.evaluate(self.covariance, 3)
                self.assertEqual(paths, [self.directory / 'AT_covariance_nmax3.npy'])
                self.assert_persistent_maps_closed(paths, mappings)

    def test_mapped_covariance_and_design_are_not_copied(self):
        expected = self.evaluate(self.covariance, 3, 'grid', workers=1)
        original_from_array = synthesis.da.from_array
        with self.mapped(self.covariance) as covariance:
            with patch.object(synthesis, '_ARRAY_CHUNK_THRESHOLD', 1), \
                    patch.object(synthesis.da, 'from_array', wraps=original_from_array) as wrap, \
                    patch.object(np.memmap, 'copy', side_effect=AssertionError('Full mapping copied into RAM')):
                actual = self.evaluate(covariance, 3, 'grid')
            self.assertIs(wrap.call_args_list[0].args[0].array, covariance)
            self.assertIsInstance(wrap.call_args_list[1].args[0].array, np.memmap)
            np.testing.assert_array_equal(covariance, self.covariance)
            self.assertFalse(covariance._mmap.closed)
        np.testing.assert_allclose(actual, expected, rtol=1e-13)

    def test_mapped_design_is_built_in_bounded_row_batches(self):
        original_fill = synthesis._fill_design_matrix
        for layout in ('sctr', 'grid'):
            for workers in (1, 3):
                with self.subTest(layout=layout, workers=workers):
                    expected = self.evaluate(self.covariance, 3, layout, workers=1)
                    row_counts = []

                    def fill(matrix, *args):
                        self.assertIsInstance(matrix, np.memmap)
                        row_counts.append(matrix.shape[0])
                        return original_fill(matrix, *args)

                    with patch.object(synthesis, '_ARRAY_CHUNK_THRESHOLD', 1), \
                            patch.object(synthesis, '_DESIGN_MATRIX_BATCH_BYTES', 2 * 12 * 8), \
                            patch.object(synthesis, '_fill_design_matrix', side_effect=fill):
                        actual = self.evaluate(self.covariance, 3, layout, workers=workers)
                    # Grids preserve whole latitude rows, even if a row exceeds the budget.
                    self.assertLessEqual(max(row_counts), self.lon.size if layout == 'grid' else 2)
                    self.assertEqual(sum(row_counts), expected.size)
                    np.testing.assert_allclose(actual, expected, rtol=1e-13)

    def test_full_dask_graph_preserves_thread_settings_independently_of_design_workers(self):
        original_compute = synthesis.da.Array.compute
        original_from_array = synthesis.da.from_array
        # Scattered AT stays in RAM while grid AT is disk-backed. Both must
        # enter the full graph alongside CXX and use a single compute call.
        for layout in ('sctr', 'grid'):
            for workers in (1, 3):
                with self.subTest(layout=layout, workers=workers):
                    expected = self.evaluate(self.covariance, 3, layout, workers=1)
                    computations = []
                    wrapped = []

                    def from_array(array, **kwargs):
                        wrapped.append(array.array)
                        kwargs['chunks'] = (3, 2)
                        return original_from_array(array, **kwargs)

                    def compute(array, **kwargs):
                        self.assertEqual(kwargs, {'scheduler': 'threads'})
                        self.assertEqual(controller.info(), configured)
                        self.assertEqual(array.shape, (expected.size,))
                        self.assertGreater(array.numblocks[0], 1)
                        computations.append(array.shape[0])
                        return original_compute(array, **kwargs)

                    controller = synthesis._numpy_blas_controller()
                    with controller.limit(limits=2):
                        configured = controller.info()
                        with patch.object(synthesis, '_ARRAY_CHUNK_THRESHOLD', 1024), \
                                patch.object(synthesis, '_numpy_blas_controller', side_effect=AssertionError('Full covariance must not control BLAS threads')), \
                                patch.object(synthesis.da, 'from_array', side_effect=from_array), \
                                patch.object(synthesis.da.Array, 'compute', new=compute):
                            actual = self.evaluate(self.covariance, 3, layout, workers=workers)
                        self.assertEqual(controller.info(), configured)
                    self.assertEqual(computations, [expected.size])
                    self.assertEqual(len(wrapped), 2)
                    self.assertIs(wrapped[0], self.covariance)
                    self.assertEqual(wrapped[1].shape, (expected.size, 12))
                    self.assertEqual(isinstance(wrapped[1], np.memmap), layout == 'grid')
                    np.testing.assert_allclose(actual, expected, rtol=1e-13)

    def test_thread_limits_do_not_query_unrelated_native_libraries(self):
        allowed = {lib.filepath for lib in synthesis._numpy_blas_controller().lib_controllers}
        original_info = LibController.info

        def info(lib):
            self.assertIn(lib.filepath, allowed, 'Queried an unrelated native library')
            return original_info(lib)

        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            with patch.object(LibController, 'info', new=info):
                for threshold in (1, synthesis._ARRAY_CHUNK_THRESHOLD):
                    with self.subTest(threshold=threshold), \
                            patch.object(synthesis, '_ARRAY_CHUNK_THRESHOLD', threshold):
                        self.evaluate(self.covariance, 3, 'grid')
                model = ph.shc.Shc.from_zeros(3, mu=1.0, r=1.0)
                for layout in ('sctr', 'grid'):
                    for error in (None, 'variance_only'):
                        synthesis.gshs_point(
                            None, model, 3, error=error, lat=self.lat, lon=self.lon,
                            r=np.full(self.lat.shape, 1.1), ptype=layout, quantity='none', n_workers=3,
                        )

    def test_worker_count_is_capped_at_latitude_count(self):
        expected = self.evaluate(self.covariance, 3, workers=1)
        with patch.object(synthesis, 'ThreadPoolExecutor', wraps=synthesis.ThreadPoolExecutor) as pool:
            actual = self.evaluate(self.covariance, 3, workers=20)
        self.assertEqual(pool.call_args.kwargs['max_workers'], self.lat.size)
        np.testing.assert_allclose(actual, expected, rtol=1e-13)

    def test_field_and_variance_paths_still_match_between_worker_counts(self):
        model = ph.shc.Shc.from_zeros(3, mu=1.0, r=1.0)
        model.c[:] = np.linspace(0.1, 0.3, model.c.size)
        model.s[:] = np.linspace(0.2, 0.4, model.s.size)
        for layout in ('sctr', 'grid'):
            for error in (None, 'variance_only'):
                with self.subTest(layout=layout, error=error):
                    args = dict(
                        lat=self.lat, lon=self.lon, r=np.ones(self.lat.shape),
                        ptype=layout, quantity='none', error=error,
                    )
                    serial = synthesis.gshs_point(None, model, 3, n_workers=1, **args)
                    parallel = synthesis.gshs_point(None, model, 3, n_workers=3, **args)
                    np.testing.assert_allclose(parallel, serial, rtol=1e-13)


class RadiusNormalizationTests(unittest.TestCase):
    def setUp(self):
        self.lat = np.linspace(-1.0, 1.0, 7)
        self.model = ph.shc.Shc.from_zeros(3, mu=2.0, r=1.0)
        self.model.c[:] = np.linspace(0.1, 0.3, self.model.c.size)
        self.model.s[:] = np.linspace(0.2, 0.4, self.model.s.size)

    def evaluate(self, radius, layout, error, workers):
        lon = np.linspace(-2.0, 2.0, 5 if layout == 'grid' else self.lat.size)
        return synthesis.gshs_point(
            None, np.eye(12) if error == 'full' else self.model, 3,
            error=error, lat=self.lat, lon=lon, r=radius, ptype=layout,
            quantity='potential', n_workers=workers, GM=2.0, R=1.0,
            covmat_type='full' if error == 'full' else None,
        )

    def test_scalar_radii_match_arrays_in_all_modes_and_worker_counts(self):
        radii = (1.1, 2, np.float32(1.1), np.float64(1.1), np.int32(2), np.int64(2), np.array(1.1), np.array(2))
        for layout in ('sctr', 'grid'):
            for error in (None, 'variance_only', 'full'):
                for radius in radii:
                    expected = self.evaluate(np.full(self.lat.shape, np.asarray(radius, dtype=float).item()), layout, error, 1)
                    for workers in (1, 3):
                        with self.subTest(layout=layout, error=error, radius=repr(radius), workers=workers):
                            actual = self.evaluate(radius, layout, error, workers)
                            self.assertEqual(actual.shape, expected.shape)
                            np.testing.assert_allclose(actual, expected, rtol=1e-13)

    def test_radius_vectors_and_lists_are_preserved(self):
        radius = np.array([1.2, 1.05, 1.1, 1.03, 1.15, 1.06, 1.12])
        original = radius.copy()
        for layout in ('sctr', 'grid'):
            for error in (None, 'variance_only', 'full'):
                expected = self.evaluate(radius, layout, error, 1)
                for workers in (1, 3):
                    for values in (radius, radius.tolist()):
                        with self.subTest(layout=layout, error=error, workers=workers, storage=type(values).__name__):
                            actual = self.evaluate(values, layout, error, workers)
                            np.testing.assert_allclose(actual, expected, rtol=1e-13)
                            np.testing.assert_array_equal(values, original)

    def test_direct_serial_synthesis_accepts_scalar_radii(self):
        for layout in ('sctr', 'grid'):
            lon = np.linspace(-2.0, 2.0, 5 if layout == 'grid' else self.lat.size)
            for error in (False, True):
                for radius in (1.1, 2):
                    with self.subTest(layout=layout, error=error, radius=radius):
                        expected = synthesis._gshs_point_serial(
                            self.lat, lon, np.full(self.lat.shape, radius), self.model,
                            3, error, 'potential', layout,
                        )
                        actual = synthesis._gshs_point_serial(
                            self.lat, lon, radius, self.model, 3, error, 'potential', layout,
                        )
                        np.testing.assert_allclose(actual, expected, rtol=1e-13)

    def test_invalid_radii_raise_value_error_in_all_modes(self):
        invalid = (
            0, -1, np.nan, np.inf, np.ones(6), np.ones((7, 1)),
            np.array([1., 1., 1., 0., 1., 1., 1.]),
            np.array([1., 1., 1., np.nan, 1., 1., 1.]),
        )
        for layout in ('sctr', 'grid'):
            for error in (None, 'variance_only', 'full'):
                for workers in (1, 3):
                    for radius in invalid:
                        with self.subTest(layout=layout, error=error, workers=workers, radius=repr(radius)):
                            with self.assertRaises(ValueError):
                                self.evaluate(radius, layout, error, workers)


if __name__ == '__main__':
    unittest.main()
