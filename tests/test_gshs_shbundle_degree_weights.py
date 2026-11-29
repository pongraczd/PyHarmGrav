"""Check degree weighting against explicitly transformed coefficients/covariance."""

from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pyharm as ph

from pyharmgrav import gshs_shbundle as synthesis


class CustomDegreeWeightsTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(chdir(directory))
        self.enterContext(redirect_stdout(StringIO()))
        self.lat = np.linspace(-0.9, 0.8, 4)
        self.model = ph.shc.Shc.from_zeros(4, mu=2.0, r=1.0)
        self.model.c[:] = np.linspace(0.1, 0.3, self.model.c.size)
        self.model.s[:] = np.linspace(0.2, 0.4, self.model.s.size)
        rng = np.random.default_rng(53)
        matrix = rng.normal(size=(21, 21))
        self.covariance = matrix @ matrix.T + np.eye(21)

    @staticmethod
    def weights(n):
        # Include opposite signs on adjacent covariance degrees to check
        # cross-covariance terms as well as squared diagonal weights.
        return (n - 2.5) * (n + 0.5)

    def coordinates(self, layout, container):
        lon = np.linspace(-1.8, 1.4, 3 if layout == 'grid' else self.lat.size)
        radii = np.linspace(1.05, 1.2, self.lat.size)
        if container:
            point_class = ph.crd.PointGrid if layout == 'grid' else ph.crd.PointSctr
            return point_class.from_arrays(self.lat, lon, radii), {}
        return None, dict(lat=self.lat, lon=lon, r=radii, ptype=layout)

    def test_field_and_variance_match_explicitly_weighted_coefficients(self):
        degrees = np.concatenate([np.arange(m, 5) for m in range(5)])
        original_c, original_s = self.model.c.copy(), self.model.s.copy()
        for error in (None, 'variance_only'):
            weighted = ph.shc.Shc.from_copy(self.model)
            factors = self.weights(degrees)
            if error is not None:
                factors = np.abs(factors)
            weighted.c[:] *= factors
            weighted.s[:] *= factors
            for layout in ('sctr', 'grid'):
                point, coordinates = self.coordinates(layout, False)
                expected = synthesis.gshs_point(
                    point, weighted, 3, error=error, quantity='none', **coordinates,
                )
                for container in (False, True):
                    point, coordinates = self.coordinates(layout, container)
                    for workers in (1, 3):
                        with self.subTest(error=error, layout=layout,
                                          container=container, workers=workers):
                            actual = synthesis.gshs_point(
                                point, self.model, 3, error=error, quantity='none',
                                n_workers=workers, custom_degree_weights=self.weights,
                                **coordinates,
                            )
                            np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
        np.testing.assert_array_equal(self.model.c, original_c)
        np.testing.assert_array_equal(self.model.s, original_s)

    def test_full_covariance_matches_explicit_transformation_in_all_routes(self):
        factors = self.weights(synthesis.generate_CSnm(21)[:, 1])
        transformed = factors[:, None] * self.covariance * factors[None, :]
        original = self.covariance.copy()
        for layout in ('sctr', 'grid'):
            for degree in (3, None):
                point, coordinates = self.coordinates(layout, False)
                options = dict(error='full', quantity='none', GM=2.0, R=1.0)
                expected = synthesis.gshs_point(
                    point, transformed, degree, covmat_type='full', **options, **coordinates,
                )
                for storage in ('full', 'upper'):
                    covariance = self.covariance if storage == 'full' else self.covariance[np.triu_indices(21)]
                    for container in (False, True):
                        point, coordinates = self.coordinates(layout, container)
                        for workers in (1, 3):
                            for threshold in (1, synthesis._ARRAY_CHUNK_THRESHOLD):
                                with self.subTest(layout=layout, degree=degree, storage=storage,
                                                  container=container, workers=workers, threshold=threshold), \
                                        patch.object(synthesis, '_ARRAY_CHUNK_THRESHOLD', threshold):
                                    actual = synthesis.gshs_point(
                                        point, covariance, degree, covmat_type=storage,
                                        n_workers=workers, custom_degree_weights=self.weights,
                                        **options, **coordinates,
                                    )
                                    np.testing.assert_allclose(actual, expected, rtol=1e-13)
        np.testing.assert_array_equal(self.covariance, original)

    def test_scalar_weights_scale_field_and_standard_deviations(self):
        for error in (None, 'variance_only', 'full'):
            model = self.covariance if error == 'full' else self.model
            point, coordinates = self.coordinates('sctr', False)
            options = dict(error=error, quantity='none', GM=2.0, R=1.0, covmat_type='full')
            expected = synthesis.gshs_point(point, model, 3, **options, **coordinates)
            for weight in (-2.0, 0.0, 1.0):
                with self.subTest(error=error, weight=weight):
                    actual = synthesis.gshs_point(
                        point, model, 3, custom_degree_weights=lambda n: weight,
                        **options, **coordinates,
                    )
                    scale = weight if error is None else abs(weight)
                    np.testing.assert_allclose(actual, scale * expected, rtol=1e-13)

    def test_custom_weights_reject_other_quantities_in_all_modes(self):
        weights = Mock(side_effect=AssertionError('Weights must not be evaluated'))
        for quantity in ('potential', 'gravity', 'gravity_anomaly', 'gravity_gradient', 'unsupported'):
            for error in (None, 'variance_only', 'full'):
                model = self.covariance if error == 'full' else self.model
                for layout in ('sctr', 'grid'):
                    for container in (False, True):
                        point, coordinates = self.coordinates(layout, container)
                        with self.subTest(quantity=quantity, error=error, layout=layout,
                                          container=container):
                            with self.assertRaisesRegex(ValueError, "quantity='none'.*double scaling"):
                                synthesis.gshs_point(
                                    point, model, 3, error=error, quantity=quantity,
                                    n_workers=3, GM=2.0, R=1.0, covmat_type='full',
                                    custom_degree_weights=weights, **coordinates,
                                )
        weights.assert_not_called()

    def test_factor_helper_rejects_double_scaling_for_direct_callers(self):
        weights = Mock(side_effect=AssertionError('Weights must not be evaluated'))
        for quantity in ('potential', 'gravity', 'gravity_anomaly', 'gravity_gradient', 'unsupported'):
            with self.subTest(quantity=quantity):
                with self.assertRaisesRegex(ValueError, "quantity='none'.*double scaling"):
                    synthesis._get_factors(quantity, np.arange(4), 2.0, 1.0, weights)
        weights.assert_not_called()


if __name__ == '__main__':
    unittest.main()
