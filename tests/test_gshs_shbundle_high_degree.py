"""High-degree checks against the addition theorem and PyHarm synthesis."""

from contextlib import redirect_stdout
from io import StringIO
import unittest

import numpy as np
import pyharm as ph

from pyharmgrav import gshs_shbundle as synthesis


class HighDegreeSynthesisTests(unittest.TestCase):
    degree = 2160

    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))

    def test_degree_variance_obeys_addition_theorem_at_all_latitudes(self):
        # Unit standard deviations for every coefficient of a single degree
        # imply variance 2*n+1 everywhere on the unit sphere.
        model = ph.shc.Shc.from_zeros(self.degree, mu=1.0, r=1.0)
        orders = np.arange(self.degree + 1)
        model.set_coeffs(
            np.full(orders.shape, self.degree), orders,
            np.ones(orders.size), (orders > 0).astype(float),
        )
        latitude = np.deg2rad([-89.5, -70., -60., -59., -58., -55., 0., 55., 58., 59., 60., 70., 89.5])
        for layout in ('sctr', 'grid'):
            longitude = np.linspace(-2., 2., latitude.size) if layout == 'sctr' else np.array([0., 1.])
            with self.subTest(layout=layout):
                actual = synthesis.gshs_point(
                    None, model, self.degree, error='variance_only',
                    lat=latitude, lon=longitude, r=1.0, ptype=layout, quantity='none',
                )
                np.testing.assert_allclose(actual, np.sqrt(2*self.degree + 1), rtol=2e-11)

    def test_high_order_field_matches_independent_pyharm_synthesis(self):
        model = ph.shc.Shc.from_zeros(self.degree, mu=1.0, r=1.0)
        model.set_coeffs(self.degree, 1100, c=1.0, s=0.5)
        latitude = np.deg2rad([-60., -59., 59., 60.])
        longitude = np.array([0., 0.1, 0.2, 0.3])
        points = ph.crd.PointSctr.from_arrays(latitude, longitude, np.ones(latitude.size))
        expected = ph.shs.point(points, model, self.degree)
        actual = synthesis.gshs_point(points, model, self.degree, quantity='potential')
        np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=1e-12)

    def test_covariance_design_rows_obey_high_degree_addition_theorem(self):
        # Check A directly without allocating a degree-2160 dense covariance.
        latitude = np.deg2rad([60.])
        longitude = np.array([0.3])
        factors = np.zeros(self.degree + 1)
        factors[-1] = 1.0
        design = np.empty((1, (self.degree + 1)**2 - 4))
        for layout in ('sctr', 'grid'):
            with self.subTest(layout=layout):
                synthesis._fill_design_matrix(
                    design, latitude, longitude, np.ones(1), self.degree,
                    1.0, factors, np.arange(self.degree + 1), layout,
                )
                variance = np.einsum('ij,ij->i', design, design)
                np.testing.assert_allclose(variance, 2*self.degree + 1, rtol=2e-11)


if __name__ == '__main__':
    unittest.main()
