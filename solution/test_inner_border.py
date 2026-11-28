"""Synthetic-only regression checks; never reads78 images, caches or targets."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
import inner_border as g



def curve(coefficients, thickness):
    return [coefficients, -1000., 1000., thickness]


def synthetic_trace():
    sup, deep = curve([0., 0.], 4.), curve([0., 90.], 6.)
    event = dict(sup=sup, deep=deep, L=20., p1=[0., 0.], p2=[120., 90.], fls=[150.])
    saved = dict(sup=sup, deep=deep, fls=[150.], ws=[20.], good=[True])
    return dict(image_id='synthetic.tif', source_events=[
        dict(function='measure', event='append_fls', values=event),
        dict(function='measure', event='return', values=saved)])


class GeometryTests(unittest.TestCase):
    def test_horizontal_sloped_vertical_analytic(self):
        cases = [([0., 0.], [0., 20.], [0., 0.], [100., 20.], 4., 6., .75),
                 ([.2, 0.], [.2, 20.], [0., 0.], [100., 40.], 4., 6., .75),
                 ([0., 0.], [0., 100.], [2., 0.], [2., 100.], 20., 20., .8)]
        for a, b, start, end, ts, td, factor in cases:
            with self.subTest(start=start, end=end):
                result = g.inner_chord(curve(a, ts), curve(b, td), start, end)
                self.assertTrue(result['accepted'])
                self.assertAlmostEqual(result['length'], np.linalg.norm(np.subtract(end, start)) * factor)

    def test_nonparallel_and_quadratic(self):
        straight = g.inner_chord(curve([.1, 0.], 4.), curve([.2, 30.], 6.), [0., 0.], [100., 50.])
        self.assertTrue(straight['accepted'])
        self.assertAlmostEqual(straight['length'], np.hypot(100, 50) * .85)
        quadratic = g.inner_chord(curve([.001, 0., 0.], 4.), curve([.001, 0., 30.], 4.), [0., 0.], [100., 40.])
        self.assertTrue(quadratic['accepted'])
        ts = (40 - np.sqrt(1520)) / 20
        td = (40 - np.sqrt(480)) / 20
        self.assertAlmostEqual(quadratic['length'], np.hypot(100, 40) * (td - ts))

    def test_missing_reversed_coincident(self):
        self.assertEqual(g.inner_chord(curve([0., 0.], 300.), curve([0., 100.], 4.), [0., 0.], [0., 100.])['reason'], 'missing_shallow_root')
        self.assertEqual(g.inner_chord(curve([0., 0.], 120.), curve([0., 100.], 120.), [0., 0.], [0., 100.])['reason'], 'reversed_or_empty_interval')
        self.assertEqual(g.inner_chord(curve([0., -1.], 2.), curve([0., 1.], 0.), [0., 0.], [100., 0.])['reason'], 'coincident_border')

    def test_interior_extremum_prevents_crossing(self):
        result = g.inner_chord(curve([-1., .6, -1.08], 2.), curve([-1., 1.9], 2.), [0., 0.], [1., 0.])
        self.assertEqual(result['reason'], 'interval_outside_inner_borders')
        self.assertAlmostEqual(result['shallow_interval']['minimum'], -.01)
        self.assertTrue(result['shallow_interval']['values'][0] >= -result['border_tolerance'])
        self.assertTrue(result['shallow_interval']['values'][1] >= -result['border_tolerance'])

    def test_root_tolerance_and_no_degree_threshold(self):
        roots, _ = g.roots_in_chord(np.array([1., -(1 + .5e-10)]))
        self.assertEqual(roots, [1.])
        self.assertEqual(g.roots_in_chord(np.array([1., -(1 + 2e-10)]))[0], [])
        roots, _ = g.roots_in_chord(np.array([1., 0., .25e-20]))
        self.assertEqual(roots, [0., 0.])
        self.assertEqual(g.roots_in_chord(np.array([1., 0., 4e-20]))[0], [])
        result = g.interval_minimum(np.array([1e-12, -1e-12, 0.]), 0., 1.)
        self.assertEqual(result['t'], [0., 1., .5])

    def test_root_residual_rejects_wrong_interior_roots(self):
        with patch.object(g, 'roots_in_chord', side_effect=[([.3], None), ([.7], None)]):
            result = g.inner_chord(curve([0., 0.], 4.), curve([0., 20.], 4.), [0., 0.], [100., 20.])
        self.assertEqual(result['reason'], 'root_residual')

    def test_strict_length_weighted_median_fallback_clip(self):
        self.assertEqual(g.weighted_median([90., 50.], [1., 1.]), 50.)
        self.assertEqual(g.fl_summary([10., 300., np.nan], [1., 1., 1.])['raw'], 70.)
        self.assertTrue(g.fl_summary([], [])['fallback'])
        self.assertEqual(g.fl_summary([20.], [1.])['final'], 30.)
        self.assertTrue(g.fl_summary([250.], [1.])['clipped'])
        self.assertEqual(g.fl_summary([250.], [1.])['final'], 200.)
        self.assertFalse(g.fl_summary([100.], [1.])['clipped'])

    def test_exact_baseline_and_only_original_good(self):
        trace = synthetic_trace()
        baseline = g.replay_geometry(trace, 150.)[2]
        self.assertEqual(baseline['final'], 135.)
        saved = trace['source_events'][-1]['values']
        saved['fls'].append(10.); saved['ws'].append(2.); saved['good'].append(False)
        invalid = copy.deepcopy(trace['source_events'][0]); invalid['values'].update(L=2., p1=[0., 0.], p2=[0., 10.], fls=[150., 10.])
        trace['source_events'].insert(1, invalid)
        with patch.object(g, 'inner_chord', wraps=g.inner_chord) as inner:
            result = g.change_image(trace, 150.)
        self.assertEqual(inner.call_count, 1)
        self.assertEqual(result['components'][1]['reason'], 'original_not_FL_good')
        self.assertLess(result['candidate']['raw'], 150.)
        with self.assertRaises(AssertionError):
            g.replay_geometry(trace, 149.)

    def test_numeric_input_invariants(self):
        with self.assertRaises(AssertionError):
            g.inner_chord(curve([0., 0.], -1.), curve([0., 20.], 4.), [0., 0.], [100., 20.])
        with self.assertRaises(AssertionError):
            g.inner_chord(curve([0., 0.], 1.), curve([0., 20.], 4.), [0., 0.], [0., 0.])
