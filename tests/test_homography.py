"""Checks for the pixel -> floor math and the tracker. No camera, model or robot needed.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import homography  # noqa: E402
import tracker  # noqa: E402

WIDTH, HEIGHT = 1280, 720

# A camera looking down at the floor: floor (X, Y) meters -> pixel, through this H.
# Points with larger Y (further away) land higher in the picture and closer together;
# the horizon is at pixel row v = 160.
FLOOR_TO_PIXEL = np.array([[400.0, 640.0, 640.0],
                           [0.0, 160.0, 1040.0],
                           [0.0, 1.0, 1.0]])


def floor_to_pixel(world):
    pts = np.column_stack([np.asarray(world, float), np.ones(len(world))]) @ FLOOR_TO_PIXEL.T
    return pts[:, :2] / pts[:, 2:3]


WORLD = [[-1.0, 1.0], [1.0, 1.0], [1.0, 3.0], [-1.0, 3.0], [0.0, 2.0], [0.5, 1.5]]
PIXELS = floor_to_pixel(WORLD)


class CalibrationMath(unittest.TestCase):
    def setUp(self):
        self.cal = homography.GroundCalibration(PIXELS, WORLD, (WIDTH, HEIGHT))

    def test_fit_is_exact_on_perfect_points(self):
        self.assertLess(float(self.cal.errors_m.max()), 1e-6)

    def test_round_trip(self):
        world = np.array([[0.3, 1.2], [-0.7, 2.6], [0.0, 4.0]])
        back = self.cal.pixel_to_world(floor_to_pixel(world))
        np.testing.assert_allclose(back, world, atol=1e-4)
        pixels, visible = self.cal.world_to_pixel(world)
        np.testing.assert_allclose(pixels, floor_to_pixel(world), atol=1e-6)
        self.assertTrue(visible.all())

    def test_above_horizon_is_not_on_floor(self):
        _, on_floor = self.cal.pixel_to_world_checked([[640, 600], [640, 100]])
        self.assertEqual(on_floor.tolist(), [True, False])

    def test_bad_input_is_refused(self):
        with self.assertRaises(ValueError):
            homography.GroundCalibration(PIXELS[:3], WORLD[:3])
        with self.assertRaises(ValueError):  # all on one line
            homography.GroundCalibration(PIXELS[:4], [[0, 1], [0, 2], [0, 3], [0, 4]])


class FloorPositions(unittest.TestCase):
    def setUp(self):
        self._saved = homography._current
        homography._current = homography.GroundCalibration(PIXELS, WORLD, (WIDTH, HEIGHT))

    def tearDown(self):
        homography._current = self._saved

    @staticmethod
    def box_at(x, y, half_width=20, height=40):
        u, v = floor_to_pixel([[x, y]])[0]
        return [u - half_width, v - height, u + half_width, v]

    def test_position_from_box_bottom(self):
        result = homography.floor_positions([self.box_at(0.4, 2.2)], (WIDTH, HEIGHT))
        self.assertTrue(result.calibrated)
        self.assertTrue(result.valid[0])
        self.assertFalse(result.clipped[0])
        np.testing.assert_allclose(result.positions[0], [0.4, 2.2], atol=1e-3)

    def test_box_above_horizon_is_invalid(self):
        result = homography.floor_positions([[600, 40, 680, 120]], (WIDTH, HEIGHT))
        self.assertTrue(result.calibrated)
        self.assertFalse(result.valid[0])
        self.assertEqual(result.positions[0].tolist(), [0.0, 0.0])

    def test_box_far_beyond_calibration_is_invalid(self):
        # Just under the horizon: on the floor, but hundreds of meters out.
        result = homography.floor_positions([[600, 120, 680, 161]], (WIDTH, HEIGHT))
        self.assertFalse(result.valid[0])

    def test_box_cut_off_at_bottom_is_still_a_target(self):
        result = homography.floor_positions([[600, 500, 680, HEIGHT - 1]], (WIDTH, HEIGHT))
        self.assertTrue(result.clipped[0])
        self.assertTrue(result.cut_bottom[0])
        self.assertTrue(result.valid[0])
        # Its position is the bottom row of the picture: the nearest floor in view.
        bottom_row = self.cal_pixel_to_world([[640, HEIGHT - 1]])
        np.testing.assert_allclose(result.positions[0], bottom_row, atol=1e-3)

    def test_box_cut_off_at_side_is_not_cut_bottom(self):
        u, v = floor_to_pixel([[0.0, 2.0]])[0]
        result = homography.floor_positions([[0, v - 40, 30, v]], (WIDTH, HEIGHT))
        self.assertTrue(result.clipped[0])
        self.assertFalse(result.cut_bottom[0])

    @staticmethod
    def cal_pixel_to_world(pixels):
        return homography._current.pixel_to_world(pixels)[0]

    def test_resolution_mismatch_means_not_calibrated(self):
        result = homography.floor_positions([self.box_at(0.0, 2.0)], (640, 480))
        self.assertFalse(result.calibrated)
        self.assertIn("1280x720", result.reason)
        self.assertEqual(result.positions[0].tolist(), [0.0, 0.0])

    def test_no_boxes(self):
        result = homography.floor_positions([], (WIDTH, HEIGHT))
        self.assertTrue(result.calibrated)
        self.assertEqual(result.positions.shape, (0, 2))

    def test_uncalibrated(self):
        homography._current = None
        result = homography.floor_positions([self.box_at(0.0, 2.0)], (WIDTH, HEIGHT))
        self.assertFalse(result.calibrated)
        self.assertFalse(result.valid.any())


class Tracking(unittest.TestCase):
    def test_same_object_keeps_its_track(self):
        t = tracker.Tracker()
        a = t.update([(0, (100, 100, 150, 150)), (0, (400, 100, 450, 150))], 0.00)
        b = t.update([(0, (408, 102, 458, 152)), (0, (105, 100, 155, 150))], 0.02)
        self.assertEqual(b, [a[1], a[0]])

    def test_other_class_or_far_away_gets_a_new_track(self):
        t = tracker.Tracker()
        (first,) = t.update([(0, (100, 100, 150, 150))], 0.0)
        (other_class,) = t.update([(1, (100, 100, 150, 150))], 0.02)
        (far,) = t.update([(0, (900, 500, 950, 550))], 0.04)
        self.assertEqual(len({first, other_class, far}), 3)

    def test_old_tracks_are_forgotten(self):
        t = tracker.Tracker(max_age=0.5)
        (first,) = t.update([(0, (100, 100, 150, 150))], 0.0)
        (later,) = t.update([(0, (100, 100, 150, 150))], 2.0)
        self.assertNotEqual(first, later)


if __name__ == "__main__":
    unittest.main()
