import unittest
import numpy as np
import cv2
import os
import sys

# Add the directory to sys.path to allow importing evaluate
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import _mask_to_polygon

class TestEvaluate(unittest.TestCase):
    def test_mask_to_polygon_empty_mask(self):
        # Create an empty mask
        mask = np.zeros((100, 100), dtype=np.uint8)
        result = _mask_to_polygon(mask, 100, 100)
        self.assertIsNone(result)

    def test_mask_to_polygon_small_contour(self):
        # Create a mask with a tiny contour
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[50:52, 50:52] = 255 # Area is 4, which is < MIN_CONTOUR_AREA (50)
        result = _mask_to_polygon(mask, 100, 100)
        self.assertIsNone(result)

    def test_mask_to_polygon_valid_contour(self):
        # Create a mask with a valid contour
        mask = np.zeros((100, 100), dtype=np.uint8)
        # Create a rectangle from (20, 20) to (80, 80)
        mask[20:80, 20:80] = 255
        
        result = _mask_to_polygon(mask, 100, 100)
        self.assertIsNotNone(result)
        # Expected points are roughly the 4 corners, normalized.
        # (20,20), (20,79), (79,79), (79,20) depending on contour approx.
        # Should be a flat list of floats.
        self.assertIsInstance(result, list)
        self.assertTrue(len(result) >= 8) # At least 4 points (x, y) pairs
        
        # Check if values are normalized (between 0.0 and 1.0)
        for val in result:
            self.assertTrue(0.0 <= val <= 1.0)

if __name__ == '__main__':
    unittest.main()
