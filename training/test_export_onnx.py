import unittest
import os
import sys
import argparse
from pathlib import Path

# Add the directory to sys.path to allow importing evaluate
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_onnx import parse_args

class TestExportONNX(unittest.TestCase):
    def test_parse_args_default(self):
        # Patch sys.argv to simulate running without arguments
        sys.argv = ['export_onnx.py']
        args = parse_args()
        
        # Check if weights defaults to Path
        self.assertIsInstance(args.weights, Path)
        self.assertTrue(args.weights.name.endswith('.pt'))

    def test_parse_args_custom(self):
        sys.argv = ['export_onnx.py', '--weights', '/tmp/custom.pt', '--dynamic', '--int8']
        args = parse_args()
        
        self.assertEqual(str(args.weights), '/tmp/custom.pt')
        self.assertTrue(args.dynamic)
        self.assertTrue(args.int8)

if __name__ == '__main__':
    unittest.main()
