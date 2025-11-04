import pytest
from unittest.mock import MagicMock
import sys

# Mock the dolfin library
sys.modules['dolfin'] = MagicMock()

from solver import mark_elements

def test_mark_elements():
    error = [0.1, 0.8, 0.2, 0.9, 0.4]
    marked_cells = mark_elements(None, error, fraction=0.4)
    assert set(marked_cells) == set([1, 3])

def test_mark_elements_no_numpy():
    # Test that the function works without numpy
    sys.modules['numpy'] = None
    error = [0.1, 0.8, 0.2, 0.9, 0.4]
    marked_cells = mark_elements(None, error, fraction=0.4)
    assert set(marked_cells) == set([1, 3])
