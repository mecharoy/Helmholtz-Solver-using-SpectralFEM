import numpy as np
import pytest
from mesh_generator import gll_points, Mesh2D

def test_gll_points():
    # Test for n=2
    points = gll_points(2)
    assert np.allclose(points, [-1, 1])

    # Test for n=3
    points = gll_points(3)
    assert np.allclose(points, [-1, 0, 1])

    # Test for n=4
    points = gll_points(4)
    assert np.allclose(points, [-1, -np.sqrt(1/5), np.sqrt(1/5), 1])

    # Test for invalid input
    with pytest.raises(ValueError):
        gll_points(1)

def test_mesh2d_generation():
    domain = [0, 1, 0, 1]
    nx = 2
    ny = 2
    order_x = 2
    order_y = 2
    mesh = Mesh2D(domain, nx, ny, order_x, order_y)
    mesh.generate_mesh()

    # Check number of nodes and elements
    assert len(mesh.nodes) == (nx * order_x + 1) * (ny * order_y + 1)
    assert len(mesh.elements) == nx * ny
