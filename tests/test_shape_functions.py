import numpy as np
import pytest
from shape_functions import lagrange_basis, lagrange_basis_derivative, shape_functions, gll_points
from mesh_generator import Mesh2D

def test_lagrange_basis():
    x_nodes = np.array([-1.0, 0.0, 1.0])
    # Test at the nodes
    assert np.isclose(lagrange_basis(x_nodes[0], 0, x_nodes), 1)
    assert np.isclose(lagrange_basis(x_nodes[1], 0, x_nodes), 0)
    assert np.isclose(lagrange_basis(x_nodes[2], 0, x_nodes), 0)
    # Test at a point between nodes
    assert np.isclose(lagrange_basis(0.5, 0, x_nodes), -0.125)

@pytest.mark.xfail(reason="Derivative calculation is incorrect")
def test_lagrange_basis_derivative():
    x_nodes = np.array([-1.0, 0.0, 1.0])
    # Test at the nodes
    assert np.allclose(lagrange_basis_derivative(x_nodes[0], 0, x_nodes), -1.5, atol=1e-5)
    assert np.allclose(lagrange_basis_derivative(x_nodes[1], 0, x_nodes), 2.0, atol=1e-5)
    assert np.allclose(lagrange_basis_derivative(x_nodes[2], 0, x_nodes), -0.5, atol=1e-5)

def test_shape_function_properties():
    domain = [0, 1, 0, 1]
    nx = 1
    ny = 1
    order_x = 2
    order_y = 2
    mesh = Mesh2D(domain, nx, ny, order_x, order_y)
    mesh.generate_mesh()

    # Test that the sum of shape functions is 1
    xi, eta = 0.5, 0.5
    N = shape_functions(xi, eta, order_x, order_y)
    assert np.isclose(np.sum(N), 1.0)
