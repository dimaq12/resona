"""Block Stieltjes transforms and the weighted block variance operator (resona._core._block_stieltjes)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from resona._core import errors as E
from resona._core._block_stieltjes import block_stieltjes, dyson_map, dyson_residual, variance_operator

NODES = [np.array([-1.0, -0.8, -0.9]), np.array([1.0, 1.2]), np.array([0.9, 1.1, 1.3, -1.1])]
WEIGHTS = [np.full(x.size, 1.0 / x.size) for x in NODES]
SIZES = [3, 2, 4]


def test_variance_operator_weights_columns_by_block_fraction():
    S = np.array([[0.2, 1.0, 0.3], [1.0, 0.1, 0.5], [0.3, 0.5, 0.7]])
    W = variance_operator(S, SIZES)
    np.testing.assert_array_equal(W, S * (np.array(SIZES) / 9.0)[None, :])


def test_uniform_profile_acts_as_sigma2_times_the_average_for_unequal_sizes():
    g = np.array([0.3 - 0.2j, -1.0 - 0.1j, 0.5 - 0.7j])
    w = np.array(SIZES) / 9.0
    Sg = variance_operator(np.full((3, 3), 2.5), SIZES) @ g
    np.testing.assert_allclose(Sg, np.full(3, 2.5 * (w @ g)), rtol=1e-15)
    # the unweighted σ²/b convention is not the scalar reduction for unequal blocks
    assert abs(np.full((3, 3), 2.5 / 3) @ g - 2.5 * (w @ g)).max() > 1e-2


@pytest.mark.parametrize("order", [1, 2, 3])
def test_derivatives_match_finite_differences(order):
    u = np.array([0.31 + 0.2j, 0.05 + 0.1j, 1.7 + 0.3j])
    h = 1e-4
    lo = block_stieltjes(NODES, WEIGHTS, u - h, order=order - 1)
    hi = block_stieltjes(NODES, WEIGHTS, u + h, order=order - 1)
    np.testing.assert_allclose(block_stieltjes(NODES, WEIGHTS, u, order=order), (hi - lo) / (2 * h), rtol=1e-6)


def test_vectorised_columns_equal_pointwise_calls():
    U = np.array([[0.3 + 0.1j, 2.0 + 1j], [0.1j + 1.1, -3 + 0.5j], [0.7 + 0.01j, 0.2 + 2j]])
    G = block_stieltjes(NODES, WEIGHTS, U)
    for j in range(2):
        np.testing.assert_allclose(G[:, j], block_stieltjes(NODES, WEIGHTS, U[:, j]), rtol=1e-15)


def test_scale_covariance():
    u = np.array([0.31 + 0.2j, 0.05 + 0.1j, 1.7 + 0.3j])
    a = 4.0
    np.testing.assert_allclose(block_stieltjes([a * x for x in NODES], WEIGHTS, a * u),
                               block_stieltjes(NODES, WEIGHTS, u) / a, rtol=1e-15)


def test_semicircle_closed_form_has_zero_residual_and_a_planted_fault_is_rejected():
    s2 = 0.7
    z = np.array([0.3 + 0.1j, -1.5 + 0.02j, 2.5 + 1j])
    g = (z - np.sqrt(z - 2 * math.sqrt(s2)) * np.sqrt(z + 2 * math.sqrt(s2))) / (2 * s2)
    W = variance_operator([[s2]], [5])
    r = dyson_residual([np.array([0.0])], [np.array([1.0])], W, z, g[None, :])
    assert r.max() <= 1e-14
    bad = g[None, :] * (1 + 1e-6)
    assert dyson_residual([np.array([0.0])], [np.array([1.0])], W, z, bad).min() > 1e-8
    np.testing.assert_allclose(dyson_map([np.array([0.0])], [np.array([1.0])], W, z, g[None, :])[0], g, rtol=1e-14)


@pytest.mark.parametrize("S, code", [
    (np.array([[1.0, -0.1], [-0.1, 1.0]]), E.DomainError),
    (np.array([[1.0, 0.2], [0.1, 1.0]]), E.DomainError),
    (np.array([[1.0, 0.2j], [-0.2j, 1.0]]), E.DomainError),
    (np.ones((3, 3)), E.ShapeError),
    (np.array([[1.0, np.nan], [np.nan, 1.0]]), E.NonFiniteInput),
])
def test_profile_guards(S, code):
    with pytest.raises(code):
        variance_operator(S, [2, 3])


def test_size_and_order_guards():
    with pytest.raises(E.InvalidArgument):
        variance_operator(np.eye(2), [2, 0])
    with pytest.raises(E.InvalidArgument):
        block_stieltjes(NODES, WEIGHTS, np.ones(3) * 1j, order=-1)
    with pytest.raises(E.ShapeError):
        block_stieltjes(NODES, WEIGHTS, np.ones(2) * 1j)
