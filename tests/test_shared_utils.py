"""Tests for shared reinforcement-learning utilities."""
import numpy as np

from src.utils.actions import sample_normalised_action, scale_action


def test_scale_action_maps_normalised_endpoints_to_pendulum_bounds():
    low = np.array([-2.0], dtype=np.float32)
    high = np.array([2.0], dtype=np.float32)

    assert np.array_equal(scale_action(np.array([-1.0]), low, high), low)
    assert np.array_equal(scale_action(np.array([0.0]), low, high), np.array([0.0]))
    assert np.array_equal(scale_action(np.array([1.0]), low, high), high)


def test_sample_normalised_action_respects_shape_and_bounds():
    action = sample_normalised_action(3, np.random.default_rng(7))

    assert action.shape == (3,)
    assert action.dtype == np.float32
    assert np.all((-1.0 <= action) & (action <= 1.0))