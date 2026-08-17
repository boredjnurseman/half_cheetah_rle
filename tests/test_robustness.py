"""Unit and integration tests for the wind robustness evaluation module.

Tests verify:
1. Total model mass extraction from MuJoCo MJCF physics assets for force normalisation.
2. Construction of body-weight-fraction wind levels (10 N to 50 N headwind bounds).
3. HalfCheetahWindWrapper force application (-x world frame) on reset and step, plus instability detection.
4. Log-divergence calculations log(|x_wind - x_baseline| + 1e-6) and trajectory length alignment.
5. End-to-end rollout integration using a policy instance.
"""

from typing import Any

import numpy as np
import pytest
import torch

from robustness.divergence import compute_log_divergence, rollout_x_positions
from robustness.wind import (
    HalfCheetahWindWrapper,
    WindLevel,
    _total_body_mass_kg,
    build_wind_levels,
    make_windy_env,
)
from src.networks.sac import ActorNetwork
from src.utils.checkpoints import LoadedPolicy


def test_total_body_mass_kg():
    """Verify that model mass extraction dynamically reads the MJCF asset mass.

    Why this matters:
    The body-weight percentage labels (e.g. 50 N = ~36% body weight) rely on
    the exact total mass of HalfCheetah-v5 (~14.0 kg). Reading this directly
    from MuJoCo prevents hardcoding bugs across different Gymnasium versions.
    """
    mass = _total_body_mass_kg("HalfCheetah-v5")

    # Mass must be a positive float matching the expected HalfCheetah MJCF mass range (~14.0 kg)
    assert isinstance(mass, float)
    assert mass > 0.0
    assert 10.0 < mass < 20.0


def test_build_wind_levels():
    """Verify construction of WindLevel containers and body-weight fraction scaling.

    Why this matters:
    Headwind perturbations are reported both in absolute Newtons (N) and as
    fractions of total body weight. This test verifies that force levels scale
    linearly and output structured dataclass objects.
    """
    custom_forces = (15.0, 30.0)
    levels = build_wind_levels(forces_n=custom_forces, env_id="HalfCheetah-v5")

    # Must return two WindLevel objects matching the input force specifications
    assert len(levels) == 2
    assert isinstance(levels[0], WindLevel)
    assert levels[0].force_n == 15.0
    assert levels[1].force_n == 30.0

    # Doubling force (15 N -> 30 N) must double the computed body-weight fraction
    assert levels[0].body_weight_fraction > 0.0
    assert levels[1].body_weight_fraction == levels[0].body_weight_fraction * 2.0


def test_wind_wrapper_negative_force_raises():
    """Verify that passing a negative wind force raises a descriptive ValueError.

    Why this matters:
    A negative headwind would actually act as a tailwind (pushing the agent forward).
    The wrapper enforces non-negative magnitudes to prevent sign ambiguity at call sites.
    """
    env = make_windy_env(seed=0, wind_force_n=0.0)
    try:
        with pytest.raises(ValueError, match="wind_force_n must be non-negative"):
            HalfCheetahWindWrapper(env.unwrapped, wind_force_n=-10.0)
    finally:
        env.close()


def test_wind_wrapper_force_application():
    """Verify headwind force is applied to torso xfrc_applied on reset and step.

    Why this matters:
    This is the core physics mechanism of the robustness experiment. The wrapper
    must write -F (along the world -x axis) to the torso's external force array
    `xfrc_applied` every timestep and include `simulation_unstable` in step info.
    """
    force_n = 25.0
    env = make_windy_env(seed=42, wind_force_n=force_n)
    try:
        obs, info = env.reset(seed=42)
        assert obs.shape == (17,)  # Standard HalfCheetah-v5 observation vector

        # Verify torso body ID resolution and world-frame -x force application (-25.0 N)
        torso_id = int(getattr(env, "_torso_body_id"))
        mj_data: Any = getattr(env.unwrapped, "data")
        xforce = float(mj_data.xfrc_applied[torso_id, 0])
        assert np.isclose(xforce, -force_n)

        # Step the environment and verify the headwind force persists across substeps
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        # Verify simulation_unstable flag is present in info dict for numerical safety
        assert "simulation_unstable" in info
        assert isinstance(info["simulation_unstable"], bool)

        # Verify torso force is maintained after step execution
        mj_data_after: Any = getattr(env.unwrapped, "data")
        xforce_after_step = float(mj_data_after.xfrc_applied[torso_id, 0])
        assert np.isclose(xforce_after_step, -force_n)
    finally:
        env.close()


def test_compute_log_divergence_identical_and_different_lengths():
    """Verify log-divergence math, zero-floor epsilon, and automatic trajectory alignment.

    Why this matters:
    When comparing baseline vs. windy rollouts, one trajectory may terminate earlier
    due to instability or tripping. The function must truncate both trajectories
    to equal length and compute log(|x_wind - x_baseline| + 1e-6) without log(0) errors.
    """
    pos_a = np.array([0.0, 1.0, 2.5, 4.0])
    pos_b = np.array([0.0, 1.2, 2.0, 5.0, 7.0])  # Length 5 vs Length 4

    log_div = compute_log_divergence(pos_a, pos_b)

    # Output trajectory length must match the shorter trajectory length (4)
    assert len(log_div) == 4

    # At t=0 (reset position), pos_a[0] == pos_b[0] == 0.0 -> diff is 0.0 -> log(1e-6) ~= -13.8155
    expected_t0 = np.log(1e-6)
    assert np.isclose(log_div[0], expected_t0)

    # At t=1, position diff = |1.2 - 1.0| = 0.2 -> log(0.2 + 1e-6)
    expected_t1 = np.log(0.2 + 1e-6)
    assert np.isclose(log_div[1], expected_t1)


def test_rollout_x_positions_integration():
    """Integration test verifying end-to-end trajectory rollout with a policy.

    Why this matters:
    Ensures that `rollout_x_positions()` can accept a policy checkpoint instance,
    step through a windy environment, record torso x-positions at each timestep,
    and return structured trajectory data and simulator health flags.
    """
    obs_dim = 17
    action_dim = 6
    actor = ActorNetwork(obs_dim=obs_dim, action_dim=action_dim, hidden_dims=[64, 64])

    # Construct a valid LoadedPolicy instance for evaluation
    policy = LoadedPolicy(
        actor=actor,
        algorithm="sac",
        env_id="HalfCheetah-v5",
        env_kwargs={},
        action_low=np.full((action_dim,), -1.0, dtype=np.float32),
        action_high=np.full((action_dim,), 1.0, dtype=np.float32),
        step=0,
        mean_return=0.0,
        device=torch.device("cpu"),
    )

    # Execute windy rollout under 10 N headwind
    positions, unstable = rollout_x_positions(policy=policy, wind_force_n=10.0, seed=500336)

    # Verify positions output is a 1D NumPy array containing t=0 and step positions
    assert isinstance(positions, np.ndarray)
    assert positions.ndim == 1
    assert len(positions) > 1
    assert isinstance(unstable, bool)
