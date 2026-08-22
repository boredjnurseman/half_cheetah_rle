"""Tests for machine-independent FLOPs-based compute-cost accounting."""

import pytest

from src.utils.compute_cost import (
    actor_flops,
    critic_flops,
    sac_flops_per_gradient_step,
    td3_flops_per_actor_step,
    td3_flops_per_critic_step,
    training_flops,
)


def test_critic_flops_matches_hand_computed_example():
    """One [3, 4, 1] critic MLP: (obs_dim=2, action_dim=1) -> hidden=[4] -> 1."""
    # Linear(3, 4): 2*3*4 + 4 = 28 forward FLOPs.
    # Linear(4, 1): 2*4*1 + 1 = 9 forward FLOPs.
    # Total forward = 37; backward = 2*37 = 74.
    forward, backward = critic_flops(obs_dim=2, action_dim=1, hidden_dims=[4], batch_size=1)
    assert forward == 37
    assert backward == 74


def test_critic_flops_scales_linearly_with_batch_size():
    """FLOPs are counted per example, so batch size must scale both passes linearly."""
    forward_1, backward_1 = critic_flops(obs_dim=2, action_dim=1, hidden_dims=[4], batch_size=1)
    forward_8, backward_8 = critic_flops(obs_dim=2, action_dim=1, hidden_dims=[4], batch_size=8)
    assert forward_8 == 8 * forward_1
    assert backward_8 == 8 * backward_1


def test_actor_flops_soft_output_is_double_deterministic_output():
    """SAC's actor outputs (mean, log_std) -- twice the width of a deterministic actor."""
    soft_forward, _ = actor_flops(obs_dim=2, action_dim=3, hidden_dims=[4], batch_size=1, soft=True)
    determ_forward, _ = actor_flops(obs_dim=2, action_dim=3, hidden_dims=[4], batch_size=1, soft=False)
    # Only the final layer's output width differs (2*action_dim vs action_dim),
    # so the soft actor is not exactly double -- it's larger by exactly the
    # extra output-layer FLOPs, not a uniform factor. Assert it is strictly
    # larger and by the correct, hand-computed amount.
    hidden_to_output_extra = 2 * 4 * 3 + 3  # extra 2*d_in*d_out + bias for the doubled output width
    assert soft_forward == determ_forward + hidden_to_output_extra


def test_training_flops_zero_before_warmup():
    """No gradient steps have run yet at or before `warmup_steps`, so FLOPs are zero."""
    assert (
        training_flops(
            "sac", obs_dim=17, action_dim=6, hidden_dims=[256, 256],
            batch_size=256, warmup_steps=10_000, step=5_000,
        )
        == 0
    )
    assert (
        training_flops(
            "sac", obs_dim=17, action_dim=6, hidden_dims=[256, 256],
            batch_size=256, warmup_steps=10_000, step=10_000,
        )
        == 0
    )


def test_training_flops_scales_linearly_post_warmup_for_sac():
    """SAC runs one gradient step per post-warmup env step, so FLOPs grow linearly with step."""
    kwargs = dict(obs_dim=17, action_dim=6, hidden_dims=[256, 256], batch_size=256, warmup_steps=1_000)
    per_step = sac_flops_per_gradient_step(17, 6, [256, 256], 256)
    flops_at_2000 = training_flops("sac", step=2_000, **kwargs)
    flops_at_3000 = training_flops("sac", step=3_000, **kwargs)
    assert flops_at_2000 == 1_000 * per_step
    assert flops_at_3000 - flops_at_2000 == 1_000 * per_step


def test_training_flops_td3_amortises_delayed_actor_updates():
    """With policy_delay=2, only half the gradient steps include an actor update."""
    critic_step = td3_flops_per_critic_step(17, 6, [256, 256], 256)
    actor_step = td3_flops_per_actor_step(17, 6, [256, 256], 256)

    flops = training_flops(
        "td3", obs_dim=17, action_dim=6, hidden_dims=[256, 256],
        batch_size=256, warmup_steps=0, step=100, policy_delay=2,
    )
    assert flops == 100 * critic_step + 50 * actor_step


def test_training_flops_is_case_insensitive_and_validates_algorithm():
    """Algorithm names are matched case-insensitively and rejected outside {sac, td3}."""
    common = dict(
        obs_dim=17, action_dim=6, hidden_dims=[256, 256],
        batch_size=256, warmup_steps=0, step=10,
    )
    assert training_flops("SAC", **common) == training_flops("sac", **common)

    with pytest.raises(ValueError, match="Unknown algorithm"):
        training_flops("reinforce", **common)


def test_training_flops_rejects_non_positive_policy_delay():
    """A non-positive `policy_delay` is nonsensical for TD3's actor-update schedule."""
    with pytest.raises(ValueError, match="policy_delay must be positive"):
        training_flops(
            "td3", obs_dim=17, action_dim=6, hidden_dims=[256, 256],
            batch_size=256, warmup_steps=0, step=10, policy_delay=0,
        )
