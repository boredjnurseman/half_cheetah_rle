"""Gymnasium environment wrappers for RL evaluation and reward decomposition."""

import typing
from typing import Any

import gymnasium as gym
import numpy as np


class RewardDecompositionWrapper(gym.Wrapper):
    """Gymnasium wrapper tracking decomposed rewards and gait stability metrics.

    Specifically designed for MuJoCo continuous-control environments such as
    ``HalfCheetah-v5``, where total step reward decomposes into forward
    movement reward and control torque penalty.

    Attributes:
        ep_returns: Total accumulated reward for the current episode.
        ep_forward_returns: Accumulated forward movement reward.
        ep_ctrl_returns: Accumulated control torque penalty.
        ep_lengths: Number of steps elapsed in the current episode.
        ep_pitch_history: List of torso pitch values observed during episode.
        ep_velocity_history: List of forward velocity values observed.
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.ep_returns: float = 0.0
        self.ep_forward_returns: float = 0.0
        self.ep_ctrl_returns: float = 0.0
        self.ep_lengths: int = 0
        self.ep_pitch_history: list[float] = []
        self.ep_velocity_history: list[float] = []

    def reset_episode_stats(self) -> None:
        """Reset internal metrics for a new episode."""
        self.ep_returns = 0.0
        self.ep_forward_returns = 0.0
        self.ep_ctrl_returns = 0.0
        self.ep_lengths = 0
        self.ep_pitch_history.clear()
        self.ep_velocity_history.clear()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the environment and initialize metric tracking."""
        obs, info = self.env.reset(seed=seed, options=options)
        self.reset_episode_stats()
        self._record_observation_metrics(obs)
        return obs, info

    def _record_observation_metrics(self, obs: np.ndarray) -> None:
        """Extract pitch and velocity metrics from HalfCheetah observation vector.

        In HalfCheetah-v5, observation vector of shape (17,) contains:
            obs[0]: torso z-position
            obs[1]: torso pitch angle
            obs[8]: torso x-velocity
        """
        if isinstance(obs, np.ndarray) and obs.ndim >= 1 and obs.shape[0] >= 9:
            pitch = float(obs[1])
            velocity = float(obs[8])
            self.ep_pitch_history.append(pitch)
            self.ep_velocity_history.append(velocity)

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Step the environment, decompose rewards, and update metrics."""
        obs, reward_raw, term_raw, trunc_raw, info = self.env.step(action)

        obs_arr = np.asarray(obs)
        reward = float(reward_raw)
        terminated = bool(term_raw)
        truncated = bool(trunc_raw)

        # Accumulate total episode return and step length
        self.ep_returns += reward
        self.ep_lengths += 1
        self._record_observation_metrics(obs_arr)

        # In HalfCheetah-v5, the total step reward is mathematically defined as:
        #   r_total = r_forward + r_ctrl
        #   where r_forward = v_x (forward running velocity in m/s)
        #   and   r_ctrl    = -0.1 * sum(a_i^2) (control torque energy penalty)
        # We extract these decomposed components directly from Gymnasium's info dict:
        raw_forward = info.get("reward_forward", info.get("reward_run", reward))
        raw_ctrl = info.get("reward_ctrl", 0.0)

        forward_reward = float(raw_forward) if isinstance(raw_forward, (int, float, np.number)) else reward
        ctrl_reward = float(raw_ctrl) if isinstance(raw_ctrl, (int, float, np.number)) else 0.0

        self.ep_forward_returns += forward_reward
        self.ep_ctrl_returns += ctrl_reward

        # When an episode finishes (terminated or truncated), attach summary metrics to info dict
        if terminated or truncated:
            pitch_std = (
                float(np.std(self.ep_pitch_history))
                if self.ep_pitch_history
                else 0.0
            )
            mean_velocity = (
                float(np.mean(self.ep_velocity_history))
                if self.ep_velocity_history
                else 0.0
            )

            # Store aggregated episode metrics for MetricLogger to parse and export
            info["episode_metrics"] = {
                "return": self.ep_returns,
                "forward_return": self.ep_forward_returns,
                "ctrl_return": self.ep_ctrl_returns,
                "length": self.ep_lengths,
                "mean_velocity": mean_velocity,
                "pitch_std": pitch_std,
            }

        return obs_arr, reward, terminated, truncated, info
