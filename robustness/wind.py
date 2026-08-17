"""Constant headwind perturbation for HalfCheetah-v5.

The wrapper writes a force to MuJoCo's ``MjData.xfrc_applied`` array at the
torso body. The force is expressed in world coordinates and points along
``-x``, opposing HalfCheetah's rewarded forward motion. A lateral force is
not used because this model is planar and has no lateral degree of freedom.

Training uses the unmodified environment. During evaluation, the extension
changes only the simulator dynamics: observation and action spaces, action
scaling, and the deterministic actor are unchanged. The initial pilot grid
was 0, 15, 30, 45, and 60 N. Since the cheetah flipped almost immediately at
60 N, the final comparison uses 0, 10, 20, 30, 40, and 50 N; 50 N was retained
as the highest level at which the policy visibly struggled rather than failing
instantaneously.

The force scale was chosen empirically for this model. Prior studies motivate
applying a force at the torso but do not establish a shared Newton scale. The
current HalfCheetah-v5 MJCF has a total model mass of 14 kg, or approximately
137.3 N of body weight; the selected forces are reported relative to that
value.

The wrapper checks MuJoCo's ``mjWARN_BADQACC`` counter after each step. A
warning ends the episode and adds ``info["simulation_unstable"]`` so the
caller can exclude that rollout from summary statistics. A poor return alone
is not treated as simulator failure because severe but valid motion can also
produce a negative return.

The extension uses MuJoCo data already exposed by Gymnasium: ``model.body_mass``
for force normalisation, ``xfrc_applied`` for the perturbation, and the warning
counter for simulator-state checks.
"""

from dataclasses import dataclass

import gymnasium as gym
import mujoco

from src.envs.factory import make_env


# Read the mass from the selected MuJoCo model so the body-weight labels stay
# aligned with the MJCF asset instead of relying on a copied constant.
def _total_body_mass_kg(env_id: str = "HalfCheetah-v5") -> float:
    """Return the selected environment's total model mass in kilograms."""
    probe = gym.make(env_id)
    try:
        return float(probe.unwrapped.model.body_mass.sum())
    finally:
        probe.close()


_GRAVITY_MS2 = 9.81


@dataclass(frozen=True)
class WindLevel:
    """One force level and its body-weight-normalised label.

    Attributes:
        force_n: Headwind magnitude in Newtons.
        body_weight_fraction: Force divided by the selected model's total
            body weight.
    """

    force_n: float
    body_weight_fraction: float


def build_wind_levels(
    forces_n: tuple[float, ...] = (10.0, 20.0, 30.0, 40.0, 50.0),
    env_id: str = "HalfCheetah-v5",
) -> tuple[WindLevel, ...]:
    """Build wind levels from force values in Newtons.

    ``forces_n`` is the source of truth; the body-weight fraction is derived
    from the selected model for reporting. The default 10 to 50 N levels were
    selected by pilot evaluation of a reference checkpoint. The 0 N baseline
    is added by ``sweep.py``. The 50 N endpoint is below the acceleration
    warnings observed at roughly 65 N, but was chosen primarily because it
    shows sustained degradation rather than an immediate flip.
    """
    body_weight_n = _total_body_mass_kg(env_id) * _GRAVITY_MS2
    return tuple(
        WindLevel(force_n=force_n, body_weight_fraction=force_n / body_weight_n)
        for force_n in forces_n
    )


class HalfCheetahWindWrapper(gym.Wrapper):
    """Apply a constant world-frame headwind to the torso.

    The wrapper changes the physics only; the policy-facing observation and
    action interfaces remain those used during training. ``wind_force_n`` is
    a non-negative magnitude, with the wrapper supplying the ``-x``
    direction. A zero force therefore provides an unchanged physics baseline.
    """

    def __init__(self, env: gym.Env, wind_force_n: float) -> None:
        """Wrap `env` (expected: HalfCheetah-v5) with a constant headwind.

        wind_force_n (F): see class docstring. F=0 recovers the
            unperturbed environment exactly (the wrapper still runs, but
            writes a zero force every step).

        Raises:
            ValueError: If wind_force_n is negative. A negative headwind
                would actually be a tailwind. Always pass a
                non-negative magnitude and let this wrapper's own -x
                convention supply the direction, so the sign of the
                argument is never ambiguous at the call site.
        """
        super().__init__(env)
        if wind_force_n < 0:
            raise ValueError("wind_force_n must be non-negative.")
        self.wind_force_n = wind_force_n

        # Resolve the body name once so the wrapper does not depend on MJCF
        # body ordering.
        model = self.unwrapped.model
        self._torso_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "torso"
        )
        if self._torso_body_id < 0:
            raise ValueError("Wrapped model has no body named 'torso'.")

    def _apply_wind(self) -> None:
        """Set the torso's world-frame ``-x`` force in MuJoCo's force array."""
        data = self.unwrapped.data
        # Columns 0:3 are world-frame force; columns 3:6 remain zero torque.
        data.xfrc_applied[self._torso_body_id, 0] = -self.wind_force_n

    def reset(self, **kwargs):
        """Reset the environment and restore the force cleared by reset."""
        observation, info = self.env.reset(**kwargs)
        self._apply_wind()
        return observation, info

    def step(self, action):
        """Step once, then flag MuJoCo acceleration warnings.

        The force persists through MuJoCo's internal frame-skip substeps, so
        one assignment per environment step is sufficient. After stepping,
        ``mjWARN_BADQACC`` is checked rather than inferring instability from
        reward or ``qacc`` alone; MuJoCo can report and clamp very large
        accelerations before Python sees a non-finite value. A warning marks
        the episode as terminated and adds ``simulation_unstable`` to
        ``info``. The key is always present so callers can exclude flagged
        returns from summary statistics.
        """
        self._apply_wind()
        observation, reward, terminated, truncated, info = self.env.step(action)

        bad_qacc_count = self.unwrapped.data.warning[
            mujoco.mjtWarning.mjWARN_BADQACC
        ].number
        simulation_unstable = bad_qacc_count > 0
        if simulation_unstable:
            terminated = True
        info["simulation_unstable"] = simulation_unstable

        return observation, reward, terminated, truncated, info


def make_windy_env(
    seed: int,
    wind_force_n: float,
    render_mode: str | None = None,
    env_id: str = "HalfCheetah-v5",
    **env_kwargs,
) -> gym.Env:
    """Build a seeded environment and wrap it with the constant headwind."""
    env = make_env(env_id, seed, render_mode=render_mode, **env_kwargs)
    return HalfCheetahWindWrapper(env, wind_force_n)
