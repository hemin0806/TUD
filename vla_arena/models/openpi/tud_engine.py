"""In-process TUD inference engine and VLA-Arena helpers.

The engine holds the generalist cache between calls:
  prefix_forward : full pi0 forward (generalist). Caches KV cache, prefix mask,
                   preprocessed observation and SigLIP features of the prefix image.
  delta_forward  : specialist forward. Reuses the cache, encodes only the
                   current image and runs the Q-Former + action expert.
"""

import math
import os
import pathlib
import sys

_openpi_src = pathlib.Path(__file__).parent / 'src'
if str(_openpi_src) not in sys.path:
    sys.path.insert(0, str(_openpi_src))

import jax
import jax.numpy as jnp
import numpy as np
import openpi.models.model as _model
import openpi.shared.nnx_utils as nnx_utils

from vla_arena.vla_arena import get_vla_arena_path
from vla_arena.vla_arena.envs import OffScreenRenderEnv


VLA_ARENA_DUMMY_ACTION = [0.0] * 6 + [-1.0]
VLA_ARENA_ENV_RESOLUTION = 256


def quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


class TUDEngine:
    def __init__(self, policy, rng_seed: int = 42):
        self._model = policy._model
        self._input_transform = policy._input_transform
        self._output_transform = policy._output_transform
        self._rng = jax.random.key(rng_seed)

        self._jit_prefix = nnx_utils.module_jit(
            self._model.sample_actions_and_cache
        )
        self._jit_delta = nnx_utils.module_jit(
            self._model.sample_actions_with_qformer
        )

        self._kv_cache = None
        self._prefix_mask = None
        self._cached_prefix_siglip = None
        self._cached_observation = None

    @property
    def has_cache(self) -> bool:
        return self._cached_prefix_siglip is not None

    def _prepare_inputs(self, raw_obs: dict):
        inputs = jax.tree.map(lambda x: x, raw_obs)
        inputs = self._input_transform(inputs)
        return jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)

    def _postprocess_actions(self, actions, transformed_inputs):
        outputs = {
            'actions': np.asarray(actions[0, ...]),
            'state': np.asarray(transformed_inputs['state'][0, ...]),
        }
        return self._output_transform(outputs)['actions']

    def prefix_forward(self, raw_obs: dict) -> np.ndarray:
        self._rng, sample_rng = jax.random.split(self._rng)
        inputs = self._prepare_inputs(raw_obs)
        observation = _model.Observation.from_dict(inputs)
        (
            actions,
            self._cached_prefix_siglip,
            self._kv_cache,
            self._prefix_mask,
            self._cached_observation,
        ) = self._jit_prefix(sample_rng, observation)
        return self._postprocess_actions(actions, inputs)

    def delta_forward(
        self, raw_obs: dict, num_steps: int | None = None
    ) -> np.ndarray:
        """Specialist forward. num_steps overrides the Euler step count (default 10)."""
        if not self.has_cache:
            return self.prefix_forward(raw_obs)

        self._rng, sample_rng = jax.random.split(self._rng)
        inputs = self._prepare_inputs(raw_obs)
        observation = _model.Observation.from_dict(inputs)
        observation_pp = _model.preprocess_observation(
            None, observation, train=False
        )
        current_image = observation_pp.images[next(iter(observation_pp.images))]

        extra_kwargs = {} if num_steps is None else {'num_steps': num_steps}
        actions = self._jit_delta(
            sample_rng,
            self._cached_observation,
            self._cached_prefix_siglip,
            current_image,
            self._kv_cache,
            self._prefix_mask,
            **extra_kwargs,
        )
        return self._postprocess_actions(actions, inputs)


def load_engine(train_config_name: str, checkpoint_dir: str) -> TUDEngine:
    import openpi.policies.policy_config as _policy_config
    import openpi.training.config as _config

    train_config = _config.get_config(train_config_name)
    policy = _policy_config.create_trained_policy(
        train_config, checkpoint_dir, default_prompt=None
    )
    return TUDEngine(policy)


def make_env(task, resolution: int = VLA_ARENA_ENV_RESOLUTION):
    bddl_file = os.path.join(
        get_vla_arena_path('bddl_files'),
        task.problem_folder,
        f'level_{task.level}',
        task.bddl_file,
    )
    return OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=resolution,
        camera_widths=resolution,
        camera_offset=False,
        color_randomize=False,
        add_noise=False,
        light_adjustment=False,
    )
